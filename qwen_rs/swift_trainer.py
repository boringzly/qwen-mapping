"""MS-SWIFT 4.x Python training extension for spatial supervision."""
from dataclasses import asdict
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from swift.model import ModelInfo, ModelMeta
from swift.template import TEMPLATE_MAPPING, Template
from swift.trainers import Trainer, TrainingArguments
from transformers import set_seed

from .backbone import Tuning
from .data import datasets, spatial_weights
from .mask_training import MASK_FLAGS, MASK_WEIGHTS, augment, extra_loss
from .model import Interpreter, TASKS, pair_ranking, spectral_distillation
from .proposals import hard_negative_loss, local_mask_loss, proposal_loss
from .cascade import cascade_loss, verifier_loss
from .query import direct_loss
from .joint import land_loss, support_loss
from .native import contour_loss
from .landcover import LABELS
from .runtime import build, restore, save, warm_start

EXTRA_LOSSES = ("seg_focus", "change_focus", "hard_background", "land_ranking", "parcel_positive")
CHANGE_LOSSES = ("local_mask", "hard_negative")
JOINT = ("land_aux", "edge_decoder", "change_decoder", "prompt_edge", "hires_decoder", "pair_align",
         "change_proposal", "change_cascade", "change_verifier", "region_decoder",
         "query_decoder", "semantic_bridge", "mask_flow")


def hard_background(logits, target):
    """Online top 1% of valid background, only on positive pairs and outside the 2px tolerance."""
    import torch.nn.functional as F
    target = target.to(logits.device)
    z = F.interpolate(logits.float(), target.shape[-2:], mode="bilinear", align_corners=False)
    active = (target > 0)
    allowed = (target == 0) & (F.max_pool2d(active.float(), 5, 1, 2) == 0) & active.any()
    values = F.softplus(z[allowed])
    if not values.numel():
        return z.sum()*0
    return values.topk(max(1, values.numel()//100)).values.mean()


def split_vision_groups(optimizer, model, lr):
    """Keep Trainer's decay/no-decay groups and separate the visual learning rate."""
    split_groups(optimizer, model.backbone.net.visual, lr)


def split_groups(optimizer, module, lr):
    chosen = {id(p) for p in module.parameters() if p.requires_grad}
    if not chosen:
        return
    groups = []
    for group in optimizer.param_groups:
        regular = [p for p in group["params"] if id(p) not in chosen]
        special = [p for p in group["params"] if id(p) in chosen]
        if regular:
            groups.append(dict(group, params=regular))
        if special:
            groups.append(dict(group, params=special, lr=lr, initial_lr=lr))
    optimizer.param_groups[:] = groups


class SpatialTemplate(Template):
    """Spatial targets stay dense. The backbone tokenizes the request during forward."""
    def __init__(self, tokenizer):
        super().__init__(None, TEMPLATE_MAPPING["qwen3_vl"], remove_unused_columns=False)
        self.processor = tokenizer
        self.set_mode("train")

    @property
    def tokenizer(self):
        return self.processor

    def data_collator(self, batch, *, padding_to=None):
        if len(batch) != 1:
            raise ValueError("Use microbatch 1 and gradient accumulation for mixed image counts")
        return batch[0]


class SpatialTrainer(Trainer):
    def __init__(self, model, settings, **kwargs):
        self.settings = settings
        core = model.backbone.net
        model.config = core.config
        model.generation_config = None
        model.model_meta = ModelMeta("rs_qwen3", [], template="qwen3_vl", is_multimodal=True)
        model.model_info = ModelInfo(
            model_type=core.config.model_type, model_dir=settings["model"], torch_dtype=core.dtype,
            max_model_len=core.config.text_config.max_position_embeddings,
            quant_method=None, quant_bits=None, config=core.config, is_multimodal=True,
            is_moe_model=bool(model.backbone.spec["experts"]))
        super().__init__(model=model, template=SpatialTemplate(model.backbone.tokenizer), **kwargs)
        self.model_accepts_loss_kwargs = False
        counts = Counter(item[1] for item in self.train_dataset.items)
        self.route_weights = {k: sum(counts.values())/(len(TASKS)*n) for k, n in counts.items()}
        self.query_scale = len(self.train_dataset) / sum(counts.values())
        self.source_weights = spatial_weights(self.train_dataset.items) if settings["balance_sources"] else {}

    def create_optimizer_and_scheduler(self, num_training_steps):
        if not self.settings["tuning"]["vision_layers"] and self.model.native_fusion is None:
            return super().create_optimizer_and_scheduler(num_training_steps)
        optimizer = self.create_optimizer()
        split_vision_groups(optimizer, self.model, self.settings["vision_lr"])
        if self.model.native_fusion is not None:
            split_groups(optimizer, self.model.native_fusion, self.settings["native_lr"])
            for branch in (self.model.adaptive_fusion, self.model.small_head,
                           self.model.contour_refine, self.model.temporal_align, self.model.spectral,
                           self.model.mask_refine, self.model.land_aux, self.model.edge_decoder,
                           self.model.change_decoder, self.model.prompt_edge,
                           self.model.hires_decoder, self.model.pair_align, self.model.change_proposal,
                           self.model.change_cascade, self.model.change_verifier, self.model.region_decoder,
                           self.model.query_decoder, self.model.semantic_bridge, self.model.mask_flow,
                           self.model.evidence_decoder):
                if branch is not None:
                    split_groups(optimizer, branch, self.settings["native_lr"])
        if self.settings.get("dino_lr"):
            split_groups(optimizer,self.model.evidence_decoder.scene_time.encoder,self.settings["dino_lr"])
        if self.args.should_save:
            print("Optimizer groups (lr, decay, parameters):",
                  [(g["lr"], g["weight_decay"], sum(p.numel() for p in g["params"]))
                   for g in optimizer.param_groups], flush=True)
        self.create_scheduler(num_training_steps, optimizer)

    def _prepare_gradient_checkpointing(self, model):
        # Keep visual hooks outside checkpoint recomputation. Non-reentrant mode supports frozen inputs.
        if self.settings["checkpoint_text"]:
            model.backbone.net.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if model.training:
            inputs = augment(inputs, self.settings)
        mode = self.settings.get("nir_mode", "rgb")
        dual = model.training and "nir" in inputs and mode in ("dual", "distill")
        alias = None
        if model.training and "alt_prompt" in inputs:
            # No extra backward graph. Both passes see the exact same augmented image.
            with torch.no_grad():
                second = model(images=inputs["images"],prompt=inputs["alt_prompt"],supervise="segment",
                               paired_prompt=inputs.get("alt_paired_prompt"),native=inputs["native"])
                alias = {"output":second["output"]}
                if "paired" in second:
                    alias["paired"] = {"output":second["paired"]["output"]}
                del second
        pred = model(images=inputs["images"], prompt=inputs["prompt"], supervise=inputs["task"],
                     paired_prompt=inputs.get("paired_prompt"), native=inputs.get("native"),
                     nir=inputs.get("nir"), dual=dual, joint_land=model.training and "land_target" in inputs)
        positive = self.settings["pos_weights"].get(inputs["task"], 1.)
        if inputs.get("source") == "parcel-boundary":
            positive = self.settings.get("parcel_positive", 0.) or positive
        pair_weight = self.settings.get("pair_weight", 0.)
        if inputs.get("source") == "land-cover-v2":
            pair_weight = self.settings.get("land_ranking", 0.) or pair_weight
        focus = self.settings.get("focus_weight", 0.)
        if inputs["task"] in ("segment", "change"):
            focus += self.settings.get("seg_focus" if inputs["task"] == "segment" else "change_focus", 0.)
        weights = (positive, self.settings["box_iou_weight"], self.settings["center_pos_weight"],
                   self.settings.get("presence_weight", 0.), focus)
        route, spatial = Interpreter.losses(pred, inputs["target"], inputs["size"], *weights)
        if model.training and ("sam_agree" in inputs or "expert_prob" in inputs):
            from .map_supervision import teacher_loss
            spatial=spatial+self.settings["map_supervision"]["weight"]*teacher_loss(pred,inputs)
        if "refinement" in pred:
            from .map_refiner import refine_loss
            term = refine_loss(pred,inputs)
            spatial = spatial + term
            self.custom_metrics["train"]["refinement"].update(term.detach())
        if model.training and inputs["task"]=="change" and self.settings.get("region_mining"):
            from .map_generation import hard_regions
            term = hard_regions(pred["output"],inputs["target"])
            spatial = spatial+self.settings["region_mining"]*term
            self.custom_metrics["train"]["region_mining"].update(term.detach())
        aux=pred.get("refinement",{})
        if model.training and ("raster_context" in aux or ("raster_inputs" in aux and "land_target" in inputs)):
            decoder=self.accelerator.unwrap_model(model).evidence_decoder.scene_time.generator
            term=decoder.loss(aux,inputs,self.settings.get("map_objective",""))
            spatial=spatial+.35*term
            self.custom_metrics["train"]["label_loss"].update(term.detach())
        if model.training and "label_condition" in pred.get("refinement",{}):
            decoder = self.accelerator.unwrap_model(model).evidence_decoder.scene_time.generator
            target = inputs["target"]
            if "paired" in pred:
                target = torch.cat((target,inputs["paired_target"]))
            term = decoder.loss(pred["refinement"],target)
            spatial = spatial+.20*term
            self.custom_metrics["train"]["label_loss"].update(term.detach())
        if alias is not None:
            from .scene_time import consistency
            term = consistency(pred,alias,inputs)
            spatial = spatial+.45*term
            self.custom_metrics["train"]["synonym"].update(term.detach())
        if inputs["task"] == "change" and self.settings.get("hard_background", 0.):
            spatial = spatial + self.settings["hard_background"]*hard_background(pred["output"], inputs["target"])
        logits = pred["route"]
        n = 1
        if "paired" in pred:
            other = pred["paired"]
            route2, spatial2 = Interpreter.losses(other, inputs["paired_target"], inputs["size"], *weights)
            ranking = pair_ranking(pred, other, inputs["target"], inputs["paired_target"], inputs["size"])
            route = route + route2
            spatial = spatial + spatial2 + pair_weight * ranking
            logits = torch.cat([logits, other["route"]])
            n = 2
        if model.training and any(self.settings.get(k) for k in MASK_WEIGHTS):
            spatial = spatial + extra_loss(pred, inputs, self.settings)
        if dual:
            # Same router, same Qwen pass, and one unit of ground-truth supervision per request.
            fused = pred["fused"]
            _, aux = Interpreter.losses(fused, inputs["target"], inputs["size"], *weights)
            if n == 2:
                _, second = Interpreter.losses(fused["paired"], inputs["paired_target"], inputs["size"], *weights)
                ranking = pair_ranking(fused, fused["paired"], inputs["target"], inputs["paired_target"], inputs["size"])
                aux = aux + second + pair_weight*ranking
            spatial = .5*(spatial+aux)
            if mode == "distill":
                kd = spectral_distillation(pred, fused, inputs["target"])
                if n == 2:
                    kd = kd + spectral_distillation(pred["paired"], fused["paired"], inputs["paired_target"])
                spatial = spatial + self.settings["nir_kd_weight"]*kd
                self.custom_metrics["train"]["nir_kl"].update(kd.detach()/n)
        if model.training:
            extra = {}
            if "land_target" in inputs:
                key = "semantic_bridge" if self.settings.get("semantic_bridge") else "land_aux"
                extra[key] = land_loss(pred["land_logits"],inputs["land_target"])
            if "direct" in pred:
                target = inputs["target"] if n==1 else torch.cat((inputs["target"],inputs["paired_target"]))
                extra["query_decoder"] = direct_loss(pred["direct"],target,positive)
                if "flow_input" in pred:
                    field = self.accelerator.unwrap_model(model).mask_flow
                    extra["mask_flow"] = field.loss(pred["flow_condition"],pred["flow_input"],target)
            if "edge_logits" in pred:
                edge = pred["edge_logits"]
                loss_edge = contour_loss(edge[:1],inputs["target"].to(edge.device))
                if n==2:
                    loss_edge = loss_edge+contour_loss(edge[1:],inputs["paired_target"].to(edge.device))
                key = "region_decoder" if self.settings.get("region_decoder") else (
                    "prompt_edge" if self.settings.get("prompt_edge") else "edge_decoder")
                extra[key] = loss_edge
            if "support" in pred:
                extra["change_decoder"] = support_loss(pred["support"],inputs["target"])
                if "proposals" in pred:
                    extra["change_proposal"] = proposal_loss(pred["proposals"], inputs["target"])
                if "candidate" in pred:
                    extra["change_cascade"] = cascade_loss(pred["coarse"], pred["candidate"], inputs["target"])
                if "rejection" in pred:
                    extra["change_verifier"] = verifier_loss(pred["rejection"], pred["candidate"], inputs["target"])
                if self.settings.get("local_mask"):
                    extra["local_mask"] = local_mask_loss(pred["output"], inputs["target"])
                if self.settings.get("hard_negative"):
                    extra["hard_negative"] = hard_negative_loss(pred["output"], inputs["target"])
            for key,term in extra.items():
                spatial = spatial + self.settings[key]*term
                self.custom_metrics["train"][key].update(term.detach())
        # Rare requests must still train the language-only router.
        weight = self.source_weights.get((inputs["task"], inputs["source"]), 1.) if model.training else 1.
        loss = self.route_weights[inputs["task"]]*route + weight*spatial
        if model.training:
            loss = loss * self.query_scale
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite objective for {inputs['id']}")
        mode = "train" if model.training else "eval"
        metrics = self.custom_metrics[mode]
        metrics["route_loss"].update(route.detach() / n)
        metrics["spatial_loss"].update(spatial.detach() / n)
        metrics["route_accuracy"].update((logits.argmax(-1) == TASKS.index(inputs["task"])).float())
        return (loss, pred) if return_outputs else loss

    @torch.no_grad()
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, self._prepare_inputs(inputs))
        return loss.detach(), None, None

    def _save(self, output_dir=None, state_dict=None):
        # MS-SWIFT still schedules checkpoints and saves optimizer, RNG and trainer states.
        if self.args.should_save:
            save(self.accelerator.unwrap_model(self.model), output_dir or self.args.output_dir, self.settings)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        path = Path(resume_from_checkpoint)
        meta = json.loads((path/"rs.json").read_text(encoding="utf8"))
        meta["tuning"].setdefault("multiscale", False)
        meta["tuning"].setdefault("explicit_mask", False)
        for name in ("local_match", "detail_gate", "presence", "native_fusion", "adaptive_fusion", "small_head",
                     "contour_refine", "temporal_align", "spectral", "mask_refine", *JOINT):
            meta["tuning"].setdefault(name, False)
        meta["tuning"].setdefault("evidence_decoder", 0)
        for key,default in (("dino_layers",0),("deep_fusion",False),("fine_land",False),("label_head","")):
            meta["tuning"].setdefault(key,default)
        meta.setdefault("nir_mode", "rgb")
        for k in ("nir_mode", "nir_index_sha", "nir_images", "nir_kd_weight", "map_supervision","geo_source",
                  "scene_encoder","synonyms","extension_sha","dino_lr","region_mining","map_objective"):
            if self.settings.get(k) != meta.get(k):
                raise ValueError(f"Resume mismatch: {k}")
        if self.settings["focus_weight"] != meta.get("focus_weight", 0.):
            raise ValueError("Resume mismatch: focus_weight")
        for key in EXTRA_LOSSES + CHANGE_LOSSES + MASK_WEIGHTS + MASK_FLAGS + JOINT + ("land_units","land_labels"):
            if self.settings.get(key, 0.) != meta.get(key, 0.):
                raise ValueError("Resume mismatch: "+key)
        if self.settings["tuning"]["native_fusion"] and self.settings["native_lr"] != meta.get("native_lr"):
            raise ValueError("Resume mismatch: native_lr")
        if self.settings["presence_weight"] != meta.get("presence_weight", 0.):
            raise ValueError("Resume mismatch: presence_weight")
        meta.setdefault("pair_queries", False)
        if self.settings.get("train_sizes", []) != meta.get("train_sizes", []):
            raise ValueError("Resume mismatch: train_sizes")
        if self.settings.get("train_sizes") and self.settings["seed"] != meta.get("seed"):
            raise ValueError("Resume mismatch: size seed")
        for k in ("model", "tuning", "size", "smoke", "pair_queries"):
            if self.settings[k] != meta[k]:
                raise ValueError(f"Resume mismatch: {k}")
        if self.settings["pair_queries"]:
            for k in ("pair_weight", "seed", "train_units", "pair_alignment"):
                if self.settings[k] != meta.get(k):
                    raise ValueError(f"Resume mismatch: {k}")
        restore(self.accelerator.unwrap_model(self.model if model is None else model), path, meta)


def train(a):
    tiny = a.model in ("tiny-dense", "tiny-moe")
    if tiny:
        torch.set_num_threads(2)
    elif not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA training host, or --smoke dense / --smoke moe for CPU checks")
    if not a.resume and a.out.exists() and any(a.out.iterdir()):
        raise ValueError("Use a fresh output directory or --resume checkpoint-directory")
    set_seed(a.seed)
    tuning = Tuning(a.rank, a.text_layers, a.vision_layers, a.expert_layers, a.multiscale,
                    local_match=a.local_match, detail_gate=a.detail_gate, presence=a.presence_weight > 0,
                    native_fusion=a.native_fusion, adaptive_fusion=a.adaptive_fusion, small_head=a.small_head,
                    contour_refine=a.contour_refine, temporal_align=a.temporal_align, spectral=a.nir_mode != "rgb",
                    evidence_decoder=getattr(a,"evidence_decoder",0),
                    dino_layers=getattr(a,"dino_layers",0),deep_fusion=getattr(a,"deep_fusion",False),
                    fine_land=getattr(a,"fine_land",False),label_head=getattr(a,"label_head",""),
                    mask_refine=getattr(a,"mask_refine",False),
                    **{key:bool(getattr(a,key,0.)) for key in JOINT})
    if a.resume:
        previous = json.loads((Path(a.resume)/"rs.json").read_text(encoding="utf8"))
        tuning.explicit_mask = previous["tuning"].get("explicit_mask", False)
    settings = dict(model=a.model, tuning=asdict(tuning), size=a.size, smoke=tiny,
                    pos_weights={"segment": a.segment_pos_weight, "change": a.change_pos_weight},
                    vision_lr=a.vision_lr, lr=a.lr, warmup_ratio=a.warmup_ratio,
                    native_lr=a.native_lr, focus_weight=a.focus_weight,
                    pair_queries=a.pair_queries, pair_weight=a.pair_weight, presence_weight=a.presence_weight,
                    balance_sources=a.balance_sources, box_iou_weight=a.box_iou_weight,
                    center_pos_weight=a.center_pos_weight, init_from=(previous.get("init_from") if a.resume
                    else str(a.init_from) if a.init_from else None),
                    checkpoint_text=a.checkpoint_text, seed=a.seed)
    if tuning.dino_layers:
        settings["dino_lr"] = getattr(a,"dino_lr",None) or 5e-7
    if getattr(a,"region_mining",0.):
        settings["region_mining"] = a.region_mining
    if getattr(a,"map_objective",""):
        settings["map_objective"]=a.map_objective
    args = TrainingArguments(
        output_dir=str(a.out), num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.accumulate, learning_rate=a.lr, weight_decay=.01,
        save_strategy="steps" if a.save_steps else "epoch", save_steps=a.save_steps or 500,
        warmup_ratio=a.warmup_ratio, eval_strategy="no" if a.external_eval else "epoch", save_total_limit=2,
        gradient_checkpointing=False, vit_gradient_checkpointing=False, remove_unused_columns=False,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        check_model=False, ddp_find_unused_parameters=True, report_to=[], logging_steps=5,
        dataloader_num_workers=a.workers, dataloader_pin_memory=not tiny, use_cpu=tiny, seed=a.seed,
        data_seed=a.seed, disable_tqdm=True, prediction_loss_only=True, optim="adamw_torch",
        adam_epsilon=1e-6, resume_from_checkpoint=a.resume)
    train_set, valid, _ = datasets(a.data, a.size, tuning.native_fusion)
    if getattr(a,"map_teacher",None):
        from .land_guidance import build_supervision
        from .map_supervision import digest
        if getattr(a,"zoom_land",False) or getattr(a,"zoom_change",False):
            raise ValueError("Use aligned unzoomed grids for map supervision")
        from .paraphrase import supervision_digest
        prefix = getattr(a,"teacher_prefix",None)
        manifest = Path(a.data)/"instructions_train.jsonl"
        train_set.map_teacher=build_supervision(a.map_source,a.map_teacher,
                                     supervision_digest(prefix,manifest),a.map_weight)
        if prefix:
            settings["extension_sha"]=digest(manifest)
        settings["map_supervision"]=train_set.map_teacher.meta
    settings["nir_mode"] = a.nir_mode
    settings.update({k: getattr(a, k, 0.) for k in EXTRA_LOSSES})
    settings.update({k: getattr(a, k) for k in MASK_WEIGHTS + MASK_FLAGS if getattr(a, k, False)})
    if a.nir_index:
        count = train_set.enable_nir(a.nir_index, dropout=a.nir_mode == "dropout", seed=a.seed)
        settings.update(nir_images=count, nir_index_sha=hashlib.sha256(a.nir_index.read_bytes()).hexdigest(),
                        nir_kd_weight=.5 if a.nir_mode == "distill" else 0.)
    if getattr(a, "train_sizes", None):
        train_set.train_sizes(a.train_sizes, a.seed)
        settings["train_sizes"] = list(a.train_sizes)
    if a.pair_queries:
        alignment = args.world_size * a.accumulate
        pairs = train_set.pair_queries(a.seed, alignment)
        settings.update(train_units=len(train_set), pair_alignment=alignment, pairs=pairs)
    settings.update({key:getattr(a,key) for key in JOINT + CHANGE_LOSSES if getattr(a,key,0.)})
    if tuning.land_aux or tuning.semantic_bridge:
        settings.update(land_units=train_set.enable_land(), land_labels=list(LABELS))
    if tuning.evidence_decoder in (7,9,10,11,13):
        train_set.semantic_readout = True
        train_set.synonyms = getattr(a,"synonyms",False)
        if train_set.synonyms:
            settings["synonyms"] = True
    model = build(a.model, tuning, args.device)
    if a.init_from:
        warm_start(model, a.init_from, settings)
    if tuning.evidence_decoder:
        from .evidence import SOURCES
        from .map_supervision import digest
        settings["evidence_sources"] = SOURCES
        if a.resume:
            if previous.get("evidence_sources") != SOURCES:
                raise ValueError("Changed RGB sources on resume")
        elif not a.init_from or not json.loads((a.init_from/"rs.json").read_text())["tuning"].get("evidence_decoder"):
            model.evidence_decoder.initialize(a.map_source,digest(Path(a.data)/"instructions_train.jsonl"))
        if tuning.evidence_decoder==6:
            from .geo import SOURCE, FILE, pretrained
            settings["geo_source"] = SOURCE
            if not a.resume:
                original = json.loads((a.init_from/"rs.json").read_text()) if a.init_from else {}
                if original.get("tuning",{}).get("evidence_decoder")==6:
                    if original.get("geo_source")!=SOURCE:
                        raise ValueError("Unexpected encoder source")
                else:
                    model.evidence_decoder.geo.encoder.load_state_dict(
                        pretrained(getattr(a,"geo_weights",None) or FILE),strict=True)
        if tuning.evidence_decoder in (10,11,13):
            from .scene_time import DINO_FILES, visual_weights
            from .geo import SOURCE
            settings["scene_encoder"] = SOURCE if tuning.evidence_decoder==11 else DINO_FILES
            if not a.resume:
                original = json.loads((a.init_from/"rs.json").read_text()) if a.init_from else {}
                if original.get("tuning",{}).get("evidence_decoder")==tuning.evidence_decoder:
                    if original.get("scene_encoder")!=settings["scene_encoder"]:
                        raise ValueError("Unexpected scene encoder")
                else:
                    branch = model.evidence_decoder.scene_time
                    branch.encoder.load_state_dict(visual_weights(tuning.evidence_decoder,
                                                   getattr(a,"visual_source",None)),strict=True)
    if args.process_index == 0:
        print("SMOKE (random)" if tiny else a.model, model.backbone.spec,
              "trainable", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
        print("Instructions", len(train_set.items), len(valid), "settings", settings, flush=True)
    trainer = SpatialTrainer(model, settings, args=args, train_dataset=train_set,
                             eval_dataset=None if a.external_eval else valid)
    trainer.train(resume_from_checkpoint=a.resume)
    trainer.save_model(str(a.out/"final"))
