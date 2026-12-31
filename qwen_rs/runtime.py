"""Trainable-only checkpoints, shared model construction, and end-to-end evaluation."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torchvision.ops import box_iou

from .backbone import Backbone, Tuning, load_model
from .model import Interpreter, TASKS, decode
from .diagnostics import edge_counts, small_counts, scores
from .data import model_inputs


def build(name, tune, device):
    tiny = name in ("tiny-moe", "tiny-dense")
    dtype = torch.float32
    if device.type == "cuda" and not tiny:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    net, tokenizer = load_model(name, dtype)
    return Interpreter(Backbone(net, tokenizer, tune)).to(device)


def params(model, tiny):
    if tiny:
        return model.state_dict()
    state = {n: p for n, p in model.named_parameters() if p.requires_grad}
    # Include both fixed feature pyramids and BatchNorm buffers in this single adapter.
    if getattr(model, "evidence_decoder", None) is not None:
        state.update(model.evidence_decoder.frozen.state_dict(prefix="evidence_decoder.frozen."))
        if hasattr(model.evidence_decoder,"geo"):
            state.update(model.evidence_decoder.geo.encoder.state_dict(prefix="evidence_decoder.geo.encoder."))
        branch = getattr(model.evidence_decoder,"scene_time",None)
        if hasattr(branch,"encoder"):
            state.update(branch.encoder.state_dict(prefix="evidence_decoder.scene_time.encoder."))
    return state


def save(model, folder, settings):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    state = params(model, settings["smoke"])
    tensors = {k: p.detach().cpu().contiguous() for k, p in state.items()}
    save_file(tensors, str(folder/"rs.safetensors"))
    meta = dict(settings, spec=model.backbone.spec, tasks=TASKS, version=1)
    optional = ("mask_refine","land_aux","edge_decoder","change_decoder","prompt_edge","hires_decoder","pair_align",
                "change_proposal","change_cascade","change_verifier","region_decoder",
                "query_decoder","semantic_bridge","mask_flow","evidence_decoder",
                "dino_layers","deep_fusion","fine_land","label_head")
    meta["tuning"] = {k:v for k,v in meta["tuning"].items() if k not in optional or v}
    (folder/"rs.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")


def restore(model, folder, settings, *, new_visual_blocks=(), new_modules=()):
    folder = Path(folder)
    if (settings["spec"] != model.backbone.spec or settings["version"] != 1
            or list(settings["tasks"]) != list(TASKS)):
        raise ValueError("Incompatible architecture. Train a fresh adapter on the selected base.")
    updates = load_file(str(folder/"rs.safetensors"))
    expected = set(params(model, settings["smoke"]))
    if new_modules:
        expected = {k for k in expected if not k.startswith(tuple(f"{m}." for m in new_modules))}
    if new_visual_blocks and not settings["smoke"]:
        prefixes = tuple(f"backbone.net.visual.blocks.{i}." for i in new_visual_blocks)
        expected = {k for k in expected if not k.startswith(prefixes)}
    if updates.keys() != expected:
        raise ValueError("Missing or unexpected checkpoint tensors")
    model.load_state_dict(updates, strict=settings["smoke"] and not new_modules)


def warm_start(model, folder, settings):
    """Reuse all prior trainable tensors. New visual blocks keep pretrained weights."""
    folder = Path(folder)
    old = json.loads((folder / "rs.json").read_text(encoding="utf8"))
    for key in ("model", "smoke"):
        if old[key] != settings[key]:
            raise ValueError(f"Warm start mismatch: {key}")
    previous, current = old["tuning"], settings["tuning"]
    for key in ("rank", "text_layers", "expert_layers"):
        if previous[key] != current[key]:
            raise ValueError(f"Warm start mismatch: {key}")
    depth = model.backbone.spec["depth"]
    if not 0 <= previous["vision_layers"] <= current["vision_layers"] <= depth:
        raise ValueError("Warm start only supports keeping or increasing vision_layers")
    extra = range(depth-current["vision_layers"], depth-previous["vision_layers"])
    added = []
    if previous.get("dino_layers",0)>current.get("dino_layers",0):
        raise ValueError("Warm start cannot silently freeze previously tuned DINO blocks")
    if previous.get("evidence_decoder")==10:
        for key,branch in (("deep_fusion","deep"),("fine_land","detail"),("label_head","generator")):
            if previous.get(key) and previous[key]!=current.get(key):
                raise ValueError("Cannot change an existing satellite extension: "+key)
            if current.get(key) and not previous.get(key):
                added.append("evidence_decoder.scene_time."+branch)
    if previous.get("evidence_decoder")==2 and current.get("evidence_decoder") in (3,4,5):
        added.append("evidence_decoder.refiner")
    elif previous.get("evidence_decoder")==4 and current.get("evidence_decoder")==6:
        added.append("evidence_decoder.geo")
    elif previous.get("evidence_decoder")==4 and current.get("evidence_decoder",0)>=7:
        added.append("evidence_decoder.scene_time")
    elif previous.get("evidence_decoder") and previous["evidence_decoder"]!=current.get("evidence_decoder"):
        raise ValueError("Cannot switch evidence modes on an existing adapter")
    for key in ("multiscale", "local_match", "detail_gate", "presence", "native_fusion",
                "adaptive_fusion", "small_head", "contour_refine", "temporal_align", "spectral", "mask_refine",
                "land_aux","edge_decoder","change_decoder","prompt_edge","hires_decoder","pair_align","change_proposal",
                "change_cascade","change_verifier","region_decoder","query_decoder","semantic_bridge","mask_flow","evidence_decoder"):
        if previous.get(key) and not current.get(key):
            raise ValueError(f"Warm start must keep the existing {key} module")
        if current.get(key) and not previous.get(key):
            added.append("pyramid" if key == "multiscale" else key)
    restore(model, folder, old, new_visual_blocks=extra, new_modules=added)


def open_checkpoint(folder, device, model_name=None):
    meta = json.loads((Path(folder)/"rs.json").read_text(encoding="utf8"))
    meta["tuning"].setdefault("explicit_mask", False)
    model = build(model_name or meta["model"], Tuning(**meta["tuning"]), device)
    if "cartography" in meta:
        from .cartography import make_head
        with torch.random.fork_rng(devices=[]):
            model.cartography=make_head(meta["cartography"].get("version")).to(device)
    restore(model, folder, meta)
    return model.eval(), meta


def matches(boxes, gold, matched=None):
    if not boxes or not gold:
        return 0
    iou = box_iou(torch.tensor([x["xyxy"] for x in boxes]), torch.tensor(gold).float())
    count = 0
    for row in iou:  # NMS returns descending confidence
        j = row.argmax()
        if row[j] >= .5:
            count += 1
            if matched is not None:
                matched.add(int(j))
            iou[:, j] = -1
    return count


def empty_counts():
    return dict(n=0, routed=0, tp=0, fp=0, fn=0, empty=0, empty_errors=0)


def count(item, correct, tp, positives, predicted, valid_pixels=None):
    item["n"] += 1
    item["routed"] += int(correct)
    item["tp"] += tp
    item["fp"] += predicted-tp
    item["fn"] += positives-tp
    if not positives:
        item["empty"] += 1
        item["empty_errors"] += int(not correct or predicted != 0)
        if valid_pixels is not None:
            item["empty_pixels"] = item.get("empty_pixels", 0) + valid_pixels
            item["empty_fp"] = item.get("empty_fp", 0) + predicted


def summarize(shards):
    """Merge integer counts before computing ratios, even with uneven shards."""
    totals = defaultdict(empty_counts)
    confusion = {t: {s: 0 for s in TASKS} for t in TASKS}
    wordings = {}
    for counts, matrix, phrases in shards:
        for group, item in counts.items():
            for name, n in item.items():
                totals[group][name] = totals[group].get(name, 0) + n
        for task in TASKS:
            for pred in TASKS:
                confusion[task][pred] += matrix[task][pred]
        wordings.update(phrases)
    if not wordings:
        raise ValueError("Empty evaluation set")
    report = dict(metrics={}, by_source={}, detector_thresholds={})
    for (section, group), row in sorted(totals.items()):
        tp, fp, fn = row["tp"], row["fp"], row["fn"]
        row["route_accuracy"] = row["routed"]/row["n"]
        if group.startswith("detect/") or section == "detector_thresholds":
            row["f1_at_50"] = 2*tp/max(2*tp+fp+fn, 1)
            row["precision_at_50"] = tp/max(tp+fp, 1)
            row["recall_at_50"] = tp/max(tp+fn, 1)
        else:
            row["foreground_iou"] = tp/max(tp+fp+fn, 1)
            row["foreground_f1"] = 2*tp/max(2*tp+fp+fn, 1)
            if row.get("empty_pixels"):
                # A routing failure counts as an image error, never a clean negative.
                row["empty_image_error_rate"] = row["empty_errors"]/row["empty"]
                row["empty_false_pixel_rate"] = row["empty_fp"]/row["empty_pixels"]
                if row["n"] > row["empty"]:
                    row["positive_only_iou"] = tp/max(tp+fp-row["empty_fp"]+fn, 1)
        report.setdefault(section, {})[group] = row
    mistakes = [dict(prompt=p, expected=t, predicted=v) for (t, p), v in sorted(wordings.items()) if t != v]
    return dict(**report, true_by_predicted=confusion, distinct_prompts=len(wordings),
                prompt_accuracy=1-len(mistakes)/len(wordings), route_errors=mistakes)


@torch.no_grad()
def evaluate(model, dataset, device, threshold, extra_thresholds=(), *, review=False, diagnostics=False,
             segment_observer=None, probe_masks=False):
    """Free routing. Each rank evaluates a disjoint, unpadded slice."""
    model.eval()
    totals = defaultdict(empty_counts)
    confusion = {t: {s: 0 for s in TASKS} for t in TASKS}
    wordings = {}
    cases = []
    details = defaultdict(Counter)
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    probe = None
    if probe_masks:
        from .decoder_probe import Observer
        if world != 1:
            raise ValueError("Decoder probes require single-process evaluation")
        probe = Observer()
    if segment_observer is not None and world != 1:
        raise ValueError("Segmentation observers require a single evaluation process")
    levels = sorted({threshold, *extra_thresholds})
    stream = dataset if world == 1 else (dataset[i] for i in range(rank, len(dataset), world))
    for r in stream:
        inputs = model_inputs(r, device)
        pred = model(inputs.pop("images"), r["prompt"], **inputs)
        task, truth = r["task"], r["target"]
        confusion[task][pred["task"]] += 1
        wordings[(task, r["prompt"])] = pred["task"]
        correct = pred["task"] == task
        group = task + "/" + r["variant"]
        if diagnostics:
            detail_keys = (group, group + "/" + str(r.get("source", "unknown")))
        valid_pixels = None
        if task == "detect":
            # A lower NMS cutoff admits later candidates, never suppressing higher-scoring boxes.
            boxes = decode(pred, r["size"], levels[0]) if correct else []
            positives = len(truth)
            for level in levels:
                selected = [b for b in boxes if b["score"] >= level]
                matched = set() if diagnostics and level == threshold else None
                hits = matches(selected, truth, matched)
                if level == threshold:
                    tp, predicted = hits, len(selected)
                    if diagnostics:
                        small = small_counts(truth, matched)
                        for key in detail_keys:
                            details[key].update(small)
                if extra_thresholds:
                    count(totals["detector_thresholds", str(level)], correct, hits, positives, len(selected))
        else:
            valid = truth[0, 0] >= 0
            gold = truth[0, 0] > 0
            mask = decode(pred, r["size"]).cpu() if correct else torch.zeros_like(gold)
            mask = mask & valid
            tp = (gold & mask).sum().item()
            positives, predicted = gold.sum().item(), mask.sum().item()
            if task == "segment" and segment_observer is not None:
                segment_observer(r, mask)
            if diagnostics and task == "segment":
                edges = edge_counts(mask.to(device), gold.to(device), valid.to(device))
                for key in detail_keys:
                    details[key].update(edges)
            if not positives:
                valid_pixels = valid.sum().item()
            if review and task == "change":
                confident_fp = 0
                if correct and predicted > tp:
                    raw = torch.nn.functional.interpolate(pred["output"], r["size"][::-1],
                                                           mode="bilinear", align_corners=False)
                    confident = raw[0, 0].sigmoid().cpu() >= .9
                    confident_fp = int((confident & valid & ~gold).sum())
                cases.append(dict(id=r["id"], source=r["source"], routed=correct, size=r["size"],
                                  pixels=int(valid.sum()), positive=positives, tp=tp, fp=predicted-tp,
                                  fn=positives-tp, confident_fp=confident_fp))
                if correct and "raster_first" in pred:
                    first=pred["raster_first"][0]
                    one=(first[1]>=first[0]).cpu()&valid
                    hit=int((one&gold).sum())
                    cases[-1]["raster_first"]=[hit,int(one.sum())-hit,positives-hit]
            if probe is not None and probe.error is None:
                try:
                    probe.measure(pred, inputs.get("native"), r, mask,
                                  cases[-1] if review and task=="change" else None)
                except Exception as exc:
                    # An auxiliary experiment must not prevent official scoring.
                    import traceback
                    traceback.print_exc()
                    probe.error = type(exc).__name__
        count(totals["metrics", group], correct, tp, positives, predicted, valid_pixels)
        if "source" in r:
            count(totals["by_source", group + "/" + str(r["source"])], correct, tp, positives,
                  predicted, valid_pixels)
        if task == "change" and r["variant"] == "default":
            # Diagnostic strata only. Keep model inputs and mask threshold unchanged.
            area = valid_pixels if valid_pixels is not None else valid.sum().item()
            band = "empty" if not positives else ("le_1pct" if 100*positives <= area else "gt_1pct")
            key = str(r.get("source", "change")) + "/" + band
            item = totals["change_by_area", key]
            count(item, correct, tp, positives, predicted, valid_pixels)
            if not positives:
                for name, scale in (("fp_ge_0.1pct", 1000), ("fp_ge_1pct", 100)):
                    item[name] = item.get(name, 0) + int(predicted*scale >= area)
    local = (dict(totals), confusion, wordings)
    shards = [local]
    if world > 1:
        shards = [None] * world
        dist.all_gather_object(shards, local)
    report = summarize(shards)
    if probe is not None:
        report["decoder_probe"] = probe.finish(cases)
    if diagnostics:
        parts = [dict(details)]
        if world > 1:
            parts = [None] * world
            dist.all_gather_object(parts, dict(details))
        merged = defaultdict(Counter)
        for part in parts:
            for key, stats in part.items():
                merged[key].update(stats)
        report["spatial_diagnostics"] = {k: scores(v) for k, v in merged.items()}
    if review:
        if world > 1:
            chunks = [None] * world
            dist.all_gather_object(chunks, cases)
            cases = [row for chunk in chunks for row in chunk]
        report["review"] = sorted(cases, key=lambda c: c["id"])
    return report
