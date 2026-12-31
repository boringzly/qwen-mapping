"""Joint train, evaluate and predict with one Qwen3-VL checkpoint."""
import argparse
import json
import math
import os
from pathlib import Path

import torch
from PIL import Image

from qwen_rs.backbone import DEFAULT_MODEL
from qwen_rs.data import datasets, model_inputs, read_inputs, read_nir
from qwen_rs.model import decode
from qwen_rs.runtime import evaluate, open_checkpoint


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    t = commands.add_parser("train")
    source = t.add_mutually_exclusive_group()
    source.add_argument("--model", default=DEFAULT_MODEL, help="Qwen3-VL Instruct folder or HF ID")
    source.add_argument("--smoke", choices=("dense", "moe"), help="tiny CPU fixtures only")
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--max-steps", type=int, default=-1)
    t.add_argument("--size", type=int, help="long side, multiple of 32")
    t.add_argument("--train-sizes", type=int, nargs="+",
                   help="Choose one of these global long sides per training image, keeping native RGB")
    t.add_argument("--rank", type=int, default=8)
    t.add_argument("--text-layers", type=int, default=4)
    t.add_argument("--vision-layers", type=int, default=0)
    t.add_argument("--multiscale", action="store_true", help="Fuse fine, middle and coarse features")
    t.add_argument("--local-match", action="store_true", help="Bidirectional local matching of the two dates")
    t.add_argument("--detail-gate", action="store_true", help="Gated fine and dilated spatial context")
    t.add_argument("--native-fusion", action="store_true", help="Fuse original RGB details with Qwen context")
    t.add_argument("--adaptive-fusion", action="store_true", help="Weight native detail by prompt and location")
    t.add_argument("--small-head", action="store_true", help="Add a stride-two head for small objects")
    t.add_argument("--contour-refine", action="store_true", help="Supervise and refine native segmentation boundaries")
    t.add_argument("--mask-refine", action="store_true", help="Refine native masks with local contrast and context")
    t.add_argument("--land-aux", type=float, default=0., help="Weight of joint satellite class supervision")
    t.add_argument("--edge-decoder", type=float, default=0., help="Directional decoder and contour loss weight")
    t.add_argument("--change-proposal", type=float, default=0., help="16px change proposals and focal supervision")
    t.add_argument("--change-cascade", type=float, default=0., help="Coarse localization and local mask IoU weight")
    t.add_argument("--change-verifier", type=float, default=0., help="Candidate background verification weight")
    t.add_argument("--region-decoder", type=float, default=0., help="Multi-scale region decoder and edge loss weight")
    t.add_argument("--query-decoder", type=float, default=0., help="Four-depth mask query decoder and direct loss")
    t.add_argument("--semantic-bridge", type=float, default=0., help="Per-date dense land supervision and semantic exchange")
    t.add_argument("--mask-flow", type=float, default=0., help="Conditional velocity matching for three-step mask refinement")
    t.add_argument("--local-mask", type=float, default=0., help="Overlapping local change mask supervision")
    t.add_argument("--hard-negative", type=float, default=0., help="Online change background mining")
    t.add_argument("--change-decoder", type=float, default=0., help="Temporal difference decoder and occupancy loss weight")
    t.add_argument("--prompt-edge", type=float, default=0., help="Instruction-conditioned boundary decoder and contour weight")
    t.add_argument("--hires-decoder", action="store_true", help="Stride 8/4/2 mask residuals from native and Qwen features")
    t.add_argument("--pair-align", action="store_true", help="Bidirectional confidence-weighted temporal alignment")
    t.add_argument("--temporal-align", action="store_true", help="Use bidirectional local correspondence at stride 4")
    t.add_argument("--nir-mode", choices=("rgb", "fusion", "dropout", "dual", "distill"), default="rgb")
    t.add_argument("--nir-index", type=Path, help="Training-only index of matched NIR rasters")
    t.add_argument("--native-lr", type=float, help="Learning rate for new local branch (defaults to --lr)")
    t.add_argument("--focus-weight", type=float, default=0., help="Extra spatial supervision for small and boundary pixels")
    t.add_argument("--seg-focus", type=float, default=0., help="Additional segmentation boundary weight")
    t.add_argument("--change-focus", type=float, default=0., help="Additional small-change pixel weight")
    t.add_argument("--hard-background", type=float, default=0., help="Extra loss on hard negatives in positive change pairs")
    t.add_argument("--land-ranking", type=float, default=0., help="Override paired ranking for broad land-cover queries")
    t.add_argument("--parcel-positive", type=float, default=0., help="Override foreground weight for parcel lines")
    t.add_argument("--land-d4", action="store_true", help="Synchronized flips and quarter turns for broad land-cover queries")
    t.add_argument("--date-jitter", action="store_true", help="Mild brightness and contrast perturbations on one change date")
    t.add_argument("--map-teacher", choices=("land","change","sam","both","all","land_sam"), help="Verified training-only spatial guidance")
    t.add_argument("--map-source", type=Path, default=Path("runs/maps-v1"))
    t.add_argument("--evidence-decoder",type=int,choices=range(14),default=0,
                   help="RGB experts: 1 aligned, 2 context, 3 both, 4 map, 5 proposals, 6 geo, 7 semantic, 8 video, 9 joint, 10 joint + DINOv3 SAT, 11 joint + SSL4EO, 12/13 frequency variants of 8/10")
    t.add_argument("--synonyms",action="store_true",help="Train consistent masks for paraphrases of the same land class")
    t.add_argument("--dino-layers",type=int,choices=(0,1,2,4),default=0,help="Tune only the last N DINOv3 blocks")
    t.add_argument("--dino-lr",type=float,default=None,help="Separate DINOv3 tail learning rate")
    t.add_argument("--deep-fusion",action="store_true",help="Cross-attend aligned DINO and Qwen depths")
    t.add_argument("--fine-land",action="store_true",help="Native-resolution subpixel edge decoder")
    t.add_argument("--region-mining",type=float,default=0.,help="Online hard change regions and fine mask loss")
    t.add_argument("--map-objective",default="",help="Extra training supervision for the native map head")
    t.add_argument("--label-head",choices=("direct","diffusion","flow","feedback","onepass","categorical"),default="",
                   help="Mask decoders, onepass map control or categorical map flow")
    t.add_argument("--visual-source",type=Path,help="DINOv3 SAT directory (10) or SSL4EO weights (11)")
    t.add_argument("--teacher-prefix",type=Path,help="Original manifest for teacher coverage in an extended training split")
    t.add_argument("--geo-weights",type=Path,help="Verified SSL4EO RGB file for mode 6 initialization")
    t.add_argument("--map-weight", type=float, default=.3)
    t.add_argument("--land-exclusion", type=float, default=0., help="Penalize cross-class pixels for paired land-cover queries")
    t.add_argument("--land-contour", type=float, default=0., help="Soft contour Dice weight on broad land-cover masks")
    t.add_argument("--land-sides", type=float, default=0., help="Supervise inner and outer bands of land-cover edges")
    t.add_argument("--change-tversky", type=float, default=0., help="Weight of the precision-oriented change objective")
    t.add_argument("--change-rescue", type=float, default=0., help="Encourage hits on small positive change pairs")
    t.add_argument("--change-guard", type=float, default=0., help="Suppress strong responses away from annotated change")
    t.add_argument("--tile-overlap", type=float, default=0., help="Local overlap and hard background loss on land and change masks")
    t.add_argument("--zoom-land", action="store_true", help="Train with synchronized crops of land boundaries")
    t.add_argument("--zoom-change", action="store_true", help="Train with matched two-date crops")
    t.add_argument("--empty-guard", type=float, default=0., help="Penalize high scores on empty change pairs")
    t.add_argument("--presence-weight", type=float, default=0., help="Pair-level change classification weight")
    t.add_argument("--pair-queries", action="store_true", help="Train distinct class requests on one shared image")
    t.add_argument("--pair-weight", type=float, default=.25, help="Weight for matched vs swapped query ranking")
    t.add_argument("--external-eval", action="store_true", help="Skip trainer loss evaluation; run evaluate separately")
    t.add_argument("--expert-layers", type=int, default=0)
    t.add_argument("--checkpoint-text", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--vision-lr", type=float, help="Learning rate for unfrozen visual blocks (default 0.05 x lr)")
    t.add_argument("--warmup-ratio", type=float, default=0.)
    t.add_argument("--save-steps", type=int, default=0, help="Periodic recovery checkpoints, 0 for epoch only")
    t.add_argument("--workers", type=int, default=0)
    t.add_argument("--balance-sources", action="store_true", help="Weight spatial losses by task and source frequency")
    t.add_argument("--box-iou-weight", type=float, default=0., help="Auxiliary GIoU loss for matched centers")
    t.add_argument("--center-pos-weight", type=float, default=1., help="Positive center focal loss multiplier")
    t.add_argument("--segment-pos-weight", type=float, default=1., help="Segmentation BCE positive weight")
    t.add_argument("--change-pos-weight", type=float, default=1., help="Change BCE positive weight")
    t.add_argument("--accumulate", type=int, default=4)
    t.add_argument("--seed", type=int, default=42)
    start = t.add_mutually_exclusive_group()
    start.add_argument("--resume")
    start.add_argument("--init-from", type=Path, help="Warm start from an adapter, without optimizer state")
    e = commands.add_parser("evaluate")
    e.add_argument("--review-change", action="store_true", help="Save private per-pair counts for label review")
    e.add_argument("--probe-masks", action="store_true",
                   help="Also compare fixed mask decoders on the same predictions. Requires --review-change")
    e.add_argument("--spatial-diagnostics", action="store_true", help="Native segment boundary F1 and small-box recall")
    e.add_argument("--split", choices=["val", "test"], default="val")
    e.add_argument("--extra-thresholds", type=float, nargs="+", default=[],
                   help="Additional diagnostic detector thresholds; does not change the primary metric")
    r = commands.add_parser("predict")
    r.add_argument("--prompt", required=True)
    r.add_argument("--vector",action="store_true",help="Cartographic adapter: predict line segments and export closed regions")
    r.add_argument("--map",action="store_true",help="Generate an entire land-cover or binary change raster")
    r.add_argument("--map-steps",type=int,choices=(1,4),help="Compare one vs four steps on categorical weights")
    r.add_argument("--experts", choices=("auto","auto-review","auto-fusion","auto-compact","auto-paths","auto-generated","auto-consensus","sam","joint","aligned","fusion","vote","pyramid","support",
                                          "sam-land","sam-centered","latent-map","latent-boundary",
                                          "sam-flux","sam-flux-centered","temporal","temporal-small"),
                   help="auto dispatch, auto-review for a second change opinion, auto-fusion for the "
                        "Qwen and FLUX.2 temporal decoder, auto-compact for two temporal decoders, "
                        "auto-paths for independent land decoding with compact change review, "
                        "auto-generated for local review with a generated FLUX.2 VAE map, "
                        "auto-consensus for the same map with temporal pixel voting, SAM, joint review, "
                        "512 RGB land experts, temporal review or temporal-small "
                        "whole-mask selection (aligned 512 or 1024 RGB pairs)")
    r.add_argument("--compare-masks", action="store_true",
                   help="Also write experimental mask variants for a native RGB checkpoint")
    r.add_argument("--images", type=Path, required=True, nargs="+")
    r.add_argument("--nir", type=Path, help="Optional aligned uint8 NIR sidecar for single-image segmentation")
    for sub in [e, r]:
        sub.add_argument("--checkpoint", type=Path, required=True)
        sub.add_argument("--model", help="relocated folder for the same pretrained backbone")
        sub.add_argument("--threshold", type=float, default=.3, help="detector confidence")
        sub.add_argument("--size", type=int, help="override global long side (default: checkpoint value)")
    for sub in [t, e]:
        sub.add_argument("--data", type=Path, default=Path("data/demo"))
    for sub in [t, e, r]:
        sub.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.action == "train":
        if (a.nir_mode != "rgb") != (a.nir_index is not None) or (a.nir_index and not a.native_fusion):
            p.error("Non-RGB training requires --nir-index, --nir-mode and --native-fusion together")
        if a.smoke:
            a.model = "tiny-" + a.smoke
        a.size = a.size or (96 if a.smoke else 512)
        if a.size < 32 or a.size % 32 or min(a.accumulate, a.epochs) < 1 or a.lr <= 0:
            p.error("Invalid training size, accumulation, learning rate or epoch count")
        if a.vision_lr is not None and not a.vision_layers:
            p.error("--vision-lr requires --vision-layers")
        if a.vision_lr is None:
            a.vision_lr = a.lr * .05
        if (a.native_lr is not None or a.adaptive_fusion or a.small_head or a.contour_refine
                or a.temporal_align or a.mask_refine or a.zoom_land or a.zoom_change
                or a.land_aux or a.edge_decoder or a.change_decoder or a.prompt_edge
                or a.hires_decoder or a.pair_align or a.region_decoder or a.query_decoder) and not a.native_fusion:
            p.error("Native branch options require --native-fusion")
        if (a.dino_layers or a.deep_fusion or a.fine_land or a.label_head or a.region_mining) and a.evidence_decoder!=10:
            p.error("Satellite extensions require --evidence-decoder 10")
        if a.dino_lr is not None and (not a.dino_layers or not math.isfinite(a.dino_lr) or a.dino_lr<=0):
            p.error("--dino-lr needs --dino-layers and a positive finite learning rate")
        if a.map_objective:
            from qwen_rs.map_objectives import STUDIES
            if a.map_objective not in STUDIES or a.label_head not in ("onepass","categorical"):
                p.error("--map-objective requires a registered loss and a native map head")
        if not math.isfinite(a.region_mining) or a.region_mining<0:
            p.error("--region-mining must be non-negative and finite")
        if a.evidence_decoder and (not a.query_decoder or a.nir_mode!="rgb"):
            p.error("--evidence-decoder requires --query-decoder and RGB")
        if a.evidence_decoder>=3 and not a.semantic_bridge:
            p.error("RGB refinement needs --semantic-bridge")
        if a.synonyms and a.evidence_decoder not in (7,9,10,11,13):
            p.error("Synonyms require a semantic readout")
        if a.teacher_prefix and not a.map_teacher:
            p.error("Teacher prefix requires teacher supervision")
        if (a.semantic_bridge or a.mask_flow) and not a.query_decoder:
            p.error("Semantic exchange and flow require --query-decoder")
        if a.semantic_bridge and (a.land_aux or a.nir_mode!="rgb"):
            p.error("The semantic bridge uses its own RGB land head")
        if (a.change_proposal or a.local_mask or a.hard_negative or a.change_cascade) and not a.change_decoder:
            p.error("Small-change options require --change-decoder")
        if a.change_verifier and not a.change_cascade:
            p.error("--change-verifier requires --change-cascade")
        if a.change_cascade and a.change_proposal:
            p.error("Choose one change proposal head")
        if a.region_decoder and (a.edge_decoder or a.prompt_edge or a.contour_refine):
            p.error("The region decoder already has a boundary head")
        if a.prompt_edge and (a.edge_decoder or a.contour_refine):
            p.error("Choose one boundary decoder")
        if a.pair_align and a.temporal_align:
            p.error("Choose one native alignment method")
        if a.land_aux and a.nir_mode!="rgb":
            p.error("Joint land supervision uses the RGB training path")
        if a.native_lr is None:
            a.native_lr = a.lr
        if not math.isfinite(a.native_lr) or a.native_lr <= 0 or not math.isfinite(a.focus_weight) or a.focus_weight < 0:
            p.error("Expected finite --native-lr > 0 and --focus-weight >= 0")
        if not 0 <= a.warmup_ratio < 1 or min(a.workers, a.save_steps) < 0:
            p.error("Invalid warmup ratio, worker count or checkpoint interval")
        if any(not math.isfinite(v) or v < 0 for v in
               (a.seg_focus,a.change_focus,a.hard_background,a.land_ranking,a.parcel_positive,
                a.land_exclusion,a.land_contour,a.land_sides,a.change_tversky,a.change_rescue,a.change_guard,
                a.tile_overlap,a.empty_guard,a.land_aux,a.edge_decoder,a.change_decoder,a.prompt_edge,
                a.change_proposal,a.local_mask,a.hard_negative,a.change_cascade,a.change_verifier,a.region_decoder,
                a.query_decoder,a.semantic_bridge,a.mask_flow)):
            p.error("Expected finite nonnegative supervision weights")
        if any(not math.isfinite(x) or x < 0 for x in (a.box_iou_weight, a.pair_weight, a.presence_weight)):
            p.error("GIoU, ranking and presence weights must be finite and non-negative")
        if any(not math.isfinite(x) or x <= 0 for x in (a.segment_pos_weight, a.change_pos_weight,
                                                        a.center_pos_weight, a.vision_lr, a.lr)):
            p.error("Positive weights must be finite and greater than zero")
    elif a.action=="evaluate" and a.probe_masks and not a.review_change:
        p.error("--probe-masks requires --review-change")
    elif a.size is not None and (a.size < 32 or a.size % 32):
        p.error("--size must be a positive multiple of 32")
    elif any(not 0 <= x <= 1 for x in (a.threshold, *getattr(a, "extra_thresholds", []))):
        p.error("--threshold must be between 0 and 1")
    return a


@torch.no_grad()
def inference(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(2)
    model, meta = open_checkpoint(a.checkpoint, device, a.model)
    native = meta["tuning"].get("native_fusion", False)
    report = {"smoke": meta["smoke"], "model": meta["model"], "threshold": a.threshold}
    side = getattr(a, "size", None) or meta["size"]
    report["global_side"] = side
    if a.action == "evaluate":
        probe_masks = getattr(a, "probe_masks", False)
        if probe_masks and not native:
            raise ValueError("Decoder probes need native RGB inputs")
        _, val, test = datasets(a.data, side, native)
        if a.split == "test" and test is None:
            raise ValueError("Test split unavailable. Supply instructions_test.jsonl or use --split val")
        report.update(split=a.split, **evaluate(model, test if a.split == "test" else val, device,
                                               a.threshold, a.extra_thresholds, review=a.review_change,
                                               diagnostics=a.spatial_diagnostics, probe_masks=probe_masks))
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        a.out.mkdir(parents=True, exist_ok=False)
        if a.review_change:
            with (a.out/"review.jsonl").open("x", encoding="utf8") as stream:
                for row in report.pop("review"):
                    stream.write(json.dumps(row, ensure_ascii=False)+"\n")
    else:
        experts_mode=getattr(a,"experts",None)
        if experts_mode and (not native or getattr(a,"nir",None) is not None):
            raise ValueError("Expert comparison requires a native RGB checkpoint and RGB inputs")
        from qwen_rs.raster_predict import map_request,generate
        if a.vector or a.map or a.map_steps or map_request(a.prompt):
            if experts_mode or a.compare_masks or a.nir or not native:
                raise ValueError("Map mode needs a native RGB checkpoint without extra inference branches")
            generate(model,a,meta,side,device,report)
            return
        inputs, size = read_inputs(a.images, side, native)
        compare = getattr(a, "compare_masks", False)
        if compare and not native:
            raise ValueError("--compare-masks requires a native RGB checkpoint")
        if getattr(a, "nir", None) is not None:
            if len(a.images) != 1 or model.spectral is None:
                raise ValueError("--nir requires one RGB image and an NIR-enabled checkpoint")
            inputs["nir"] = read_nir(a.nir, size)
        pixels = model_inputs(inputs, device)
        pred = model(**pixels, prompt=a.prompt)
        report["nir_used"] = "nir" in inputs and pred["task"] == "segment"
        output = decode(pred, size, a.threshold)
        report.update(prompt=a.prompt, task=pred["task"], size=size,
                      route_probability=pred["route"].softmax(-1).max().item())
        a.out.mkdir(parents=True, exist_ok=False)
        if pred["task"] == "detect":
            report.update(boxes=output, coordinates="xyxy_pixels")
        else:
            Image.fromarray(output.byte().cpu().numpy()*255).save(a.out/"mask.png")
            report.update(mask="mask.png")
            if compare:
                from qwen_rs.decoder_probe import CD, SEG, VERSION, variants
                masks = variants(pred, size, pixels["native"])
                if not torch.equal(masks[0], output):
                    raise ValueError("Primary decoder mismatch")
                keys = SEG if pred["task"]=="segment" else CD
                layers = {}
                for key,mask in zip(keys,masks,strict=True):
                    filename = "mask.png" if key=="base" else f"mask-{key}.png"
                    if key!="base":
                        Image.fromarray(mask.byte().cpu().numpy()*255).save(a.out/filename)
                    layers[key] = dict(file=filename,foreground=int(mask.sum()),
                                       changed=int((mask!=output).sum()))
                report.update(decoders=layers,decoder_version=VERSION)
        if experts_mode:
            from scripts.expert_predict import experts
            report["experts"]=experts(pred,inputs,a.prompt,a.out,experts_mode)
    s = json.dumps(report, ensure_ascii=False, indent=2)
    (a.out/"result.json").write_text(s, encoding="utf8")
    print(s)


if __name__ == "__main__":
    args = cli()
    if args.action == "train":
        from qwen_rs.swift_trainer import train
        train(args)
    elif args.action == "evaluate" and int(os.getenv("WORLD_SIZE", "1")) > 1:
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.distributed.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        try:
            inference(args)
        finally:
            torch.distributed.destroy_process_group()
    else:
        inference(args)
