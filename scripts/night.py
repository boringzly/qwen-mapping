"""One isolated GPU lane for matched 4B experiments, or a read-only report."""
import argparse
import json
import math
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from scripts.compare_change import VAL_HASH, metrics, parse
from scripts.ratio_data import CHANGE_HASH, LEGACY_HASH, check_val, checksum, read, require

DATA = Path("/data")
POOL = DATA/"cd-ratio-v1"
BASE = Path("runs/full768-v1")
OUT = Path("runs/night-v1")
BASE_HASH = "b54c16ae853833d96fd4f9b67f71c930f51856b14092e582e9492044c1e8f744"
LANES = (("equal", "match", "detail", "temporal"), ("double", "presence", "deep", "combined"))
FLAGS = {
    "equal": [], "double": [], "match": ["--local-match"],
    "detail": ["--detail-gate"], "presence": ["--presence-weight", ".15"], "deep": [],
    "temporal": ["--local-match", "--presence-weight", ".15"],
    "combined": ["--local-match", "--presence-weight", ".15", "--detail-gate"],
}
PHASES = ("pilot", "legacy", "change")
EVAL = {"pilot": (DATA/"cd-baseline-v1", VAL_HASH, 688),
        "legacy": (DATA/"blue17", LEGACY_HASH, 9412),
        "change": (DATA/"cd-val-v1", CHANGE_HASH, 22248)}


def atomic(path, content):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(content, encoding="utf8")
    tmp.replace(path)


def arm(name):
    return "double" if name == "double" else "equal"


def train_args(name, resume=None):
    start = ["--resume", str(resume)] if resume else ["--init-from", str(BASE/"final")]
    return ["train", "--model", "/models/Qwen3-VL-4B-Instruct", *start, "--data", str(POOL/arm(name)),
            "--size", "768", "--vision-layers", "8" if name == "deep" else "4",
            "--multiscale", "--pair-queries", "--pair-weight", ".25", "--external-eval",
            "--lr", "3e-5", "--vision-lr", "1e-6", "--warmup-ratio", ".05",
            "--balance-sources", "--segment-pos-weight", "2", "--change-pos-weight", "8",
            "--box-iou-weight", "1", "--center-pos-weight", "2", "--no-checkpoint-text",
            "--seed", "42", "--accumulate", "4", "--workers", "2", "--save-steps", "500",
            "--epochs", "1", "--out", str(OUT/name), *FLAGS[name]]


def check_weights(name, *, folder=None, native=False, pairs=800, units=5200):
    import torch
    from safetensors.torch import load_file
    folder = folder or OUT/name
    meta = parse(folder/"final/rs.json")
    tune = meta["tuning"]
    require(not meta["smoke"] and meta["size"] == 768 and meta["pairs"] == pairs
            and meta["train_units"] == units and meta["seed"] == 42, "Unexpected training budget")
    require(tune["vision_layers"] == (8 if name == "deep" else 4) and tune["multiscale"]
            and tune.get("native_fusion", False) == native
            and tune["local_match"] == ("--local-match" in FLAGS[name])
            and tune["detail_gate"] == ("--detail-gate" in FLAGS[name])
            and tune["presence"] == ("--presence-weight" in FLAGS[name]), "Model flags changed")
    path = folder/"final/rs.safetensors"
    sha = checksum(path)
    require(sha == checksum(folder/f"checkpoint-{units//4}/rs.safetensors"), "Not the last checkpoint")
    weights = load_file(str(path))
    require(all(torch.isfinite(t).all().item() for t in weights.values()), "Non-finite weights")
    if native:
        for task in ("segment", "change", "detect"):
            key = f"native_fusion.readout.{task}.weight"
            require(bool(torch.count_nonzero(weights[key])), "Inactive native readout for "+task)
    return dict(sha256=sha, parameters=sum(t.numel() for t in weights.values()))


def check_result(phase, report):
    require(report["split"] == "val" and report["threshold"] == .3 and not report["smoke"],
            "Expected an automatic routing run at the fixed threshold")
    rows = report["metrics"]
    require(sum(r["n"] for r in rows.values()) == EVAL[phase][2], "Incomplete evaluation")
    require(not report["route_errors"] and all(r["n"] == r["routed"] for r in rows.values()),
            "Check route errors before comparing masks")
    if phase == "pilot":
        metrics(report)
    for k, r in rows.items():
        by_source = [s for key, s in report["by_source"].items() if key.startswith(k+"/")]
        for field in ("n", "tp", "fp", "fn", "empty", "empty_errors", "routed"):
            require(sum(s[field] for s in by_source) == r[field], "Source totals disagree")
        tp, fp, fn = r["tp"], r["fp"], r["fn"]
        mult = 2 if k == "detect/default" else 1
        score = r["f1_at_50"] if mult == 2 else r["foreground_iou"]
        require(math.isclose(score, mult*tp/max(1, mult*tp+fp+fn)), "Score mismatch")
    if phase == "change":
        row = rows["change/default"]
        require(row["empty"] == 12603, "Wrong count of empty pairs")
        bands = [report["change_by_area"]["cd/"+k] for k in ("empty", "le_1pct", "gt_1pct")]
        for key in ("tp", "fp", "fn", "n"):
            require(sum(b[key] for b in bands) == row[key], "Area strata disagree")
        require(bands[0]["fp"] == row["empty_fp"] and math.isclose(
            row["empty_false_pixel_rate"], row["empty_fp"]/row["empty_pixels"]), "False area mismatch")
    # Legacy segmentation reports predate empty-pixel counts.
    return {k: (r["n"], r["empty"], r["tp"]+r["fn"], r.get("empty_pixels") if k.startswith("change/") else None)
            for k, r in report["by_source"].items()}


def reference(phase):
    return {"pilot": Path("runs/cd-768-v1/validation"), "legacy": BASE/"validation",
            "change": BASE/"change-validation"}[phase]/"result.json"


def check_review(folder, report):
    """Save only a short private review queue. Never feed it back into training."""
    rows = list(read(folder/"review.jsonl"))
    total = report["metrics"]["change/default"]
    require(len(rows) == len({r["id"] for r in rows}) == total["n"], "Incomplete case log")
    for field in ("tp", "fp", "fn"):
        require(sum(r[field] for r in rows) == total[field], "Case counts disagree")
    negative = [r for r in rows if not r["positive"] and r["confident_fp"]]
    missed = [r for r in rows if r["positive"] and not r["tp"]]
    negative.sort(key=lambda r: -r["confident_fp"]/r["pixels"])
    missed.sort(key=lambda r: -r["positive"]/r["pixels"])
    atomic(folder/"review-shortlist.json", json.dumps(dict(empty=negative[:25], missed=missed[:25]), indent=2))


def consensus(logs):
    """Intersect per-pair review flags. Agreement does not prove a labeling error."""
    empty, missed = [], []
    for rows in zip(*logs, strict=True):
        require(len({(r["id"], r["pixels"], r["positive"]) for r in rows}) == 1, "Review rows changed")
        first = rows[0]
        if not all(r["routed"] for r in rows):
            continue
        if not first["positive"]:
            minimum = min(r["confident_fp"] for r in rows) / first["pixels"]
            if minimum >= .001:
                empty.append(dict(id=first["id"], min_confident_fraction=minimum))
        elif all(not r["tp"] for r in rows):
            missed.append(dict(id=first["id"], labeled_fraction=first["positive"]/first["pixels"]))
    empty.sort(key=lambda r: -r["min_confident_fraction"])
    missed.sort(key=lambda r: -r["labeled_fraction"])
    return empty, missed


def invoke(log, args, timeout):
    with log.open("a", encoding="utf8") as stream:
        print(json.dumps(args), file=stream, flush=True)
        subprocess.run([sys.executable, "-u", "mapping.py", *args], check=True,
                       stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)


def train_run(folder, digest, arguments, *, init_hash=BASE_HASH, timeout=7200):
    provenance = dict(args=arguments(None), init=init_hash, train=digest)
    record = folder.with_suffix(".plan.json")
    if record.exists():
        require(parse(record) == provenance, "Training plan changed")
    else:
        require(not folder.exists(), "Untracked output directory")
        atomic(record, json.dumps(provenance, indent=2))
    if not (folder/"final/rs.json").exists():
        resume = None
        if folder.exists() and any(folder.iterdir()):
            checkpoints = sorted(folder.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
            needed = ("optimizer.pt", "scheduler.pt", "trainer_state.json", "rs.json",
                      "rs.safetensors", "rng_state.pth")
            for ckpt in reversed(checkpoints):
                if all((ckpt/k).is_file() and (ckpt/k).stat().st_size for k in needed):
                    resume = ckpt
                    break
            require(resume is not None, "No complete checkpoint. Inspect before restarting.")
        invoke(folder.with_suffix(".train.log"), arguments(resume), timeout)


def train(name, digest):
    folder = OUT/name
    train_run(folder, digest, lambda resume: train_args(name, resume))
    info = check_weights(name)
    atomic(folder/"checked.json", json.dumps(info))
    print(name, info, flush=True)


def evaluate(name, phase, *, root=OUT, weights_root=None, diagnostics=False, probe_masks=False):
    folder = (weights_root or root)/name
    dest = root/name/phase
    data, digest, _ = EVAL[phase]
    check_val(data, digest)
    require(checksum(folder/"final/rs.safetensors") == parse(folder/"checked.json")["sha256"],
            "Unverified weights")
    if not (dest/"result.json").is_file():
        require(not dest.exists(), "Inspect incomplete evaluation before resuming")
        flags = ["--review-change"] if phase == "change" else []
        if probe_masks and phase=="change":
            flags.append("--probe-masks")
        if phase == "legacy":
            flags += ["--extra-thresholds", ".15", ".2", ".25", ".4"]
            if diagnostics:
                flags.append("--spatial-diagnostics")
        invoke(root/f"{name}.{phase}.log", ["evaluate", "--checkpoint", str(folder/"final"),
               "--data", str(data), "--split", "val", "--threshold", ".3", "--out", str(dest), *flags],
               14400)
    report = parse(dest/"result.json")
    current = check_result(phase, report)
    require(current == check_result(phase, parse(reference(phase))), "Ground truth changed")
    if phase == "change":
        check_review(dest, report)
    atomic(dest/"checked.json", json.dumps(dict(manifest=digest, result=checksum(dest/"result.json"))))


def lane(index):
    import torch
    torch.set_num_threads(2)
    require(torch.cuda.device_count() == 1, "Each lane needs one isolated GPU")
    require(checksum(BASE/"final/rs.safetensors") == BASE_HASH, "Wrong starting checkpoint")
    audit = parse(POOL/"audit.json")
    require(audit["units"] == 100 and audit["seed"] == 42, "Wrong data budget")
    for phase in PHASES:
        check_val(EVAL[phase][0], EVAL[phase][1])
        check_result(phase, parse(reference(phase)))
    failed = []
    state = OUT/f"lane-{index}.state"
    def mark(text):
        message = f"{datetime.now(timezone.utc).isoformat()} {text}"
        print(message, flush=True)
        atomic(state, message+"\n")
    jobs = [(name, phase) for name in LANES[index] for phase in ("train", "pilot")]
    jobs += [(name, phase) for phase in ("legacy", "change") for name in LANES[index]]
    trained = set()
    for name, phase in jobs:
        if phase != "train" and name not in trained:
            continue
        try:
            mark(f"{name} {phase}")
            if phase == "train":
                digest = checksum(POOL/arm(name)/"instructions_train.jsonl")
                require(digest == audit["arms"][arm(name)]["sha256"], "Training manifest changed")
                train(name, digest)
                trained.add(name)
            else:
                evaluate(name, phase)
        except Exception:
            traceback.print_exc()
            failed.append(f"{name}/{phase}")
            mark("failed "+failed[-1])
    mark("incomplete "+",".join(failed) if failed else "complete")
    return int(bool(failed))


def scores(name):
    values = ["—"]*9
    for phase in PHASES:
        path = reference(phase) if name == "full768" else OUT/name/phase/"result.json"
        if not path.is_file():
            continue
        if name != "full768":
            checked = path.with_name("checked.json")
            if not checked.is_file():
                continue
            require(parse(checked) == dict(manifest=EVAL[phase][1], result=checksum(path)), "Report changed")
        report = parse(path)
        require(check_result(phase, report) == check_result(phase, parse(reference(phase))), "Truth mismatch")
        groups = report["metrics"]
        if phase == "pilot":
            values[0] = report["by_source"]["change/default/cd"]["foreground_iou"]
        elif phase == "legacy":
            values[1:4] = [groups["segment/default"]["foreground_iou"], groups["change/default"]["foreground_iou"],
                           groups["detect/default"]["f1_at_50"]]
        else:
            c = groups["change/default"]
            values[4:] = [c["foreground_iou"], c["tp"]/max(1, c["tp"]+c["fp"]), c["tp"]/(c["tp"]+c["fn"]),
                          c["empty_false_pixel_rate"], report["change_by_area"]["cd/le_1pct"]["foreground_iou"]]
    return [v if isinstance(v, str) else f"{v:.3%}" for v in values]


def summary():
    lines = ["# 4B 联合解译对照", "",
             "旧验证有 9,412 条，新变化验证有 22,248 对。512 对诊断子集包含在新验证内。"
             "掩膜概率阈值 0.5，检测置信度 0.3，匹配 IoU ≥ 0.5。横线表示未完成核验。",
             "", "| 实验 | 512 对 IoU | 旧分割 IoU | 旧变化 IoU | 旧检测 F1 | 新变化 IoU | 新精确率 | 新召回率 | 负图误报面积 | ≤1% 变化 IoU |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("full768", *FLAGS):
        lines.append("| "+" | ".join([name, *scores(name)])+" |")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["lane", "report", "status"])
    parser.add_argument("--index", type=int, choices=[0, 1])
    args = parser.parse_args()
    if args.action == "lane":
        require(args.index is not None, "Supply --index")
        sys.exit(lane(args.index))
    text = summary()
    if args.action == "report":
        if all((OUT/name/"change/checked.json").is_file() for name in FLAGS):
            empty, missed = consensus([read(OUT/name/"change/review.jsonl") for name in FLAGS])
            atomic(OUT/"review-private.json", json.dumps(dict(empty=empty[:50], missed=missed[:50]), indent=2))
            text += (f"\n八组模型均在 {len(empty)} 对负样本上报出至少占图幅 0.1% 的高置信变化像素"
                     f"（概率 ≥ 0.9），另有 {len(missed)} 对正样本的前景在八组中均无命中。"
                     "统计按影像对计算，各组报出的位置可能不同。仅供人工复核，未修改标签。\n")
        atomic(OUT/"REPORT.md", text)
    print(text)
