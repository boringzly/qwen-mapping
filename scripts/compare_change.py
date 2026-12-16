"""Check matched populations, route counts and metrics before exporting aggregate results."""
import argparse
import hashlib
import json
import math
from pathlib import Path


VAL_HASH = "7a8f92b2ad74449dd60fb6742e44a99d156cd43fefb3a65634b840978f4ad615"


def parse(path):
    return json.loads(path.read_text(encoding="utf8"))


def metrics(report):
    if report["smoke"] or report["threshold"] != .3 or report["split"] != "val":
        raise ValueError("Unexpected evaluation configuration")
    groups = report["metrics"]
    change = report["by_source"]["change/default/cd"]
    legacy = report["by_source"]["change/default/1"]
    seg, det = groups["segment/default"], groups["detect/default"]
    rows = [change, legacy, seg, det]
    if [r["n"] for r in rows] != [512, 48, 64, 64] or change["empty"] != 256:
        raise ValueError("Missing evaluation rows")
    if report["route_errors"] or any(r["n"] != r["routed"] for r in rows):
        raise ValueError("Inspect route errors before interpreting false alarms")
    for field in ("n", "tp", "fp", "fn", "routed", "empty", "empty_errors"):
        if change[field] + legacy[field] != groups["change/default"][field]:
            raise ValueError("Inconsistent totals for "+field)
    truth = [(r["n"], r["empty"], r["tp"]+r["fn"], r.get("empty_pixels")) for r in rows]
    tp, fp, fn = (change[k] for k in ("tp", "fp", "fn"))
    ratios = dict(foreground_iou=tp/(tp+fp+fn), positive_only_iou=tp/(tp+fp+fn-change["empty_fp"]),
                  empty_image_error_rate=change["empty_errors"]/change["empty"],
                  empty_false_pixel_rate=change["empty_fp"]/change["empty_pixels"])
    if any(not math.isclose(v, change[k]) for k, v in ratios.items()):
        raise ValueError("Inconsistent mask metrics")
    values = [ratios["foreground_iou"], ratios["positive_only_iou"], tp/max(1, tp+fp), tp/(tp+fn),
              f'{change["empty_errors"]} / {change["empty"]}', ratios["empty_false_pixel_rate"],
              legacy["foreground_iou"], seg["foreground_iou"], det["f1_at_50"]]
    return truth, values


def compare(data, runs):
    truth, output, pilots = None, [], []
    for name in ("512", "768", "positive", "mixed"):
        folder = data/"cd-baseline-v1" if name.isdecimal() else data/"cd-pilot-v2"/name
        if hashlib.sha256((folder/"instructions_val.jsonl").read_bytes()).hexdigest() != VAL_HASH:
            raise ValueError("Validation manifest changed")
        run = runs/f"cd-{name}-v1"
        report = parse(run/"validation/result.json")
        current, values = metrics(report)
        if not name.isdecimal():
            total = report["by_source"]["change/default/cd"]
            parts = [report["change_by_area"]["cd/"+s] for s in ("empty", "le_1pct", "gt_1pct")]
            for key in ("n", "tp", "fp", "fn", "empty", "empty_errors"):
                if sum(p[key] for p in parts) != total[key]:
                    raise ValueError("Area strata do not add up")
            pilots.append(parts)
        if truth is not None and truth != current:
            raise ValueError("Different ground truth populations")
        truth = current
        output.append(values)
    settings = [parse(runs/f"cd-{arm}-v1"/"final"/"rs.json") for arm in ("positive", "mixed")]
    if settings[0] != settings[1] or settings[0]["init_from"] != "runs/full768-v1/final":
        raise ValueError("Mismatched pilot settings")
    print("| 指标 | 原 512 | 原 768 | 续训仅正样本 | 续训正负混合 |")
    print("|---|---:|---:|---:|---:|")
    labels = ["新变化 IoU", "其中正样本 IoU", "变化像素精确率", "变化像素召回率", "负样本误报图数",
              "负样本误报面积占比", "原变化 IoU", "原分割 IoU", "原检测 F1"]
    for label, values in zip(labels, zip(*output)):
        fields = [x if isinstance(x, str) else f"{x:.3%}" for x in values]
        print("| "+label+" | "+" | ".join(fields)+" |")
    print("\n| 面积分组 | 对数 | 续训仅正样本 | 续训正负混合 |")
    print("|---|---:|---:|---:|")
    for a, b in zip(*pilots):
        if (a["n"], a["tp"]+a["fn"]) != (b["n"], b["tp"]+b["fn"]):
            raise ValueError("Different ground truth in area band")
    for key in ("0.1", "1"):
        x, y = [p[0][f"fp_ge_{key}pct"] for p in pilots]
        print(f'| 无变化且误报面积 ≥ {key}% 的图数 | {pilots[0][0]["n"]} | {x} | {y} |')
    for i, label in enumerate(("≤ 1%", "> 1%"), 1):
        x, y = [p[i]["tp"]/(p[i]["tp"]+p[i]["fn"]) for p in pilots]
        print(f'| 变化面积 {label} 的像素召回率 | {pilots[0][i]["n"]} | {x:.3%} | {y:.3%} |')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    compare(**vars(parser.parse_args()))
