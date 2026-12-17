"""Summaries and spatial-group bootstrap intervals for the seven user-priority categories."""
from collections import Counter

import numpy as np

from qwen_rs.diagnostics import scores
from scripts.land_experiment import LAND, CATEGORIES, KEYS, VALID, ROOT, check_seven
from scripts.native_report import paired_iou, table
from scripts.night import checksum, parse, require


def collapse(report):
    detail = {}
    counts = {}
    for k, label in zip(KEYS, CATEGORIES):
        rows = {key: r for key, r in report["by_source"].items() if key.startswith(f"segment/default/{k}@")}
        c = Counter()
        edges = Counter()
        by_group = {}
        for key, row in rows.items():
            c.update({f: row.get(f, 0) for f in ("tp", "fp", "fn", "empty_pixels", "empty_fp", "routed")})
            e = report["spatial_diagnostics"][key]
            edges.update({f: e[f] for f in ("pred_edges", "pred_hit", "gold_edges", "gold_hit")})
            by_group[key] = (row["tp"], row["tp"]+row["fp"]+row["fn"])
        counts[label] = by_group
        detail[label] = dict(iou=c["tp"]/max(1, c["tp"]+c["fp"]+c["fn"]), edge=scores(edges)["boundary_f1"],
                             recall=c["tp"]/max(1, c["tp"]+c["fn"]),
                             precision=c["tp"]/max(1, c["tp"]+c["fp"]), routed=c["routed"],
                             empty_area=c["empty_fp"]/max(1, c["empty_pixels"]))
    metrics = report["metrics"]["segment/default"]
    return dict(classes=detail, routed=metrics["routed"], iou=metrics["foreground_iou"],
                macro=sum(v["iou"] for v in detail.values())/len(detail),
                edge=sum(v["edge"] for v in detail.values())/len(detail),
                empty_area=metrics["empty_false_pixel_rate"]), counts


def aggregate(arms, done):
    truth = None
    scores_by_arm, counts = {}, {}
    for name in arms:
        folder = ROOT/name
        for variant in ("seven", "reword"):
            dest = folder/variant
            if not (dest/"checked.json").exists():
                require(not done, "Seven-category validation not complete")
                continue
            require(parse(dest/"checked.json") == dict(manifest=VALID, result=checksum(dest/"result.json")),
                    "Unverified seven-category result")
            data = parse(dest/"result.json")
            gold = check_seven(data, parse(folder/"checked.json")["sha256"], variant)
            require(truth is None or gold == truth, "Seven-category ground truth changed")
            truth = gold
            summary, grouped = collapse(data)
            scores_by_arm.setdefault(name, {})[variant] = summary
            if variant == "seven":
                counts[name] = grouped
    intervals = {}
    if done:
        for label in CATEGORIES:
            order = sorted(counts["repeat"][label])
            values = np.asarray([[counts[n][label][group] for n in ("repeat", "diverse")] for group in order])
            diff = paired_iou(values[:, :, 0], values[:, :, 1])
            intervals[label] = [float(field[1]) for field in diff]
    return dict(results=scores_by_arm, delta=intervals, support=parse(LAND/"support.json"))


def land_tables(land, arms):
    results = land["results"]
    rows, per_class, effects = [], [], []
    for name in arms:
        a, b = results[name]["seven"], results[name]["reword"]
        rows.append([name, a["routed"], a["macro"], a["iou"], a["edge"], a["empty_area"], b["macro"], b["routed"]])
    for i, label in zip(KEYS, CATEGORIES):
        stats = land["support"]["train"][str(i)]
        valid = land["support"]["val"][str(i)]
        detail = [results[n]["seven"]["classes"][label] for n in arms]
        per_class.append([label, stats["scenes"], valid["scenes"], stats["fraction"], *(r["iou"] for r in detail)])
        effects.append([label, *(f"{v:+.3f}" for v in land["delta"][label]), detail[2]["edge"],
                        detail[3]["edge"], detail[2]["precision"], detail[2]["recall"]])
    return ["## 七类主验证",
            "每类 80 条有目标、20 条空标注，共 350 张双指令影像。居民地用房屋建筑近似。"
            "每类 IoU 分别按像素汇总，七类均值对地类等权。低于 700 的路由数表示部分指令分流错误，按空输出计分。",
            table(["版本", "路由正确 / 700", "七类均值", "像素 IoU", "边界 F1 均值", "空标注图预测面积", "改写均值", "改写路由正确"], rows),
            "正图景数和前景比例按 diverse 所用窗口统计。前景比例按该类正图中的有效像素汇总。",
            table(["地类", "训练景数", "验证景数", "训练正图前景比例", *arms], per_class),
            "更多窗口相对重复窗口的 IoU 差值及 95% 区间，单位为百分点。按独立划分时使用的空间分组配对重采样 2,000 次。"
            "区间未计入重复训练波动。更多同景窗口的效果不能直接外推到新地区。",
            table(["地类", "差值", "下界", "上界", "diverse 边界 F1", "contour 边界 F1", "diverse 精确率", "diverse 召回率"], effects)]
