"""Compare automatic routing on the fixed validation sets. Export aggregate metrics only."""
import argparse
import json
import math
from pathlib import Path


LABELS = {"segment": "语义分割", "change": "变化检测", "detect": "目标检测"}
SOURCES = {1: "双时相变化", 3: "全分类查询", 11: "工业厂区", 12: "风机", 13: "桥梁",
           14: "大坝", 16: "光伏", 17: "尾矿库", 21: "机场", 22: "汽车及井盖",
           24: "运动场", 30: "大棚", 32: "树冠", 35: "水体"}
SPLITS = {"validation": ("完整验证集", 9412), "pilot-validation": ("固定验证子集", 176)}


def read(folder, split):
    result = json.loads((folder / split / "result.json").read_text(encoding="utf8"))
    if result["smoke"] or result["split"] != "val" or result["threshold"] != .3:
        raise ValueError("Expected a pretrained checkpoint, val split and threshold 0.3")
    metrics = result["metrics"]
    if set(metrics) != {task + "/default" for task in LABELS}:
        raise ValueError("Unexpected set of tasks")
    if sum(r["n"] for r in metrics.values()) != SPLITS[split][1]:
        raise ValueError(f"Incomplete {split} in {folder}")
    for key, row in metrics.items():
        sources = [m for k, m in result["by_source"].items() if k.startswith(key + "/")]
        for name in ("n", "routed", "tp", "fp", "fn", "empty", "empty_errors"):
            if sum(v[name] for v in sources) != row[name]:
                raise ValueError(f"Inconsistent totals for {key}/{name}")
    for row in [*metrics.values(), *result["by_source"].values(), *result.get("detector_thresholds", {}).values()]:
        tp, fp, fn = row["tp"], row["fp"], row["fn"]
        k = 2 if "f1_at_50" in row else 1
        if not math.isclose(score(row), k*tp / max(1, k*tp+fp+fn)):
            raise ValueError("Metric inconsistent with raw counts")
    return result


def score(row):
    return row["f1_at_50"] if "f1_at_50" in row else row["foreground_iou"]


def compare(a, b, name):
    if (a["n"], a["tp"] + a["fn"], a["empty"]) != (b["n"], b["tp"] + b["fn"], b["empty"]):
        raise ValueError(f"Validation populations differ for {name}")
    old, new = score(a), score(b)
    metric = "F1@0.5" if "f1_at_50" in a else "前景 IoU"
    return f'| {name} | {a["n"]:,} | {metric} | {old:.2%} | {new:.2%} | {(new-old)*100:+.2f} |'


def render(base, current):
    result = ["# 4B 联合解译验证对照", "",
              "采用相同的验证指令和自动路由。分割与变化按像素统计，掩膜概率阈值为 0.5。"
              "检测按框统计，置信度为 0.3，以 IoU ≥ 0.5 一对一匹配。变化列单位为百分点。"
              "固定子集属于完整验证集，不作为独立测试集。", ""]
    header = ["| 类别 | 指令 | 指标 | 512 | 768 | 变化 |", "|---|---:|---|---:|---:|---:|"]
    for split, (title, n) in SPLITS.items():
        a, b = read(base, split), read(current, split)
        if a["by_source"].keys() != b["by_source"].keys() or a["distinct_prompts"] != b["distinct_prompts"]:
            raise ValueError("Sources or text counts differ")
        result.extend([f"## {title}", "", *header])
        for task in LABELS:
            key = task + "/default"
            result.append(compare(a["metrics"][key], b["metrics"][key], LABELS[task]))
        rates = [sum(m["routed"] for m in x["metrics"].values()) / n for x in (a, b)]
        result.extend(["", f'任务选择准确率从 {rates[0]:.2%} 变为 {rates[1]:.2%}。'
                       f'共 {b["distinct_prompts"]} 种指令文本，路由正确只表示选对了任务。', ""])
        if split == "validation":
            result.extend(["### 完整验证集各来源", "", *header])
            for key in sorted(a["by_source"], key=lambda k: int(k.split("/")[-1])):
                source = int(key.split("/")[-1])
                result.append(compare(a["by_source"][key], b["by_source"][key], SOURCES[source]))
            result.extend(["", "### 检测阈值诊断", "",
                           "| 阈值 | 512 F1 | 768 F1 | 768 精确率 | 768 召回率 | 768 命中 | 768 误报 | 768 漏报 |",
                           "|---|---:|---:|---:|---:|---:|---:|---:|"])
            if a["detector_thresholds"].keys() != b["detector_thresholds"].keys():
                raise ValueError("Different detector threshold sets")
            for t in sorted(b["detector_thresholds"], key=float):
                x, y = (r["detector_thresholds"][t] for r in (a, b))
                result.append(f'| {t} | {score(x):.2%} | {score(y):.2%} | {y["precision_at_50"]:.2%} | '
                              f'{y["recall_at_50"]:.2%} | {y["tp"]} | {y["fp"]} | {y["fn"]} |')
            result.append("")
    result.extend(["完整验证集与子集分别比较，未按新结果调整主阈值。"
                   "输入尺寸、视觉解冻层数、融合模块、同图监督、注意力掩膜和优化步数同时变化，"
                   "结果体现整套配置的差异。详见[实验记录](EXPERIMENTS.md)。", ""])
    return "\n".join(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("runs/full512-v1"))
    p.add_argument("--current", type=Path, default=Path("runs/full768-v1"))
    p.add_argument("--output", type=Path, default=Path("runs/full768-v1/COMPARISON.md"))
    args = p.parse_args()
    args.output.write_text(render(args.base, args.current), encoding="utf8")
