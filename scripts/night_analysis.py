"""Paired resampling of released validation cases, with no paths or IDs in the report."""
import argparse

import numpy as np

from scripts.night import OUT, FLAGS, atomic, consensus, parse, summary
from scripts.ratio_data import require, read


def paired_iou(tp, union, repeats=2000, seed=42):
    """Paired percentile intervals for differences from column zero in percentage points."""
    if tp.shape != union.shape or tp.ndim != 2 or not tp.shape[0] or repeats < 1:
        raise ValueError("Expected matching nonempty case-by-model arrays and positive repeats")
    rng = np.random.default_rng(seed)
    n, width = tp.shape
    counts = np.concatenate([tp, union], axis=1).astype(np.float64)
    delta = []
    for start in range(0, repeats, 32):
        size = min(32, repeats-start)
        draws = rng.integers(0, n, size=(size, n))
        weights = np.stack([np.bincount(row, minlength=n) for row in draws])
        sums = weights @ counts
        scores = sums[:, :width] / np.maximum(sums[:, width:], 1)
        delta.append((scores-scores[:, :1])*100)
    full = tp.sum(0)/np.maximum(union.sum(0), 1)
    lower, upper = np.percentile(np.concatenate(delta), [2.5, 97.5], axis=0)
    return (full-full[0])*100, lower, upper


def load_cases(names, *, folders=None):
    keys, all_counts = None, []
    for name in names:
        folder = (folders[name] if folders else OUT/name)/"change"
        require((folder/"checked.json").is_file(), f"Incomplete validation for {name}")
        rows = list(read(folder/"review.jsonl"))
        current = [(r["id"], r["positive"], r["pixels"], r["size"]) for r in rows]
        if keys is None:
            keys = current
        require(current == keys and len({r["id"] for r in rows}) == 22248, "Case mismatch")
        counts = np.asarray([[r["tp"], r["fp"], r["fn"]] for r in rows], dtype=np.int64)
        total = parse(folder/"result.json")["metrics"]["change/default"]
        require(counts.sum(0).tolist() == [total[k] for k in ("tp", "fp", "fn")], "Totals changed")
        require(all(r["routed"] and r["tp"]+r["fn"] == r["positive"] for r in rows), "Invalid targets")
        all_counts.append(counts)
    return np.stack(all_counts, axis=1), np.array([k[1] for k in keys]), np.array([k[2] for k in keys])


def render(names, counts, positive, pixels):
    tp, fp, fn = (counts[:, :, i] for i in range(3))
    union = tp+fp+fn
    delta, lower, upper = paired_iou(tp, union)
    empty = positive == 0
    sizes = [pixels == side**2 for side in (512, 1024)]
    require(sum(s.sum() for s in sizes) == len(pixels), "Unexpected validation size")
    lines = ["## 完整变化验证的配对复查", "",
             "以 equal 为对照，对相同的 22,248 对影像进行 2,000 次有放回抽样，种子为 42。"
             "每次在相同索引上按总像素计数重算各模型的前景 IoU，再计算差值。"
             "区间为差值的第 2.5 与 97.5 百分位，单位为百分点。"
             "仅反映当前模型在影像对重采样下的波动，未校正同一区域相关性、随机种子和多组比较。",
             "", "| 实验 | 相对 equal 的 IoU 变化 | 95% 重采样区间 | 512 原图 IoU | 1024 原图 IoU | 负图误报面积 ≥1% |",
             "|---|---:|---:|---:|---:|---:|"]
    for j, name in enumerate(names):
        a, b = [tp[s, j].sum()/max(1, union[s, j].sum()) for s in sizes]
        false = (fp[empty, j]*100 >= pixels[empty]).sum()
        lines.append(f"| {name} | {delta[j]:+.3f} | [{lower[j]:+.3f}, {upper[j]:+.3f}] "
                     f"| {a:.3%} | {b:.3%} | {false:,} / {empty.sum():,} |")
    lines.extend(["", f"512 方图有 {sizes[0].sum():,} 对，1024 方图有 {sizes[1].sum():,} 对。"
                  "分组按原始图幅尺寸，模型统一使用 768 输入，两组地物构成可能不同。"])
    lines.extend(["", "## 按标注面积复核共同漏检", "",
                  "对有变化的影像，若八组模型在该对影像上均未命中任何标注前景像素，计为共同漏检。"
                  "已命中某处但漏掉其他变化的图幅不在此列。", "",
                  "| 前景占原图比例 | 正样本 | 共同漏检 | 占该组比例 |",
                  "|---|---:|---:|---:|"])
    for label, mask in (("≤0.1%", (positive > 0) & (1000*positive <= pixels)),
                        ("大于 0.1% 且不超过 1%", (1000*positive > pixels) & (100*positive <= pixels)),
                        ("大于 1%", 100*positive > pixels)):
        missed = (tp[mask].sum(1) == 0).sum()
        lines.append(f"| {label} | {mask.sum():,} | {missed:,} | {missed/max(1, mask.sum()):.2%} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    names = list(FLAGS)
    require((OUT/"complete").is_file(), "Wait for all checked results")
    results = summary()
    report = (OUT/"REPORT.md").read_text(encoding="utf8")
    require(report.startswith(results), "Main result table changed")
    analysis = render(names, *load_cases(names))
    empty, _ = consensus([read(OUT/name/"change/review.jsonl") for name in names])
    severe = sum(r["min_confident_fraction"] >= .01 for r in empty)
    analysis += (f"\n\n在 {len(empty):,} 对共同高置信误报候选中，{severe:,} 对在每组模型的高置信误报面积"
                 "都至少达到图幅 1%。以上只用于排查，不能据此判定标注错误。")
    output = report+"\n"+analysis+"\n"
    if args.save:
        atomic(OUT/"ANALYSIS.md", output)
    print(output)
