"""Estimate paired A-batch effects and check joint-model replication on batch B."""
import numpy as np

from scripts.night import parse, require
from scripts.overnight import (
    FOCUS, MODULES, ROOTS, checked, contrasts, interval, load_cases, table, transitions,
)


SWITCHES = ("多类辅助", "方向边界", "小变化解码")
NAMES = tuple(MODULES)
REPEATS = 2000
REPLICATION = ("fresh", "joint", "fresh77", "joint77")


def aggregate_draws(values, repeats=REPEATS):
    """First row is the original sum. Every arm receives identical indices."""
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    require(n > 1 and repeats > 0, "Invalid bootstrap dimensions")
    rng = np.random.default_rng(42)
    out = [x.sum(axis=0, keepdims=True)]
    for start in range(0, repeats, 32):
        idx = rng.integers(0, n, size=(min(32, repeats-start), n))
        weights = np.stack([np.bincount(row, minlength=n) for row in idx])
        out.append(weights @ x)
    return np.concatenate(out)


def main_effect(samples, axis):
    """Average four matched differences inside each draw, then take percentiles."""
    require(samples.ndim == 2 and samples.shape[1] == len(NAMES) and len(samples) > 1
            and np.isfinite(samples).all(), "Unmatched A-batch scores")
    pairs = contrasts(MODULES, axis)
    effects = np.mean([samples[:, NAMES.index(b)]-samples[:, NAMES.index(a)]
                       for a,b in pairs], axis=0)
    return [effects[0], *np.percentile(effects[1:], [2.5, 97.5])]


def spatial_draws(groups):
    ids = sorted(groups["fresh"])
    require(len(ids)==79 and all(sorted(groups[k])==ids for k in NAMES), "Mismatched scenes")
    cube = np.array([[[groups[k][g].get(label, [0]*7) for label in FOCUS]
                      for k in NAMES] for g in ids], dtype=np.float64)
    rng = np.random.default_rng(42)
    draws = rng.multinomial(len(ids), [1/len(ids)]*len(ids), size=REPEATS)
    weights = np.vstack((np.ones(len(ids)), draws))
    tp,fp,fn,hp,p,hg,g = np.moveaxis(np.tensordot(weights, cube, axes=1), -1, 0)
    valid = ((tp+fn>0)&(g>0)).all(axis=(1,2))
    require(valid[0] and valid.sum()>REPEATS//2, "Insufficient valid spatial draws")
    precision,recall = hp/np.maximum(1,p), hg/np.maximum(1,g)
    edge = 2*precision*recall/np.maximum(1e-12,precision+recall)
    iou = tp/np.maximum(1,tp+fp+fn)
    return iou[valid]*100, edge[valid]*100


def paired_recoveries(counts, pos, area):
    """Report actual events per contrast. A case may recur across contrasts."""
    for axis, label in enumerate(SWITCHES):
        for a, b in contrasts(MODULES, axis):
            panel = counts[:, [NAMES.index(a), NAMES.index(b)]]
            delta = transitions(panel, pos, area)
            yield (label, f"{a} → {b}", delta["gained"], delta["useful"],
                   delta["lost"], delta["tiny"], delta["empty"], delta["large"])


def change_draws(rows):
    counts,pos,area = load_cases(NAMES, folders={n:ROOTS[n]/n for n in NAMES})
    small = (pos>0)&(pos*100<=area)
    tiny = small & (pos*1000<=area)
    empty = pos==0
    require((len(pos),small.sum(),tiny.sum(),empty.sum())==(22248,3964,803,12603),
            "Unexpected change panel")
    tp,fp,fn = counts[small].transpose(2,0,1)
    union = tp+fp+fn
    t,u,miss,quality = np.split(aggregate_draws(
        np.hstack((tp,union,tp==0,10*tp>=union))), 4, axis=1)
    tiny_miss = aggregate_draws(counts[tiny,:,0]==0)
    predicted = counts[empty,:,1]
    alerts,large = np.split(aggregate_draws(
        np.hstack((predicted>0, 100*predicted>=area[empty,None]))), 2, axis=1)
    require(np.allclose(t[0]/u[0],[rows[n]["small"] for n in NAMES],rtol=0,atol=1e-9)
            and miss[0].tolist()==[rows[n]["small_miss"] for n in NAMES]
            and tiny_miss[0].tolist()==[rows[n]["tiny_miss"] for n in NAMES],
            "Change panel drift")
    return ({"小变化 IoU":100*t/u, "小变化全漏":miss, "极小变化全漏":tiny_miss,
             "小变化单对 IoU 达 10%":quality, "空标注有响应":alerts,
             "空标注预测面积达 1%":large}, list(paired_recoveries(counts,pos,area)))


def boundary_stability(cube):
    """One label. Four arms in REPLICATION order, matched by source group."""
    require(cube.ndim == 3 and cube.shape[1:] == (4, 7)
            and np.all(cube[:, :, 6] == cube[:, :1, 6]), "Unmatched spatial boundaries")

    def deltas(x):
        hp, p, hg, g = x[:, :, 3:].transpose(2, 0, 1)
        precision, recall = hp / np.maximum(1, p), hg / np.maximum(1, g)
        scores = 200 * precision * recall / np.maximum(1e-12, precision + recall)
        return scores[:, 1::2] - scores[:, ::2]

    individual = deltas(cube[cube[:, 0, 6] > 0])
    require(len(individual) >= 2, "Insufficient groups to omit one")
    total = cube.sum(axis=0, keepdims=True)
    full, omissions = deltas(total)[0], deltas(total - cube)
    bounds = [(full[j], omissions[:, j].min(), omissions[:, j].max()) for j in (0, 1)]
    return (len(individual), int((individual > 0).all(axis=1).sum()),
            int((individual < 0).all(axis=1).sum()), *bounds)


def repeated_events(counts, pos, area):
    """Count paired transitions on the same images, not raw differences across batches."""
    require(counts.shape == (len(pos), 4, 3) and pos.shape == area.shape
            and np.all(counts >= 0) and np.all(counts[:, :, 0] + counts[:, :, 2] == pos[:, None]),
            "Unmatched change targets")
    tp, fp, fn = counts.transpose(2, 0, 1)
    hit = tp > 0
    good = 10 * tp >= tp + fp + fn
    small = ((pos > 0) & (pos * 100 <= area))[:, None]
    tiny = small & (pos * 1000 <= area)[:, None]
    gained = small & ~hit[:, ::2] & hit[:, 1::2]
    empty = (pos == 0)[:, None]
    events = {
        "小变化找回": gained,
        "其中 IoU ≥10%": gained & good[:, 1::2],
        "小变化丢失": small & hit[:, ::2] & ~hit[:, 1::2],
        "小变化从不足 10% 升到 ≥10%": small & ~good[:, ::2] & good[:, 1::2],
        "小变化从 ≥10% 降到不足 10%": small & good[:, ::2] & ~good[:, 1::2],
        "对照和联合均全漏": small & ~hit[:, ::2] & ~hit[:, 1::2],
        "其中极小变化": tiny & ~hit[:, ::2] & ~hit[:, 1::2],
        "空标注新增响应": empty & (fp[:, ::2] == 0) & (fp[:, 1::2] > 0),
        "空标注响应消失": empty & (fp[:, ::2] > 0) & (fp[:, 1::2] == 0),
    }
    return {label: (int(v[:, 0].sum()), int(v[:, 1].sum()), int(v.all(axis=1).sum()))
            for label, v in events.items()}


def common_misses(counts, subset):
    """Partition zero-overlap cases by the number of nonempty model predictions."""
    require(counts.shape == (len(subset), 4, 3) and subset.dtype == bool,
            "Expected a mask over the four replication arms")
    missed = subset & (counts[:, :, 0] == 0).all(axis=1)
    responses = (counts[missed, :, 1] > 0).sum(axis=1)
    return (int(subset.sum()), len(responses), int((responses == 0).sum()),
            int((responses == 4).sum()), int(((responses > 0) & (responses < 4)).sum()))


def replication(lines, sources, groups, truth, cache):
    rows = {k: sources[ROOTS[k]]["rows"].get(k, {}) for k in REPLICATION}
    if not all("satellite" in r for r in rows.values()):
        return
    ids = sorted(groups["fresh"])
    for name in REPLICATION[2:]:
        groups[name], gold = checked(name, rows[name], cache)
        require(truth == gold and sorted(groups[name]) == ids, "Replication panel drift")
    lines.extend(["## 联合结构在两批中的复验", "",
                  "A 批比较 joint 与 fresh，B 批比较 joint77 与 fresh77。两批共用同一验证集。"
                  "这里只看整套结构，不能据此确认单独模块的跨批效果。",
                  "各类按有真值边界的空间组统计，持平或两批方向不同的组不计入同升、同降。"
                  "最后两列为整体边界 F1 差值（百分点）和逐一剔除 79 个空间组中任意一组后差值的最小值、最大值。"
                  "该范围用于检查单个空间组的影响。"])
    spatial = []
    for label in FOCUS:
        cube = np.array([[groups[n][g].get(label, [0]*7) for n in REPLICATION] for g in ids])
        size, up, down, a, b = boundary_stability(cube)
        spatial.append((label, size, up, down, interval(a), interval(b)))
    table(lines, ["地类", "有边界组数", "同升", "同降", "A 批及剔除范围", "B 批及剔除范围"], spatial)
    if not all("small" in r for r in rows.values()):
        lines.append("两批变化复验尚未齐全。")
        return
    counts, pos, area = load_cases(REPLICATION, folders={n: ROOTS[n]/n for n in REPLICATION})
    small = (pos > 0) & (100 * pos <= area)
    tiny = small & (1000 * pos <= area)
    require((len(pos), small.sum(), tiny.sum(), (pos == 0).sum()) == (22248, 3964, 803, 12603),
            "Replication panel sizes changed")
    for j, name in enumerate(REPLICATION):
        t, f, m = counts[small, j].sum(axis=0)
        require(abs(t / (t + f + m) - rows[name]["small"]) < 1e-9
                and (counts[small, j, 0] == 0).sum() == rows[name]["small_miss"]
                and (counts[tiny, j, 0] == 0).sum() == rows[name]["tiny_miss"],
                "Replication score drift")
    events = repeated_events(counts, pos, area)
    lines.append("下表以图对为单位。最后一列只计两批在同一对影像上都出现该现象的数量。"
                 "行间存在包含关系，不能相加。空标注中的响应尚待判读。")
    table(lines, ["变化现象", "A 批", "B 批", "两批交集"], [(k, *v) for k, v in events.items()])
    breakdown = [("全部小变化", small), ("其中极小变化", tiny), ("其余小变化", small & ~tiny)]
    require(np.isin(area[small], [512**2, 1024**2]).all(), "Unexpected image area")
    for side in (512, 1024):
        size = area == side**2
        breakdown.extend([(f"{side} 图幅的极小变化", tiny & size),
                          (f"{side} 图幅的其余小变化", small & ~tiny & size)])
    output = [(label, *common_misses(counts, mask)) for label, mask in breakdown]
    require(output[0][2] == events["对照和联合均全漏"][-1]
            and output[1][2] == events["其中极小变化"][-1], "Common miss count drift")
    lines.extend(["### 四组都漏检的小变化", "",
                  "对 fresh、joint、fresh77、joint77 都与标注零重合的图对，按有前景预测的模型数分三种。"
                  "全空时优先查微弱变化，有预测但未重合时优先查位置、配准和漏标。"
                  "图幅按原图边长（像素）区分，组间地物构成可能不同。"])
    table(lines, ["范围", "验证对数", "四组均漏", "全空", "四组都有预测", "部分有预测"], output)
    empty = pos == 0
    fp = counts[empty, :, 1]
    persistent = (fp > 0).all(axis=1).sum()
    large = (100 * fp >= area[empty, None]).all(axis=1).sum()
    lines.append(f"{empty.sum():,} 对空标注中，{persistent:,} 对在四组中均有响应，"
                 f"其中 {large:,} 对在每组的预测面积均达到图幅 1%。尚未核实是否存在未标注变化。")


def report():
    sources = {root:parse(root/"summary.json") for root in set(ROOTS.values())}
    rows = {n:sources[ROOTS[n]]["rows"][n] for n in NAMES}
    groups,truth,cache = {},None,{}
    for n,r in rows.items():
        require("satellite" in r, "Missing verified segmentation for "+n)
        groups[n],gold = checked(n,r,cache)
        if truth is None:
            truth = gold
        require(gold==truth, "Segmentation panel drift")
    iou,edge = spatial_draws(groups)
    metrics = {"七类 mIoU":iou.mean(axis=2), "七类边界 F1":edge.mean(axis=2)}
    ready = all("small" in r for r in rows.values())
    if ready:
        changes, recoveries = change_draws(rows)
        metrics.update(changes)
    lines = ["# 4B 结构模块的平均影响与联合结构复验", "",
             "模块平均影响仅用 A 批、种子 42 的八种组合。固定另外两个开关，比较开启和关闭一个模块的结果，再把四对差值等权平均。",
             "精度变化用百分点，数量变化用图对数。全漏和空标注响应减少时差值为负。空标注响应需人工复核。"]
    if not ready:
        lines.append("变化主库尚未全部验证。本表仅列分割。")

    def section(values):
        table(lines, ["指标", *SWITCHES],
              [(label, *(interval(main_effect(v,i)) for i in range(3))) for label,v in values.items()])

    section(metrics)
    if ready:
        lines.extend(["## 开启各模块后找回了多少小变化", "",
                      "找回指从零重合变为至少重合一个像素。丢失是相反方向。二者均按图对计数。"
                      "最后三列给出净增减。各行共用验证集，不能相加。",
                      "上表的单对 IoU 达 10% 包括原有命中变好或变差的情况，下表单列新找回的质量。"
                      "变化标注以建设用地为主，尚未按变化类型逐对细分。"])
        table(lines, ["模块", "关闭 → 开启", "找回", "其中 IoU ≥10%", "丢失",
                      "极小全漏差", "空图响应差", "空图预测达 1% 差"], recoveries)
    for key,values in (("区域 IoU",iou),("边界 F1",edge)):
        lines.append("## 各类"+key+" 变化")
        section({label:values[:,:,i] for i,label in enumerate(FOCUS)})
    lines.extend(["## 复核方法", "",
                  f"随机种子 42，{REPEATS:,} 次配对自助抽样。分割按 79 个空间组抽样，其中 {len(edge)-1:,} 次所有地类均有真值和边界。"
                  "小变化按 3,964 对、极小变化按 803 对、空标注按 12,603 对分别抽样。"
                  "小变化占图幅不超过 1%，其中极小变化不超过 0.1%。",
                  "每次给八个组合使用同一批抽样索引。先按模型重算指标，再算四对的平均差，最后取 2.5% 和 97.5% 分位数。"
                  "方括号是 95% 配对区间。另见[搭配范围和单组结果](OVERNIGHT.md)。",
                  "区间仅反映验证样本差异，未覆盖训练种子、区域外推及多重比较。B 批仅用于联合结构复验。"])
    lines.append("")
    replication(lines, sources, groups, truth, cache)
    return "\n".join(lines).rstrip()


if __name__ == "__main__":
    print(report())
