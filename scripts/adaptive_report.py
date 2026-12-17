"""Recheck all release data and export aggregate Markdown and the offline comparison."""
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.adaptive_experiment import ARMS, PARENT_HASH, ROOT, checks
from scripts.dashboard import DEST, render, snapshot
from scripts.native_report import checked, check_spatial, load_cases, paired_iou, table
from scripts.night import atomic, checksum, parse, require
from scripts.scene_experiment import FOLDERS as OLD, ROOT as SCENE_ROOT

NAMES = ("native", "half", "fresh", *ARMS)
FOLDERS = {k: (ROOT/k if k in ARMS else OLD[k]) for k in NAMES}


def report():
    checks()
    page = snapshot()
    require(page["done"] and "diagnostic" in page, "Wait for complete evaluation and inference interventions")
    data = {r["id"]: r for r in page["rows"]}
    edges, populations = set(), []
    sources, queries, pilot, threshold, boxes = [], [], [], [], []
    for name, folder in FOLDERS.items():
        require(checksum(folder/"final/rs.safetensors") == parse(folder/"checked.json")["sha256"], "Weight drift")
        if name in ARMS:
            plan = parse(folder.with_suffix(".plan.json"))
            require(plan["init"] == PARENT_HASH, "Changed initialization")
        scenes = parse((ROOT if name in ARMS else SCENE_ROOT)/name/"scenes/result.json")
        populations.append({k: (v["n"], v["tp"]+v["fn"]) for k, v in scenes["by_source"].items()})
        old = checked(folder, "legacy")
        edges.add(check_spatial(old))
        sources.append([name, *(old["by_source"][f"segment/default/{k}"]["foreground_iou"]
                                for k in (3, 16, 30, 32, 35))])
        q = parse(folder/"query-check.json")["sources"]
        a, b = q["segment/3"], q["detect/22"]
        queries.append([name, a["matched"], a["swapped"], a["wins"], b["matched"], b["swapped"], b["wins"]])
        p = checked(folder, "pilot")
        pilot.append([name, p["metrics"]["segment/default"]["foreground_iou"],
                      p["metrics"]["detect/default"]["f1_at_50"], p["by_source"]["change/default/cd"]["foreground_iou"]])
        threshold.append([name, *(old["detector_thresholds"][str(v)]["f1_at_50"] for v in (.15, .2, .25, .3, .4))])
        boxes.append([name, *(old["spatial_diagnostics"][f"detect/default/{k}"]["small_hit"]
                              for k in (22, 13, 12, 17, 11))])
    require(len(edges) == 1 and all(p == populations[0] for p in populations), "Changed validation targets")
    rows = [data[k] for k in NAMES]

    def values(*keys):
        return [[r["id"], *(r[k] for k in keys)] for r in rows]

    counts, positive, pixels = load_cases(NAMES, folders=FOLDERS)
    tp, fp, fn = counts.transpose(2, 0, 1)
    tiny = (positive > 0) & (1000*positive <= pixels)
    small = (positive > 0) & (100*positive <= pixels)
    require(tiny.sum() == 803 and small.sum() == 3964, "Changed area splits")
    micro = []
    for i, name in enumerate(NAMES):
        t, f, n = counts[tiny, i].sum(0)
        micro.append([name, t/(t+f+n), t/(t+n), (tp[tiny, i] == 0).sum()])
    intervals = []
    for title, mask in (("全量", pixels > 0), ("≤1%", small), ("≤0.1%", tiny)):
        for control in ("half", "replay"):
            cols = [NAMES.index(control), NAMES.index("adaptive")]
            result = paired_iou(tp[mask][:, cols], (tp+fp+fn)[mask][:, cols])
            intervals.append([title+" · 相对 "+control, *(f"{v[1]:+.3f}" for v in result)])
    new = Counter(parse(Path("/data/adaptive-v1/audit.json"))["classes"])
    classes = []
    for k in range(1, 31):
        key = str(k)
        n = rows[0]["classes"].get(key, [0])[0]
        classes.append([page["labels"][key], new[key], n, *(r["classes"].get(key, [0, "—"])[1] for r in rows)])
    diag = page["diagnostic"]
    require(diag["bothHits"] == data["adaptive"]["hits"] and diag["bothFP"] == data["adaptive"]["fp"]
            and diag["gated"] == data["adaptive"]["scene"], "Diagnostic reference mismatch")
    summary = table(["版本", "新场景 IoU", "新边界 F1", "原分割 IoU", "检测 F1", "小框命中 / 914",
                     "新变化 IoU", "小变化 IoU"], values("scene", "edge", "seg", "det", "hits", "cd", "minor"))
    content = [
        "# 4B 指令自适应融合与小框检测结果",
        "[返回实验看板](RESULTS.md) · [训练与复现配置](ADAPTIVE.md)",
        "两组均从 half 续训，使用同一清单和超参数。replay 为原结构，adaptive 同时增加指令门控与小目标头。"
        "原始验证集和固定阈值不变。各项均为完整自动路由结果，子集单列。",
        "## 联合表现", summary,
        "## 分割与边界",
        "新场景 800 条。26 类平均按类等权，其他 IoU 按前景像素汇总。边界 F1 采用原图两像素容差。",
        table(["版本", "新场景 IoU", "新边界 F1", "26 类平均", "原分割 IoU", "原边界 F1", "树冠边界 F1"],
              values("scene", "edge", "macro", "seg", "oldedge", "crown")),
        table(["原分割来源", "全分类", "光伏", "大棚", "树冠", "水体"], sources),
        "## 目标检测与小框",
        "检测阈值固定 0.3，框匹配 IoU 至少 0.5。小目标按原图面积不大于 1,024 平方像素定义。误报数为全部尺寸合计。",
        table(["版本", "检测 F1", "精确率", "召回率", "误报框", "小框命中 / 914", "小框召回"],
              values("det", "precision", "recall", "fp", "hits", "small")),
        table(["小框命中数", "车辆", "桥梁", "风机", "尾矿库", "工厂"], boxes),
        "其他阈值仅用于诊断，各列均为检测 F1。",
        table(["版本", "0.15", "0.20", "0.25", "0.30", "0.40"], threshold),
        "## 同一份 adaptive 权重关闭单项",
        "分割固定最终局部系数为 1，检测只保留主头。两项各自独立操作。训练阶段仍共同优化，无法由此推断单独训练的效果。",
        table(["推理方式", "新场景 IoU", "新边界 F1", "树冠边界 F1"],
              [["固定为 1", diag["fixed"], diag["fixedEdge"], diag["fixedCrown"]],
               ["指令门控", diag["gated"], diag["gatedEdge"], diag["gatedCrown"]]]),
        f'新场景平均门控系数 {diag["gateScenes"]:.4f}，树冠 {diag["gateCrown"]:.4f}。'
        f'同一张图改问另一类后，局部系数逐位置绝对差均值 {diag["gateDiff"]:.4f}，共 400 对指令。',
        table(["推理方式", "检测 F1", "小框命中 / 914", "误报框"],
              [["仅主头", diag["mainF1"], diag["mainHits"], diag["mainFP"]],
               ["双头", diag["bothF1"], diag["bothHits"], diag["bothFP"]]]),
        "## 变化检测",
        "完整新增变化集 22,248 对，其中 12,603 对为空标注，3,964 对变化面积不超过 1% 的正样本。"
        "已有标注主要覆盖建设用地变化。空标注图中的预测可能包括未标出的林草耕水变化。原变化单列。",
        table(["版本", "新变化 IoU", "≤1% IoU", "空标注预测面积占比", "原变化 IoU"],
              values("cd", "minor", "falseArea", "oldcd")),
        table(["≤0.1% 微小变化", "IoU", "召回率", "整图无命中 / 803"], micro),
        "按影像对配对重采样 2,000 次，种子 42。以下为 adaptive 的变化 IoU 差值，单位为百分点。"
        "区间只反映影像对抽样波动，未计入地区相关性、训练种子和多重比较。",
        table(["对照", "差值", "95% 下界", "95% 上界"], intervals),
        "## 同图指令",
        "原全分类 400 对看 IoU，车辆 176 对看 F1。比较各自预测与对应真值和交换真值的得分。",
        table(["版本", "分割对应", "分割互换", "胜出对数", "车辆对应", "车辆互换", "胜出对数"], queries),
        "## 688 条诊断子集", table(["版本", "分割 IoU", "检测 F1", "新增变化 IoU"], pilot),
        "## 新场景逐类 IoU",
        "新增指令只统计本轮新增 3,000 个窗口的 6,000 条指令。验证未覆盖的类别留空，低频类别不宜据此排名。",
        table(["类别", "新增指令", "验证指令", *NAMES], classes)]
    atomic(ROOT/"RESULTS.md", "\n\n".join(content)+"\n")
    DEST.mkdir(exist_ok=True, parents=True)
    atomic(DEST/"index.html", render(page))
    print(summary, flush=True)


if __name__ == "__main__":
    report()
