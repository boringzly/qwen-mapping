"""Recompute the scene substitution comparisons from verified aggregates only."""
from collections import Counter

from scripts.native_report import checked, check_spatial, html, load_cases, paired_iou, table
from scripts.night import atomic, checksum, parse, require
from scripts.scene_experiment import ARMS, BASELINES, DATA, FOLDERS, HASHES, ROOT


def scene_scores(name):
    path = ROOT/name/"scenes"
    report = parse(path/"result.json")
    require(parse(path/"checked.json")["sha256"] == checksum(path/"result.json"), "Changed scene result")
    require(report["manifest"] == HASHES["val"] and report["sha256"] == checksum(FOLDERS[name]/"final/rs.safetensors"),
            "Model or data changed")
    masks = report["metrics"]["segment/default"]
    require(masks["routed"] == masks["n"] == 800 and report["threshold"] == .3, "Check task selection")
    classes = {int(k.split("/")[-1]): v for k, v in report["by_source"].items()}
    require(len(classes) == 26, "Unexpected class count")
    def group(ids):
        totals = Counter()
        for k in ids:
            totals.update({f: classes[k][f] for f in ("tp", "fp", "fn")})
        return totals["tp"]/max(sum(totals.values()), 1)
    metrics = [name, masks["foreground_iou"], report["spatial_diagnostics"]["segment/default"]["boundary_f1"],
               group({15, 16, 30}), group(set(classes)-{15, 16, 30}),
               sum(v["foreground_iou"] for v in classes.values())/len(classes)]
    return metrics, classes


def report():
    scenes, source, old, transfers, queries, pilots = [], {}, [], [], [], []
    residual, sources = [], []
    reference = None
    for name in (*BASELINES, *ARMS):
        metrics, classes = scene_scores(name)
        truth = {k: (v["n"], v["tp"]+v["fn"]) for k, v in classes.items()}
        if reference is None:
            reference = truth
        require(reference == truth, "Changed scene targets")
        scenes.append(metrics)
        source[name] = classes
    names = ("native", *ARMS)
    for name in names:
        folder = FOLDERS[name]
        legacy, change, pilot = [checked(folder, k) for k in ("legacy", "change", "pilot")]
        check_spatial(legacy)
        task, diag = legacy["metrics"], legacy["spatial_diagnostics"]
        old.append([name, task["segment/default"]["foreground_iou"], diag["segment/default"]["boundary_f1"],
                    legacy["by_source"]["segment/default/3"]["foreground_iou"],
                    diag["segment/default/3"]["boundary_f1"], task["change/default"]["foreground_iou"],
                    task["detect/default"]["f1_at_50"], diag["detect/default"]["small_hit"]])
        sources.append([name, *(legacy["by_source"]["segment/default/"+code]["foreground_iou"]
                                for code in ("3", "16", "30", "32", "35"))])
        diagnostic = ROOT/name/"without-local.json"
        if diagnostic.exists():
            disabled = parse(diagnostic)
            require(disabled["sha256"] == parse(folder/"checked.json")["sha256"], "Diagnostic weight mismatch")
            for label, key, main, original in (
                    ("树冠", "crown", legacy, "segment/default/32"),
                    ("新场景", "scenes", parse(ROOT/name/"scenes/result.json"), "segment/default")):
                group = "segment/default/"+key
                d = disabled["by_source"][group]
                v = main["by_source" if key == "crown" else "metrics"][original]
                require(d["routed"] == d["n"] == v["n"] and d["tp"]+d["fn"] == v["tp"]+v["fn"],
                        "Diagnostic labels differ")
                residual.append([name+" · "+label, d["foreground_iou"], v["foreground_iou"],
                                 disabled["spatial_diagnostics"][group]["boundary_f1"],
                                 main["spatial_diagnostics"][original]["boundary_f1"]])
        c, area = change["metrics"]["change/default"], change["change_by_area"]
        transfers.append([name, c["foreground_iou"], c["tp"]/(c["tp"]+c["fp"]), c["tp"]/(c["tp"]+c["fn"]),
                          area["cd/le_1pct"]["foreground_iou"], c["empty_false_pixel_rate"]])
        q = parse(folder/"query-check.json")
        require((q["size"], q["seed"], q["threshold"]) == (768, 42, .3), "Query experiment changed")
        a, b = q["sources"]["segment/3"], q["sources"]["detect/22"]
        require(a["pairs"] == 400 and b["pairs"] == 176, "Query mix changed")
        queries.append([name, a["matched"], a["swapped"], a["wins"], b["matched"], b["swapped"], b["wins"]])
        pilots.append([name, pilot["by_source"]["change/default/cd"]["foreground_iou"],
                       pilot["metrics"]["segment/default"]["foreground_iou"], pilot["metrics"]["detect/default"]["f1_at_50"]])
    counts, positives, pixels = load_cases(names, folders=FOLDERS)
    tp, fp, fn = counts.transpose(2, 0, 1)
    tiny = (positives > 0) & (positives*1000 <= pixels)
    require(tiny.sum() == 803, "Changed tiny sample")
    micro = []
    for i, name in enumerate(names):
        correct, extra, missed = counts[tiny, i].sum(0)
        micro.append([name, correct/(correct+extra+missed), correct/(correct+missed), (tp[tiny, i] == 0).sum()])
    intervals = []
    for title, filt in (("全部", pixels > 0), ("≤1%", (positives > 0) & (100*positives <= pixels)), ("≤0.1%", tiny)):
        delta, lo, hi = paired_iou(tp[filt], (tp+fp+fn)[filt])
        for i, n in enumerate(names[1:], 1):
            intervals.append([title+" · "+n, *(f"{v:+.3f}" for v in (delta[i], lo[i], hi[i]))])
    labels = parse(DATA.parent/"blue17/classes03.json")
    class_rows = [[labels[str(k)], reference[k][0], *(source[n][k]["foreground_iou"] for n in names)]
                  for k in sorted(reference)]
    return "\n\n".join([
        "# 30 类分割数据对联合解译的影响",
        "native、half 和 fresh 使用同一 4B 原图融合结构、初始化和训练预算。只替换 1,200 条全分类分割指令中的 0、600 和 1,200 条。"
        "其余 4,800 条指令及顺序不变。其他对照仅列出其在新地区的迁移表现。",
        "## 新场景验证",
        "32 景共 400 张切片，每张图两条指令。新三类是中覆盖度草地、低覆盖度草地、冰川或永久积雪，共 70 条指令。"
        "总体与分组均按像素汇总，末列为实际覆盖的 26 类各自前景 IoU 的算术平均。",
        table(["模型", "总体 IoU", "边界 F1", "新三类 IoU", "其余类别 IoU", "类别平均 IoU"], scenes),
        "## 原三任务验证",
        "原 9,412 条指令。分割含多个来源，全分类列只看原 2 米数据。检测 F1 的框匹配要求 IoU ≥ 0.5。",
        table(["模型", "分割 IoU", "边界 F1", "全分类 IoU", "全分类边界 F1", "原变化 IoU", "检测 F1", "小框命中 / 914"], old),
        "各分割来源的前景 IoU 单独汇总。",
        table(["模型", "全分类", "光伏", "温室大棚", "树冠", "水体"], sources),
        *(["## 局部修正复查",
           "在每份权重上，将原图支路输出临时置零再评测。两次使用相同的 200 条树冠和 800 条新场景指令。"
           "这衡量推理时局部修正的作用，训练期间全局特征已经参与联合优化。",
           table(["模型和验证来源", "关闭 IoU", "开启 IoU", "关闭边界 F1", "开启边界 F1"], residual)]
          if len(residual) == 6 else []),
        "## 完整变化验证",
        "沿用新增 22,248 对影像，误报面积按无变化图幅的有效像素汇总。",
        table(["模型", "变化 IoU", "精确率", "召回率", "≤1% IoU", "负图误报面积"], transfers),
        "以下只统计变化面积不超过图幅 0.1% 的正样本，漏检表示没有任何像素命中标注。",
        table(["模型", "微小变化 IoU", "像素召回率", "整图漏检 / 803"], micro),
        "## 相对 native 的变化 IoU 差值",
        "单位为百分点，同一影像对索引重复抽样 2,000 次，种子 42。区间不含跨区域、训练种子和多重比较不确定性。",
        table(["影像范围与模型", "差值", "2.5% 分位", "97.5% 分位"], intervals),
        "## 同图换类别",
        "按图平均，分割为 IoU，检测为 F1。胜出表示使用对应真值优于交换两类真值。使用原验证影像。",
        table(["模型", "分割对应", "分割交换", "胜出 / 400", "检测对应", "检测交换", "胜出 / 176"], queries),
        "## 旧固定子集",
        table(["模型", "新变化 512 对 IoU", "分割 64 条 IoU", "检测 64 条 F1"], pilots),
        "## 新验证逐类结果",
        "新验证未抽到铁路、露天体育场、停机坪与跑道、工业设施这四类请求。样本很少的类别不宜据此排名。",
        table(["类别", "指令数", "native IoU", "half IoU", "fresh IoU"], class_rows),
    ])+"\n"


if __name__ == "__main__":
    require(all((ROOT/(name+".complete")).exists() for name in ("train", "controls")), "Incomplete queue")
    text = report()
    atomic(ROOT/"RESULTS.md", text)
    atomic(ROOT/"4B-scenes.html", html(text))
    print(text)
