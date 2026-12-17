"""Report structural controls, explicit synthetic negatives and label-relative change metrics."""
import argparse
import time

from scripts.dashboard import DEST, collect, progress, render
from scripts.mask_stress import ARMS, check
from scripts.native_report import checked, load_cases, paired_iou, table
from scripts.night import atomic, checksum, parse, require
from scripts.object_experiment import ROOT
from scripts.land_experiment import TRIALS, UNITS, plan
from scripts.land_scores import aggregate, land_tables
from scripts.land_audit import summaries, tables
from scripts.object_report import new_results, update as prior


def update():
    d = prior()
    require(d["done"], "Wait for fixed/mixed release")
    done = (ROOT/"masks-complete").is_file()
    progress_rows = {name: progress(ROOT, name, UNITS//4) for name in TRIALS}
    probes = new_results(done, ARMS, plans=plan)
    rows = {r["id"]: r for r in d["rows"]}
    stress, selection, population = {}, None, None
    for name in ARMS:
        folder = ROOT/name
        if name in TRIALS:
            row = collect(name, study=ROOT)
            rows[name] = row
            d["rows"].append(row)
        if done:
            require(all(k in rows[name] for k in ("scene", "cd", "seg", "query", "det")), "Retention incomplete")
        if not (folder/"stress.checked.json").is_file():
            require(not done, "Stress results incomplete")
            continue
        path = folder/"stress.json"
        require(checksum(path) == parse(folder/"stress.checked.json")["sha256"], "Stress data changed")
        test = parse(path)
        config = parse(folder/"checked.json")
        current = check(test, config["sha256"])
        require((population is None or current == population) and
                (selection is None or selection == test["selection"]), "Stress set changed")
        population, selection = current, test["selection"]
        src = test["by_source"]
        def cd(band, field="foreground_iou"):
            return src["change/default/"+band][field]
        m = test["metrics"]["segment/default"]
        stress[name] = dict(small=m["foreground_iou"], samples=m["n"], routed=m["routed"], minor=cd("minor"),
                            moved=cd("minor-shift"), same=cd("identical", "empty_false_pixel_rate"),
                            shifted=cd("identical-shift", "empty_false_pixel_rate"),
                            major=cd("large"), majorMoved=cd("large-shift"), params=config["parameters"])
    if done:
        require(all(x["done"] for x in progress_rows.values()), "Wait for both lanes")
    d.update(done=done, masks=dict(state=progress_rows, stress=stress, probes=probes,
                                   budget=UNITS//4, land=aggregate(ARMS, done), audit=summaries(d["labels"])))
    return d


def report(d):
    require(d["done"], "Wait for completion")
    models = {r["id"]: r for r in d["rows"]}
    probes = d["masks"]["probes"]
    stress = d["masks"]["stress"]
    overall, change, seg, subset, effects = [], [], [], [], []
    counts, positives, pixels = load_cases(ARMS, folders={n: ROOT/n for n in ARMS})
    tp, fp, fn = counts.transpose(2, 0, 1)
    tiny = (positives > 0) & (positives*1000 <= pixels)
    small = (positives > 0) & (positives*100 <= pixels)
    require(tiny.sum() == 803 and small.sum() == 3964, "Area counts changed")
    # Reuse the same checked case-level counts for the HTML, without publishing individual cases.
    detail = {}
    for i, n in enumerate(ARMS):
        r, s, p = models[n], stress[n], probes[n]["new768"]
        overall.append([n, s["params"], r["scene"], r["macro"], r["edge"], r["seg"],
                        r["oldedge"], p["seg"], p["edge"], r["det"]])
        c = checked(ROOT/n, "change")["metrics"]["change/default"]
        t, f, miss = counts[tiny, i].sum(0)
        detail[n] = dict(tiny=float(t/max(1, t+f+miss)), missed=int((tp[tiny, i] == 0).sum()),
                         recall=c["tp"]/(c["tp"]+c["fn"]))
        change.append([n, r["cd"], c["tp"]/(c["tp"]+c["fn"]), r["minor"], t/max(1, t+f+miss),
                       int((tp[tiny, i] == 0).sum()), r["falseArea"], r["oldcd"]])
        subset.append([n, s["samples"], s["routed"], s["small"], s["same"], s["shifted"], s["minor"],
                       s["moved"], s["major"], s["majorMoved"]])
        if n in ("diverse", "contour", "align"):
            base = ARMS.index("repeat" if n == "diverse" else "diverse")
            for title, mask in (("全部", pixels > 0), ("≤1%", small), ("≤0.1%", tiny)):
                ci = paired_iou(tp[mask][:, [base, i]], (tp+fp+fn)[mask][:, [base, i]])
                effects.append([n+" − "+ARMS[base], title, *(f"{v[1]:+.3f}" for v in ci)])
    for k, val in probes["fixed"]["new768"]["classes"].items():
        if val["task"] == "分割":
            seg.append([k, val["positive"], *(probes[n]["new768"]["classes"][k]["score"] for n in ARMS)])
    lines = ["# 4B 大类分割和变化检测对照",
             "fixed 是本轮训练前的起点。其余四组均从 fixed 续训，使用 14,600 条请求、固定长边 768 和 2,767 步。"
             "repeat 用 1,400 张新图各两次，diverse 用 2,800 张新图各一次。contour 和 align 与 diverse 同清单，分别增加分割边界修正和双向局部匹配。"
             "每组独立训练一次，共用原验证清单。自动路由，掩膜阈值 0.5，框置信度 0.3，框匹配 IoU 至少 0.5。",
             *land_tables(d["masks"]["land"], ARMS), "## 分割与检测保留情况",
             table(["版本", "可训练参数", "整景 IoU", "26 类均值", "整景边界 F1", "原分割 IoU", "原边界 F1",
                    "新增分割 IoU", "新增边界 F1", "原检测 F1"], overall),
             table(["新增分割类别", "正图 / 100", *ARMS], seg),
             "## 变化检测",
             "这批标注以建设用地变化为主。非建设类标注较少。空标注图上的预测不一定全是实际误报。"
             "小变化与极小变化分别按整对影像的标注面积不超过 1% 和 0.1% 统计。",
             table(["版本", "22,248 对 IoU", "像素召回", "小变化 IoU", "极小变化 IoU", "极小变化零命中 / 803",
                    "空标注图预测面积占比", "原变化 IoU"], change),
             "配对重采样差值，单位为百分点。区间反映验证图对的抽样波动，未覆盖重复训练与空间相关性。",
             table(["版本", "范围", "差值", "95% 下界", "95% 上界"], effects),
             "## 小区域与配准压力测试",
             "小前景分割取 800 条整景、400 条新增分割和 1,000 条大类分割中前景占有效像素不超过 1% 的非空请求。"
             "分割路由错误仍保留在样本中，按空掩膜计分。"
             "对同一张 A 图复制两次，第二张分别保持不动或向四个方向之一平移 4 个原图像素。这里没有真实地物变化。"
             "另外从真实小变化选 128 对、较大变化选 64 对，单独对第二期施加相同扰动。"
             "全部变化压力测试去掉边缘 8 像素，真实变化标签固定在第一期坐标。这里的子集与主评测不能合并。",
             table(["版本", "小前景数", "分割路由正确", "小前景 IoU", "复制图误报面积", "复制图平移误报面积", "小变化 IoU",
                    "小变化平移 IoU", "大变化 IoU", "大变化平移 IoU"], subset),
             *(tables(d["masks"]["audit"]) if d["masks"].get("audit") else []),
             "## 增量 SHA-256",
             *[f'- {n}  `{parse(ROOT/n/"checked.json")["sha256"]}`' for n in ARMS]]
    d["masks"]["changeDetail"] = detail
    return "\n\n".join(lines)+"\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--watch", action="store_true")
    args = cli.parse_args()
    for _ in range(480):
        page = update()
        if page["done"]:
            atomic(ROOT/"MASKS.md", report(page))
        atomic(DEST/"index.html", render(page))
        print(page["updated"], page["masks"]["state"], flush=True)
        if page["done"] or not args.watch:
            break
        time.sleep(60)
