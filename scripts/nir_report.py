"""Paired RGB-only comparisons. Never put example imagery or per-tile records in the public page."""
from datetime import datetime, timedelta, timezone
import json

import numpy as np

from scripts.dashboard import DEST, render
from scripts.land_scores import CATEGORIES, collapse, macro_interval
from scripts.native_report import paired_iou, table
from scripts.night import atomic, checksum, parse, require
from scripts.nir_eval import checked, phases
from scripts.nir_experiment import ROOT, BANDS, MODES, TRAIN_NIR, VAL_NIR, VALID, folder, plan

PAIRS = (("rgb", "distill"), ("rgb77", "distill77"), ("rgb", "fusion"), ("rgb", "dropout"),
         ("rgb", "dual"), ("dual", "distill"), ("fusion", "dropout"))


def fine_scores(r):
    scores = [v["tp"]/max(1, v["tp"]+v["fp"]+v["fn"]) for v in r["by_source"].values()]
    m = r["metrics"]["segment/default"]
    return dict(macro=sum(scores)/len(scores), iou=m["foreground_iou"], routed=m["routed"])


def class_intervals(counts, left, right):
    output = {}
    for label in CATEGORIES:
        order = sorted(counts[left][label])
        values = np.asarray([[counts[n][label][g] for n in (left, right)] for g in order])
        diff = paired_iou(values[:, :, 0], values[:, :, 1])
        output[label] = [float(field[1]) for field in diff]
    return output


def collect():
    require((ROOT/"complete").is_file(), "Wait for both lanes")
    audit = parse(BANDS/"audit.json")
    for split, n, scenes, sha in (("train", 2800, 119, TRAIN_NIR), ("val", 500, 31, VAL_NIR)):
        side = audit[split]
        require(side["n"] == n and side["scenes"] == scenes and side["sha"] == sha and
                side["binary"] == side["copied"] == 0, "Check NIR provenance")
    results, weights, truth, counts, extra, gallery = {}, {}, {}, {}, {}, {}
    for name in MODES:
        require((ROOT/(name+".state")).read_text().strip() == "complete", "Incomplete arm")
        require(parse(folder(name).with_suffix(".plan.json")) == plan(name), "Changed training plan")
        full = parse(folder(name)/"checked.json")
        require(checksum(folder(name)/"final/rs.safetensors") == full["sha256"], "Changed checkpoint")
        results[name] = {}
        for phase in phases(name):
            report, gold = checked(name, phase)
            key = "fine" if phase == "fine" else "broad"
            require(truth.setdefault(key, gold) == gold, "Mismatched validation labels")
            if phase == "fine":
                results[name][phase] = fine_scores(report)
                continue
            score, groups = collapse(report)
            results[name][phase] = score
            if phase == "reword":
                continue
            require(len(set().union(*(c.keys() for c in groups.values()))) == 28, "Spatial coverage changed")
            if phase == "broad":
                weights[name] = dict(full, rgb=report["weight"])
                counts[name] = groups
            else:
                extra[name] = macro_interval({"rgb": counts[name], "fused": groups}, "rgb", "fused")
            path = ROOT/"scores"/name/("private-"+phase+".json")
            require(checksum(path) == report["example_digest"], "Example masks changed")
            sample = parse(path)
            require(sample["weight"] == report["weight"] and sample["variant"] == phase and
                    len(sample["items"]) == len(CATEGORIES)*2, "Mismatched gallery")
            for row in sample["items"]:
                prediction = row.pop("prediction")
                entry = gallery.setdefault(row["name"], dict(base=row, layers={}))
                require(entry["base"] == row, "Unmatched example")
                entry["layers"][name+("_nir" if phase == "fused" else "")] = prediction
    items = [dict(**v["base"], **v["layers"]) for v in gallery.values()]
    require(len(items) == 20 and all(len(v["layers"]) == len(MODES)+len(extra) for v in gallery.values()),
            "Missing gallery layer")
    atomic(ROOT/"private-nir.json", json.dumps(dict(manifest=VALID, models=weights, items=items), ensure_ascii=False))
    effects = {b+" − "+a: macro_interval(counts, a, b) for a, b in PAIRS}
    by_class = {b: class_intervals(counts, a, b) for a, b in PAIRS[:2]}
    return dict(results=results, weights=weights, categories=CATEGORIES, effects=effects, by_class=by_class,
                extra=extra, done=True)


def fmt(values):
    return [f"{v:+.3f}" for v in values]


def markdown(d):
    rows, routed, paired, classes, detail, more, hashes = [], [], [], [], [], [], []
    results = d["results"]
    for n, r in results.items():
        a, b, c = r["broad"], r["reword"], r["fine"]
        rows.append([n, MODES[n][1], a["macro"], a["iou"], a["edge"], a["empty_area"], b["macro"],
                     c["macro"], c["iou"]])
        routed.append([n, a["routed"], b["routed"], c["routed"], r["fused"]["routed"] if "fused" in r else "—"])
        w = d["weights"][n]
        hashes.append([n, w["parameters"], w["sha256"], w["rgb"]])
        if "fused" in r:
            more.append([n, a["macro"], r["fused"]["macro"], *fmt(d["extra"][n])])
    for name, values in d["effects"].items():
        paired.append([name, *fmt(values)])
    for label in CATEGORIES:
        classes.append([label, *(r["broad"]["classes"][label]["iou"] for r in results.values())])
        detail.append([label, *fmt(d["by_class"]["distill"][label]), *fmt(d["by_class"]["distill77"][label])])
    return "\n\n".join([
        "## 纯 RGB 推理",
        "主指标为原指令下十类前景 IoU 的等权均值。每类先在有效像素上汇总交并，再取十类平均。"
        "像素 IoU 先跨类汇总交并。边界 F1 按地类等权。空图列为没有该类标注的图上预测面积占比，越低越好。"
        "改写指令使用同样的图。细类沿用原 30 类验证集，实际覆盖 26 类。",
        table(["方案", "种子", "十类均值", "像素 IoU", "边界 F1", "空图预测占比", "改写十类均值", "细类均值", "细类像素 IoU"], rows),
        "## 十类均值差异",
        "差值和 95% 区间均以百分点计。各组对同一批 28 个空间组配对重采样 2,000 次，每次各类共享抽到的组。"
        "区间反映验证地区的抽样波动，不含重新训练造成的波动。两个种子使用相同的验证地区。",
        table(["纯 RGB 推理对比", "差值", "下界", "上界"], paired),
        "## 各地类的纯 RGB 推理",
        "居民地以房屋建筑近似。每类 80 条有目标、20 条空标注，共 500 张双指令图。",
        table(["地类", *results], classes),
        "蒸馏相对相同种子 RGB 对照的 IoU 差值。每类按包含该指令的空间组配对，未做多重比较校正，供排查使用。",
        table(["地类", "差值 42", "下界", "上界", "差值 77", "下界", "上界"], detail),
        "## 补充诊断 · 推理时也提供近红外",
        "同一实验权重在同图、同指令下增加第 4 波段，差值为四波段减纯 RGB。此表单独统计。",
        table(["方案", "纯 RGB", "RGB 加近红外", "差值", "下界", "上界"], more),
        "## 核验",
        "下表为自动路由正确条数，错路由按空掩膜计。掩膜阈值 0.5，未按模型重新选择阈值。",
        table(["方案", "原指令 / 1000", "改写 / 1000", "细类 / 800", "加近红外 / 1000"], routed),
        "增量权重 SHA-256。纯 RGB 导出保留 52,269,550 个参数，逐张量检查与原权重中的共享部分完全一致。",
        table(["方案", "训练增量参数", "完整权重", "纯 RGB 权重"], hashes)])+"\n"


def dashboard(d):
    path = DEST/"index.html"
    page = path.read_text(encoding="utf8")
    require(not any(k in page for k in ("data:image/", 'id="private-review"', 'id="gaData"')), "Private page")
    data = json.loads(page.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    require(data["done"] and data["masks"]["changeDetail"] and data["masks"]["audit"], "Run mask_report first")
    require(abs(data["masks"]["land"]["results"]["diverse"]["broad"]["macro"] -
                d["results"]["rgb"]["broad"]["macro"]) < 1e-10, "Dashboard control changed")
    data["nir"] = d
    data["updated"] = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    return render(data)


if __name__ == "__main__":
    summary = collect()
    atomic(ROOT/"RESULTS.md", markdown(summary))
    atomic(ROOT/"summary.json", json.dumps(summary, ensure_ascii=False, allow_nan=False))
    atomic(DEST/"index.html", dashboard(summary))
    print("NIR comparisons verified", summary["effects"], flush=True)
