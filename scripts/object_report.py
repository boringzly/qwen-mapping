"""Aggregate comparison of the three checkpoints. No examples or workstation labels."""
import argparse
import json
import time

from scripts.dashboard import DEST, LABELS, collect, progress, render, snapshot
from scripts.native_report import load_cases, paired_iou, table
from scripts.night import atomic, checksum, parse, require
from scripts.object_experiment import (ARMS, DIGEST, INIT, PARENT, PROBES, ROOT, UNITS, VALID,
                                       arguments, check_plan, score_check)

MODELS = ("before", *ARMS)
PROTOCOL = {"new768": "长边 768", "new512": "长边 512", "wording": "长边 768 改写指令"}


def new_results(done, models=MODELS, plans=None):
    population = None
    records = {}
    for name in models:
        folder = PARENT if name == "before" else ROOT/name
        if not (folder/"checked.json").is_file():
            require(not done, "Missing checkpoint")
            continue
        digest = parse(folder/"checked.json")["sha256"]
        if done:
            require(checksum(folder/"final/rs.safetensors") == digest, "Weights changed")
            if name != "before":
                plan = parse(folder.with_suffix(".plan.json"))
                expected = plans(name) if plans else dict(args=arguments(name), init=INIT, train=DIGEST)
                require(plan == expected, "Plan changed")
        records[name] = {}
        for probe in PROBES:
            dest = ROOT/name/probe
            if not (dest/"checked.json").is_file():
                require(not done, "Unverified supplement")
                continue
            report = parse(dest/"result.json")
            require(parse(dest/"checked.json") == dict(manifest=VALID, result=checksum(dest/"result.json")),
                    "Unverified scores")
            current = score_check(report, probe, digest)
            require(population is None or population == current, "Ground truth drift")
            population = current
            metrics, diag = report["metrics"], report["spatial_diagnostics"]
            per_class = {k.split("/new-")[-1]: dict(n=v["n"], positive=v["n"]-v["empty"], routed=v["routed"],
                         score=v["foreground_iou" if k.startswith("segment") else "f1_at_50"],
                         task="分割" if k.startswith("segment") else "检测",
                         fp=v["empty_errors"], empty=v["empty"]) for k, v in report["by_source"].items()}
            small = diag["detect/default"]
            records[name][probe] = dict(classes=per_class, routed=sum(r["routed"] for r in metrics.values()),
                seg=metrics["segment/default"]["foreground_iou"], det=metrics["detect/default"]["f1_at_50"],
                edge=diag["segment/default"]["boundary_f1"], hits=small["small_hit"], small=small["small"],
                det_fp=metrics["detect/default"]["fp"], empty_errors=sum(r["empty_errors"] for r in metrics.values()),
                empty=sum(r["empty"] for r in metrics.values()))
    return records


def update():
    d = snapshot()
    require(d["done"], "Wait for adaptive diagnostics")
    done = (ROOT/"complete").is_file()
    status = {name: progress(ROOT, name, UNITS//4) for name in MODELS}
    if done:
        require(all(s["done"] for s in status.values()), "Study not complete")
        check_plan()
    results = new_results(done)
    for name in ARMS:
        row = collect(name, study=ROOT)
        if done:
            require(all(key in row for key in ("scene", "seg", "small", "cd", "query")), "Retention incomplete")
        d["rows"].append(row)
    d.update(objects=dict(state=status, budget=UNITS//4, probes=results), done=done)
    return d


def change_effects():
    counts, positive, pixels = load_cases(MODELS, folders={"before": PARENT, **{n: ROOT/n for n in ARMS}})
    tp, fp, fn = counts.transpose(2, 0, 1)
    rows = []
    for title, mask in (("全部", pixels > 0), ("≤1%", (positive > 0) & (positive*100 <= pixels)),
                        ("≤0.1%", (positive > 0) & (positive*1000 <= pixels))):
        for i, j in ((0, 1), (0, 2), (1, 2)):
            diff = paired_iou(tp[mask][:, [i, j]], (tp+fp+fn)[mask][:, [i, j]])
            rows.append([MODELS[j]+" − "+MODELS[i], title, int(mask.sum()), *(f"{v[1]:+.3f}" for v in diff)])
    return table(["版本", "范围", "图对数", "差值", "95% 下界", "95% 上界"], rows)


def report(d):
    require(d["done"], "Not final")
    results = d["objects"]["probes"]
    lines = ["# 十类补充样本实测", "三组均使用同一份新增验证清单，每类 100 张，分割 400 张、检测 600 张。"
             "before 为扩充前的 adaptive，fixed 与 mixed 从该权重出发，各训练 3,134 步。"
             "原图分支保持不变。主结果为长边 768，掩膜阈值 0.5，框置信度 0.3，匹配 IoU 至少 0.5。"
             "改写只变更指令。路由错误按空预测处理，同时计入路由错误数。"]
    for probe in PROBES:
        rows, details = [], []
        for n in MODELS:
            r = results[n][probe]
            rows.append([n, r["routed"], r["seg"], r["edge"], r["det"], r["det_fp"],
                         f'{r["hits"]}/{r["small"]}', f'{r["empty_errors"]}/{r["empty"]}'])
        for k, v in results["before"][probe]["classes"].items():
            details.append([k, v["task"], v["positive"], *(results[n][probe]["classes"][k]["score"] for n in MODELS)])
        lines.extend(["## "+PROTOCOL[probe],
                      table(["组别", "路由正确 / 1000", "分割 IoU", "边界 F1", "检测 F1", "误报框", "小框命中", "负图出错"], rows),
                      "逐类分割用 IoU，检测用框 F1。负图出错指有任意预测前景、预测框或路由错误。",
                      table(["类别", "任务", "正图", *MODELS], details)])
    lines.extend(["## 原能力复测",
                  table(["版本", "整景 IoU", "整景边界 F1", "原分割 IoU", "检测 F1", "小框命中 / 914",
                         "变化 IoU", "小变化 IoU", "空标注图预测占比"],
                        [[r["id"], *(r[k] for k in ("scene", "edge", "seg", "det", "hits", "cd", "minor", "falseArea"))]
                         for r in d["rows"] if r["id"] in ("adaptive", *ARMS)]),
                  "原验证清单与阈值不变。小变化为正样本中变化面积不超过 1% 的子集。"
                  "建设用地变化占主要部分，林草耕水变化的标注较少。空标注图的预测需判读后才能认定为误报。"
                  "本次测试区分全局输入缩放和指令措辞，尚不足以验证任意真实分辨率、开放类别或变化方向。",
                  "变化 IoU 的配对差值，单位为百分点。按验证图对重采样 2,000 次，区间不含空间相关性和训练波动。",
                  change_effects(),
                  "## 最终增量 SHA-256",
                  *[f'- {n}  `{parse((PARENT if n == "before" else ROOT/n)/"checked.json")["sha256"]}`'
                    for n in MODELS]])
    return "\n\n".join(lines)+"\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--watch", action="store_true")
    args = cli.parse_args()
    for _ in range(540):
        page = update()
        if page["done"]:
            atomic(ROOT/"RESULTS.md", report(page))
        atomic(DEST/"index.html", render(page))
        print(page["updated"], page["objects"]["state"], flush=True)
        if page["done"] or not args.watch:
            break
        time.sleep(60)
