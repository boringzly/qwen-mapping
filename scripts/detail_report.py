"""Publish the detail study on top of the last verified dashboard, without changing older runs."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
import sys
import time
import traceback

from scripts import atlas, detail, zoom
from scripts.atlas_report import read_job
from scripts.dashboard import render
from scripts.decoder_report import load
from scripts.night import atomic, parse, require
from scripts.overnight import FOCUS, interval, table
from scripts.refine_report import comparisons, get_phase, markdown, masks, LABELS, paired_masks


def controls(previous, cache, study=detail):
    rows = {}
    for name, root in study.REFS.items():
        src = previous[root.name.split("-")[0]]["rows"][name]
        if root.name in ("cascade-v1","query-v1") and src["state"] != "complete":
            # The new queue waits independently on each GPU. Never compare a partial reference.
            continue
        digest = parse(root/name/"checked.json")["sha256"]
        require(src["state"] == "complete" and digest == src["sha256"], "Missing reference")
        row = dict(state="parent", sha256=digest)
        for phase in zoom.PHASES[1:]:
            scores = get_phase(cache, root, name, phase, digest)
            require(all(src[k] == v for k,v in scores.items()), "Reference score drift")
            row.update(scores)
        rows[name] = row
    return rows


def focus_comparison(rows, cache, study=detail):
    names = [k for k,r in rows.items() if "satellite" in r]
    pairs = [(a,b) for a,b in study.PAIRS if a in names and b in names]
    if not pairs:
        return {}
    key = ("focus", tuple((k, rows[k]["sha256"]) for k in names))
    if key not in cache:
        groups, gold = {}, None
        for k in names:
            root = study.REFS.get(k, study.ROOT)
            report = parse(root/"scores"/k/"satellite.json")
            main, groups[k], truth = masks(report, LABELS["satellite"])
            if gold is None:
                gold = truth
            require(report["weight"] == rows[k]["sha256"] and main == rows[k]["satellite"]
                    and truth == gold and len(groups[k]) == 79, "Satellite pairing mismatch")
        cache[key] = paired_masks(groups, FOCUS, names=names, contrasts=pairs)
    return cache[key]


def snapshot(previous, cache, study=detail):
    root = study.ROOT
    tag = root.name.split("-")[0]
    require(parse(root/"ready.json") == study.expected(), "Changed plan")
    refs = controls(previous, cache, study)
    rows = {k:read_job(k,cache,study=study) for k in study.JOBS}
    lanes = []
    for i in (0, 1):
        p = root/f"lane{i}.state"
        lanes.append(p.read_text().strip() if p.exists() else "pending")
    done = all((root/f"lane{i}.finished").exists() for i in (0,1)) and all(
        r["state"] == "complete" and all(f in r for f in ("satellite","small","det")) for r in rows.values())
    combined = {**refs, **rows}
    focus = focus_comparison(combined, cache, study)
    paired = dict(detail={}, delta={}, gallery=None)
    if tag in ("rescue", "cascade", "query", "scale") or any("cd" in r for r in rows.values()):
        paired = comparisons(combined, cache, root=root, contrasts=study.PAIRS,
                             filename=f"private-{tag}.json", references=study.REFS)
    decoder = dict(runs={}, errors=[])
    for name, row in rows.items():
        for phase, field in (("segment","satellite"),("change","cd")):
            if field not in row:
                continue
            key = ("probe", name, phase, row["sha256"])
            try:
                if key not in cache:
                    cache[key] = load(root, name, phase, row)
                decoder["runs"].setdefault(name, {})[phase] = cache[key]
            except Exception:
                traceback.print_exc()
                decoder["errors"].append(name+"/"+phase)
    if done:
        require(paired["gallery"] and len(focus) == len(paired["delta"]) == len(study.PAIRS),
                "Incomplete comparison")
    data = dict(done=done, rows=rows, lanes=lanes, queue=study.LANES, switches=study.JOBS,
                focus=focus, decoder=decoder, **paired)
    if tag in ("rescue", "cascade", "query", "scale"):
        data["checks"] = study.checks(combined, paired["detail"])
    if tag in ("cascade", "query", "scale"):
        data["parents"] = list(refs)
    if done:
        lines = ["## 重点七类的新卫星配对差值", "",
                 "按 79 个空间组配对抽样 2,000 次。单位为百分点，方括号内为 95% 区间。"]
        table(lines, ["对比","七类 mIoU","七类边界 F1"],
              [(k, interval(v["macro"]), interval(v["edge"])) for k,v in focus.items()])
        title = "4B 指令边界、多尺度解码和双时相对齐"
        if tag in ("rescue", "cascade", "query", "scale"):
            title = {"scale":"4B 扩大训练覆盖、调整权重和学习率",
                     "query":"4B 四层视觉特征、语义交互与掩膜流匹配",
                     "cascade":"4B 变化粗定位、精细分割、背景复核与区域解码",
                     "rescue":"4B 小变化候选、局部监督与困难负样本"}[tag]
            note = ("四组共用扩展训练清单，历史组只作固定验证集参照。" if tag=="scale"
                    else "同批比较。B 批只作复验。")
            lines += ["## 小变化漏检和标注外响应", "", note+"像素数按原图汇总。"]
            table(lines, ["模型","全漏","空图有响应","空图 ≥0.1%","空图 ≥1%","空图误报像素",
                          "小变化误报像素","全部误报像素","判定"],
                  [(k, combined[k]["small_miss"], *[v[f] for f in study.LIMITS],
                    data["checks"][k]["label"] if k in data["checks"] else "参照")
                   for k,v in data["detail"].items()])
        result = markdown(dict(data, rows=combined), title=title)
        atomic(root/"RESULTS.md", result+"\n"+"\n".join(lines))
    return data


def publish(cache, study=detail):
    tag = study.ROOT.name.split("-")[0]
    parent = {"detail":atlas.ROOT, "rescue":detail.ROOT, "cascade":Path("runs/balance-v1"),
              "query":Path("runs/cascade-v1"),"scale":Path("runs/query-v1")}[tag]
    html = (parent/"index.html").read_text(encoding="utf8")
    require("data:image/" not in html and 'id="private-review"' not in html, "Private dashboard")
    base = json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    data = base[tag] = snapshot(base, cache, study)
    if tag == "query":
        # The new A runs are checked only once their whole study is complete.
        # Never use unfinished rows, B replicates or a previous report under a new name.
        from scripts import balance, cascade
        from scripts.shared_errors import report
        cohort = study if data["done"] else (cascade if base["cascade"]["done"] else balance)
        key = ("shared",cohort.ROOT.name)
        if key not in cache:
            try:
                cache[key] = report(cohort)
            except Exception:
                # An archived cohort can be unavailable. Never block live scores
                # or substitute a partial cohort when its checks fail.
                traceback.print_exc()
                cache[key] = None
        data["shared"] = cache[key]
    now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    data["updated"] = base["updated"] = now
    atomic(study.ROOT/"summary.json", json.dumps(data,ensure_ascii=False,allow_nan=False))
    atomic(study.ROOT/"index.html", render(base))
    print(now, data["lanes"], [(k,r["state"],r["step"]) for k,r in data["rows"].items()
                               if r["state"] != "queued"], data["decoder"]["errors"], flush=True)
    return data["done"] and not data["decoder"]["errors"]


if __name__ == "__main__":
    study = detail
    if "--rescue" in sys.argv:
        from scripts import rescue as study
    if "--cascade" in sys.argv:
        from scripts import cascade as study
    if "--query" in sys.argv:
        from scripts import query as study
    if "--scale" in sys.argv:
        from scripts import scale as study
    cache = {}
    if "--watch" not in sys.argv:
        publish(cache, study)
    else:
        deadline = time.monotonic() + 72*3600
        while time.monotonic() < deadline:
            try:
                if publish(cache, study):
                    break
            except Exception:
                traceback.print_exc()
            time.sleep(90)
        else:
            raise SystemExit("Detail report timed out")
