"""Publish the detail study on top of the last verified dashboard, without changing older runs."""
from datetime import datetime, timezone, timedelta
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

ROOT = detail.ROOT


def controls(previous, cache):
    rows = {}
    for name, root in detail.REFS.items():
        src = previous["atlas" if root == atlas.ROOT else "zoom"]["rows"][name]
        digest = parse(root/name/"checked.json")["sha256"]
        require(src["state"] == "complete" and digest == src["sha256"], "Missing reference")
        row = dict(state="parent", sha256=digest)
        for phase in zoom.PHASES[1:]:
            scores = get_phase(cache, root, name, phase, digest)
            require(all(src[k] == v for k,v in scores.items()), "Reference score drift")
            row.update(scores)
        rows[name] = row
    return rows


def focus_comparison(rows, cache):
    names = [k for k,r in rows.items() if "satellite" in r]
    pairs = [(a,b) for a,b in detail.PAIRS if a in names and b in names]
    if not pairs:
        return {}
    key = ("focus", tuple((k, rows[k]["sha256"]) for k in names))
    if key not in cache:
        groups, gold = {}, None
        for k in names:
            root = detail.REFS.get(k, ROOT)
            report = parse(root/"scores"/k/"satellite.json")
            main, groups[k], truth = masks(report, LABELS["satellite"])
            if gold is None:
                gold = truth
            require(report["weight"] == rows[k]["sha256"] and main == rows[k]["satellite"]
                    and truth == gold and len(groups[k]) == 79, "Satellite pairing mismatch")
        cache[key] = paired_masks(groups, FOCUS, names=names, contrasts=pairs)
    return cache[key]


def snapshot(previous, cache):
    require(parse(ROOT/"ready.json") == detail.expected(), "Changed plan")
    refs = controls(previous, cache)
    rows = {k:read_job(k,cache,study=detail) for k in detail.JOBS}
    lanes = []
    for i in (0, 1):
        p = ROOT/f"lane{i}.state"
        lanes.append(p.read_text().strip() if p.exists() else "pending")
    done = all((ROOT/f"lane{i}.finished").exists() for i in (0,1)) and all(
        r["state"] == "complete" and all(f in r for f in ("satellite","small","det")) for r in rows.values())
    combined = {**refs, **rows}
    focus = focus_comparison(combined, cache)
    paired = dict(detail={}, delta={}, gallery=None)
    if any("cd" in r for r in rows.values()):
        paired = comparisons(combined, cache, root=ROOT, contrasts=detail.PAIRS,
                             filename="private-detail.json", references=detail.REFS)
    decoder = dict(runs={}, errors=[])
    for name, row in rows.items():
        for phase, field in (("segment","satellite"),("change","cd")):
            if field not in row:
                continue
            key = ("probe", name, phase, row["sha256"])
            try:
                if key not in cache:
                    cache[key] = load(ROOT, name, phase, row)
                decoder["runs"].setdefault(name, {})[phase] = cache[key]
            except Exception:
                traceback.print_exc()
                decoder["errors"].append(name+"/"+phase)
    if done:
        require(paired["gallery"] and len(focus) == len(paired["delta"]) == len(detail.PAIRS),
                "Incomplete comparison")
    data = dict(done=done, rows=rows, lanes=lanes, queue=detail.LANES, switches=detail.JOBS,
                focus=focus, decoder=decoder, **paired)
    if done:
        lines = ["## 重点七类的新卫星配对差值", "",
                 "按 79 个空间组配对抽样 2,000 次。单位为百分点，方括号内为 95% 区间。"]
        table(lines, ["对比","七类 mIoU","七类边界 F1"],
              [(k, interval(v["macro"]), interval(v["edge"])) for k,v in focus.items()])
        result = markdown(dict(data, rows=combined), title="4B 指令边界、多尺度解码和双时相对齐")
        atomic(ROOT/"RESULTS.md", result+"\n"+"\n".join(lines))
    return data


def publish(cache):
    html = (atlas.ROOT/"index.html").read_text(encoding="utf8")
    require("data:image/" not in html and 'id="private-review"' not in html, "Private dashboard")
    base = json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    data = base["detail"] = snapshot(base, cache)
    now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    data["updated"] = base["updated"] = now
    atomic(ROOT/"summary.json", json.dumps(data,ensure_ascii=False,allow_nan=False))
    atomic(ROOT/"index.html", render(base))
    print(now, data["lanes"], [(k,r["state"],r["step"]) for k,r in data["rows"].items()
                               if r["state"] != "queued"], data["decoder"]["errors"], flush=True)
    return data["done"] and not data["decoder"]["errors"]


if __name__ == "__main__":
    cache = {}
    if "--watch" not in sys.argv:
        publish(cache)
    else:
        deadline = time.monotonic() + 72*3600
        while time.monotonic() < deadline:
            try:
                if publish(cache):
                    break
            except Exception:
                traceback.print_exc()
            time.sleep(90)
        else:
            raise SystemExit("Detail report timed out")
