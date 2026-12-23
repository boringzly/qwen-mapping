"""Verified aggregate publication for the filtered continuation study."""
from datetime import datetime, timedelta, timezone
import json
import sys
import time
import traceback

from scripts.coverage import DIGEST, ROOT, STEPS, PILOT, WEIGHTS, SHA, verify
from scripts.dashboard import DEST, render
from scripts.night import atomic, parse, require
from scripts.night_analysis import load_cases
from scripts.refine import ROOT as LAST, PREVIOUS, PARENTS
from scripts.refine_report import (FIELDS, COLUMNS, progress, panel_result, get_phase, comparisons,
                                   markdown)

PHASES = ("segment", "change", "legacy")
HISTORY = ("joint4", "joint4-control", "joint4-refined", "small4", "small4-control", "small4-refined")


def hard_cases(counts, pos, area, models):
    """Freeze cohorts on six older versions only. Never select training cases here."""
    tp, fp, _ = counts.transpose(2,0,1)
    n = len(HISTORY)
    require(tp.shape == (len(pos), n+len(models)), "Inconsistent cohort dimensions")
    small = (pos>0) & (100*pos<=area)
    missed = small & (tp[:,:n]==0).all(1)
    silent = (fp[:,:n]==0).all(1)
    outside = (fp[:,:n]>0).all(1)
    alerts = 100*fp >= area[:,None]
    masks = dict(silent=missed & silent, outside=missed & outside,
                 mixed=missed & ~silent & ~outside, tiny=missed & (1000*pos<=area),
                 empty=(pos==0) & alerts[:,:n].all(1))
    report = {}
    for key, mask in masks.items():
        result = report[key] = dict(n=int(mask.sum()))
        for j, model in enumerate(models, n):
            t = tp[mask,j]
            union = pos[mask]+fp[mask,j]
            if key == "empty":
                result[model] = dict(remaining=int(alerts[mask,j].sum()))
            else:
                result[model] = dict(hit=int((t>0).sum()), quality=int((10*t>=union).sum()))
    return report


def diagnose(rows, previous, cache, *, root=ROOT, arms=WEIGHTS):
    models = tuple(k for k in arms if "cd" in rows[k])
    key = ("cohorts", root, tuple((k,rows[k]["sha256"]) for k in models))
    if key not in cache:
        folders = {}
        for name in HISTORY:
            source = PREVIOUS if name in PARENTS else LAST
            old = previous["rows"][name]
            actual = get_phase(cache, source, name, "change", old["sha256"])
            require(all(old[k] == actual[k] for k in FIELDS), "Historical change scores differ")
            folders[name] = source/name
        folders.update({name:root/name for name in models})
        counts, pos, area = load_cases((*HISTORY, *models), folders=folders)
        cache[key] = hard_cases(counts, pos, area, models)
    return cache[key]


def read_arm(cache, name, pilot):
    row = progress(name, PILOT if pilot else STEPS, root=ROOT)
    if not (ROOT/(name+".train.done")).exists():
        return row
    record = parse(ROOT/name/"checked.json")
    key = ("verified", name, record["sha256"])
    if key not in cache:
        cache[key] = verify(name)
    require(cache[key] == record, "Checkpoint mismatch")
    row.update(record)
    if pilot:
        panel_result(name, row, root=ROOT)
    else:
        for phase in PHASES:
            if not (ROOT/f"{name}.{phase}.done").exists():
                break
            row.update(get_phase(cache, ROOT, name, phase, row["sha256"]))
    return row


def snapshot(cache, previous):
    audit = parse(ROOT/"audit.json")
    require(audit["train"] == DIGEST, "Unexpected instruction set")
    base = dict(sha256=SHA, state="parent", step=0, total=0)
    short, rows = {"joint4":base.copy()}, {"joint4":base.copy()}
    panel_result("joint4", short["joint4"], root=LAST)
    for phase in PHASES:
        rows["joint4"].update(get_phase(cache, PREVIOUS, "joint4", phase, SHA))
    for section, row, fields in (("short", short["joint4"], COLUMNS),
                                 ("rows", rows["joint4"], (*FIELDS,"satellite","det"))):
        ref = previous[section]["joint4"]
        require(ref["sha256"] == SHA and all(row[k] == ref[k] for k in fields), "Parent changed")
    for arm in WEIGHTS:
        short["pilot_"+arm] = read_arm(cache, "pilot_"+arm, True)
        rows[arm] = read_arm(cache, arm, False)
    done = all("small" in r for r in short.values()) and all(
        r["state"] in ("complete","parent") and all(k in r for k in ("satellite","cd","det"))
        for r in rows.values())
    paired = comparisons(rows, cache, root=ROOT, contrasts=(("control","local"),),
                         filename="private-coverage.json")
    if done:
        require(paired["gallery"] and "local − control" in paired["delta"], "Missing paired results")
    return dict(done=done, short=short, rows=rows, audit=audit, hard=diagnose(rows, previous, cache), **paired)


def publish(cache):
    path = DEST/"index.html"
    html = path.read_text(encoding="utf8")
    require("data:image/" not in html and 'id="private-review"' not in html, "Private dashboard")
    d = json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    require(d["refine"]["finished"], "Previous study incomplete")
    data = d["coverage"] = snapshot(cache, d["refine"])
    d["updated"] = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    if all("small" in r for r in data["short"].values()):
        report = markdown(data, title="4B 局部重叠监督对照")
        atomic(ROOT/"RESULTS.md", report)
    atomic(ROOT/"summary.json", json.dumps(data, ensure_ascii=False, allow_nan=False))
    atomic(path, render(d))
    print(d["updated"], [(k,r["state"],r["step"]) for k,r in data["rows"].items()], flush=True)
    return data["done"]


if __name__ == "__main__":
    cache = {}
    if "--watch" not in sys.argv:
        publish(cache)
    else:
        deadline = time.monotonic() + 8*3600
        while time.monotonic() < deadline:
            try:
                if publish(cache):
                    break
            except Exception:
                traceback.print_exc()
            time.sleep(60)
        else:
            raise SystemExit("Coverage publication timed out")
