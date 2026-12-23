"""Publish verified aggregate scores for the paired zoom experiments."""
from datetime import datetime, timedelta, timezone
import json
import sys
import time
import traceback

from scripts.coverage_report import diagnose
from scripts.dashboard import DEST, render
from scripts.decoder_report import collect
from scripts.night import atomic, parse, require
from scripts.refine_report import comparisons, get_phase, markdown, progress
from scripts.zoom import JOBS, PAIRS, PHASES, ROOT, SHA, STEPS, verified
from scripts.zoom_data import DIGESTS


def read_job(cache, name):
    row = progress(name,STEPS,root=ROOT)
    if not (ROOT/f"{name}.train.done").exists():
        return row
    record = parse(ROOT/name/"checked.json")
    key = ("checkpoint", name, record["sha256"])
    if key not in cache:
        cache[key] = verified(name)
    require(cache[key]==record,"Checkpoint mismatch")
    row.update(record)
    for phase in PHASES[1:]:
        if not (ROOT/f"{name}.{phase}.done").exists():
            break
        row.update(get_phase(cache,ROOT,name,phase,row["sha256"]))
    return row


def snapshot(cache, previous):
    ready = (ROOT/"data.ready").is_file()
    if ready:
        require(parse(ROOT/"data.ready")==DIGESTS,"Unverified data")
    rows = {name:read_job(cache,name) for name in JOBS}
    done = ready and all((ROOT/f"lane{g}.finished").exists() for g in (0,1)) and all(
        r["state"]=="complete" and all(k in r for k in ("satellite","cd","det")) for r in rows.values())
    paired = dict(detail={}, delta={}, gallery=None)
    if any("cd" in r for r in rows.values()):
        paired = comparisons(rows,cache,root=ROOT,contrasts=PAIRS,filename="private-zoom.json")
    hard = diagnose(rows,previous,cache,root=ROOT,arms=JOBS)
    require([hard[k]["n"] for k in ("silent","outside","mixed","tiny","empty")]==[268,243,173,312,575],
            "Historical strata drift")
    if done:
        require(paired["gallery"] and len(paired["delta"])==len(PAIRS),"Incomplete contrasts")
    return dict(done=done,ready=ready,rows=rows,hard=hard,decoder=collect(ROOT,rows,cache),**paired)


def publish(cache):
    path = DEST/"index.html"
    html = path.read_text(encoding="utf8")
    require("data:image/" not in html and 'id="private-review"' not in html,"Private dashboard")
    d = json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    require(d["coverage"]["done"] and d["coverage"]["rows"]["local"]["sha256"]==SHA,
            "Previous study missing or different")
    info = d["zoom"] = snapshot(cache,d["refine"])
    d["updated"] = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    if info["done"]:
        atomic(ROOT/"RESULTS.md",markdown(info,title="4B 分割边界、局部放大与空标注响应"))
    atomic(ROOT/"summary.json",json.dumps(info,ensure_ascii=False,allow_nan=False))
    atomic(path,render(d))
    print(d["updated"],"data",info["ready"],"finished",sum(r["state"]=="complete" for r in info["rows"].values()),
          [(k,r["state"],r["step"]) for k,r in info["rows"].items() if r["state"] not in ("queued","complete")],
          flush=True)
    return info["done"]


if __name__=="__main__":
    cache = {}
    if "--watch" not in sys.argv:
        publish(cache)
    else:
        deadline = time.monotonic()+24*3600
        while time.monotonic()<deadline:
            try:
                if publish(cache):
                    break
            except Exception:
                traceback.print_exc()
            time.sleep(90)
        else:
            raise SystemExit("Zoom publication timed out")
