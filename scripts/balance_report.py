"""Overlay checked overnight coefficients on the live rescue board, without changing it."""
from datetime import datetime, timedelta, timezone
import json
import sys
import time
import traceback

from scripts import atlas, balance, rescue
from scripts.atlas_report import read_job
from scripts.dashboard import render
from scripts.night import atomic, parse, require
from scripts.overnight import FOCUS, table
from scripts.refine_report import comparisons

ROOT = balance.ROOT


def snapshot(cache):
    require(parse(ROOT/"ready.json")==balance.expected(), "Changed follow-up plan")
    rows = {k:read_job(k,cache,study=balance) for k in balance.JOBS}
    lanes = []
    for i in (0,1):
        path=ROOT/f"lane{i}.state"
        lanes.append(path.read_text().strip() if path.exists() else "pending")
    done = all((ROOT/f"lane{i}.finished").exists() for i in (0,1)) and all(
        r["state"]=="deferred" or (r["state"]=="complete" and "det" in r and "small" in r) for r in rows.values())
    data = dict(done=done,rows=rows,queue=balance.LANES,lanes=lanes,cutoff=balance.CUTOFF,
                scales={k:balance.scales(k) for k in rows},detail={},delta={},checks={},gallery=None,parents=[])
    if any("cd" in r for r in rows.values()):
        refs={"tiles":atlas.ROOT}
        controls={"tiles":read_job("tiles",cache,study=atlas)}
        if (rescue.ROOT/"rescue.change.done").exists():
            refs["rescue"]=rescue.ROOT
            controls["rescue"]=read_job("rescue",cache,study=rescue)
        combined={**controls,**rows}
        pairs=[(a,b) for a in refs for b in rows if "cd" in rows[b]]
        result=comparisons(combined,cache,root=ROOT,contrasts=pairs,
                           filename="private-balance.json",references=refs)
        require(result["gallery"] and len(result["delta"])==len(pairs), "Missing pairing or examples")
        data.update(result,parents=list(refs),checks=rescue.checks(combined,result["detail"],jobs=rows))
    if done:
        lines=["# 4B 小变化监督权重对照","",
               "A 批固定 0.5 掩膜阈值。相对 tiles 判定全漏低于 875 对及六项误报约束。未启动组无成绩。"]
        scores=[]
        for k,r in rows.items():
            if r["state"]=="deferred":
                lines.append(f"- {k} 已过启动时间，未运行。")
                continue
            v=data["detail"][k]
            c=data["checks"][k]
            def mean(field):
                total=sum(r["satellite"]["classes"][n][field] for n in FOCUS)
                return f"{100*total/len(FOCUS):.3f}%"
            scores.append([k,mean("iou"),mean("edge"),f"{100*r['small']:.3f}%",r["small_miss"],
                           v["overlap"][1],*[v[f] for f in rescue.LIMITS],c["label"]])
        table(lines,["组","七类 mIoU","边界 F1","小变化 IoU","全漏","IoU ≥10%","空图响应","空图 ≥0.1%",
                     "空图 ≥1%","空图 FP","小变化 FP","全库 FP","判定"],scores)
        atomic(ROOT/"RESULTS.md","\n".join(lines))
    return data


def publish(cache):
    html=(rescue.ROOT/"index.html").read_text(encoding="utf8")
    require("data:image/" not in html and 'id="private-review"' not in html, "Unexpected private dashboard")
    base=json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    data=base["balance"]=snapshot(cache)
    now=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    data["updated"]=base["updated"]=now
    atomic(ROOT/"summary.json",json.dumps(data,ensure_ascii=False,allow_nan=False))
    atomic(ROOT/"index.html",render(base))
    print(now,data["lanes"],[(k,r["state"],r["step"]) for k,r in data["rows"].items()],flush=True)
    return data["done"] and base["rescue"]["done"] and base["detail"]["done"]


if __name__=="__main__":
    cache={}
    if "--watch" not in sys.argv:
        publish(cache)
    else:
        deadline=time.monotonic()+36*3600
        while time.monotonic()<deadline:
            try:
                if publish(cache):
                    break
            except Exception:
                traceback.print_exc()
            time.sleep(90)
        else:
            raise SystemExit("Overnight monitor timed out")
