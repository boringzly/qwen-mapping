"""Report matched joint validation, independent specialists and image-to-map pilot separately."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import time
import traceback
import sys

import numpy as np
from scripts import map_joint as study, scale, atlas
from scripts.atlas_report import read_job
from scripts.detail_report import focus_comparison
from scripts.map_data import ROOT, DIGEST, write
from scripts.map_specialist import plan, score_change
from scripts.map_panel import protocol as flux_protocol
from scripts.night import parse, checksum, require
from scripts.night_analysis import load_cases, paired_iou
from scripts.overnight import FOCUS
from scripts.rescue import LIMITS, BASELINE


def state(name):
    p=study.ROOT/(name+".state")
    return p.read_text().strip() if p.is_file() else "queued"


def specialist(task,cache):
    root=ROOT/task
    row=dict(state=state(task))
    if (root/"progress.json").exists():
        row.update(parse(root/"progress.json"))
    if (study.ROOT/f"{task}.validate.done").exists():
        r=parse(root/"metrics.json")
        if (task,r["sha"]) not in cache:
            require(r["plan"]==plan(task) and r["sha"]==checksum(root/"expert.safetensors") and
                    r["n"]==(1000 if task=="land" else 22248),"Invalid specialist")
            cache[task,r["sha"]]=True
        row.update(r["metrics"])
    return row


def comparison(rows,name,reference,cache):
    group=[reference] if name==reference else [reference,name]
    k=tuple((n,rows[n]["sha256"]) for n in group)
    if k in cache:
        return cache[k]
    hist,area,pixels=load_cases(group,folders={n:study.REFS.get(n,study.ROOT)/n for n in group})
    stats=score_change(np.column_stack([hist[:,-1,:],area,pixels]))
    require(abs(rows[name]["cd"]-stats["cd"])<1e-7 and rows[name]["small_miss"]==stats["small_miss"],
            "Invalid change totals")
    if name==reference:
        require(stats["small_miss"]==875 and tuple(stats[n] for n in LIMITS)==BASELINE,"Reference drift")
    else:
        small=(area>0)&(area*100<=pixels)
        hit=hist[:,:,0]
        prev,now=(hit[small,:,]>0).T
        over=hit[small,1]/np.maximum(1,hist[small,1,:].sum(1))
        stats.update(gained=int((~prev&now).sum()),lost=int((prev&~now).sum()),
                     usable=int((~prev&(over>=.1)).sum()),
                     delta=[float(x[1]) for x in paired_iou(hit,hist.sum(2))])
        stats["strict"]=stats["small_miss"]<875 and all(stats[f]<=n for f,n in zip(LIMITS,BASELINE))
    cache[k]=stats
    return stats


def snapshot(cache):
    require(parse(study.ROOT/"ready.json")==study.expected(),"Different transfer queue")
    rows={"tiles":read_job("tiles",cache,study=atlas)}
    for name in study.BASE:
        if (scale.ROOT/f"{name}.legacy.done").exists():
            rows[name]=read_job(name,cache,study=scale)
    rows.update({n:read_job(n,cache,study=study) for n in study.JOBS})
    compact={}
    for n,r in rows.items():
        out=compact[n]={k:r[k] for k in ("step","total","state","sha256","det") if k in r}
        if "satellite" in r:
            classes=r["satellite"]["classes"]
            out["seven"]=[sum(classes[c][k] for c in FOCUS)/7 for k in ("iou","edge")]
            out["ten"]=[r["satellite"][k] for k in ("macro","edge")]
        if "cd" in r:
            out.update(comparison(rows,n,"tiles",cache))
    flux=ROOT/"flux"
    teacher=ROOT/"teacher"
    data=dict(train=DIGEST,lanes=[state(f"lane{i}") for i in range(2)],queue=study.LANES,
              joint=compact,settings=study.JOBS,focus=focus_comparison(rows,cache,study),
              teachers={task:specialist(task,cache) for task in ("land","change")},
              evidence=sum(1 for x in teacher.glob("*.json") if len(x.stem)==64),
              maps=len(list(flux.glob("*.counts.json"))))
    if (teacher/"checked.json").exists():
        t=parse(teacher/"checked.json")
        require(t["plan"]["dataset"]==DIGEST and t["sha"]==checksum(teacher/"index.json"),"SAM drift")
        data["confirmed"]={k:t[k] for k in ("nonempty","accepted","proposed","pixels")}
    for item,n in (("summary",200),("pilot",20)):
        if (flux/f"{item}.json").exists():
            s=parse(flux/f"{item}.json")
            if "protocol" not in cache:
                cache["protocol"]=flux_protocol()
            require(s["protocol"]==cache["protocol"] and s["n"]==n and checksum(flux/"gallery.json")==s["gallery"],
                    "Different generated maps")
            data["flux"]=s
            break
    data["updated"]=datetime.now(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M")
    data["done"]=all(v in ("complete","cutoff") for v in data["lanes"]) and data.get("flux",{}).get("n")==200
    write(ROOT/"progress.json",data)
    print(data["updated"],data["lanes"],data["evidence"],data["maps"],flush=True)
    return data["done"]


if __name__=="__main__":
    cache={}
    if "--watch" in sys.argv:
        deadline=time.monotonic()+75*3600
        while time.monotonic()<deadline:
            try:
                if snapshot(cache):
                    break
            except Exception:
                traceback.print_exc()
            time.sleep(100)
    else:
        snapshot(cache)
