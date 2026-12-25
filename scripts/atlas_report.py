"""Add verified next-round results to a separate copy of the original live board."""
from datetime import datetime, timezone, timedelta
import json
import sys
import time
import traceback

from scripts import atlas, zoom
from scripts.dashboard import DEST, render
from scripts.decoder_report import load
from scripts.night import atomic, parse, require
from scripts.refine_report import comparisons, get_phase, markdown, progress

ROOT = atlas.ROOT
REFS = {"fresh":zoom.ROOT,"fresh77":zoom.ROOT}


def read_job(name,cache,*,study=atlas):
    root = ROOT if study is atlas else study.ROOT
    row = progress(name,getattr(study,"STEPS",zoom.STEPS),root=root)
    row["added"] = sum(study.PARAMS[k] for k in study.enabled(name))
    if not (root/f"{name}.train.done").exists():
        return row
    record=parse(root/name/"checked.json")
    key=("verified",root,name,record["sha256"])
    if key not in cache:
        cache[key]=study.verified(name)
    require(cache[key]==record,"Checkpoint drift")
    row.update(record)
    for phase in zoom.PHASES[1:]:
        if not (root/f"{name}.{phase}.done").exists():
            break
        row.update(get_phase(cache,root,name,phase,row["sha256"]))
    return row


def snapshot(cache,previous):
    require(parse(ROOT/"ready.json")==atlas.expected(),"Atlas plan changed")
    rows={k:read_job(k,cache) for k in atlas.JOBS}
    lanes=[]
    for i in (0,1):
        p=ROOT/f"lane{i}.state"
        lanes.append(p.read_text().strip() if p.exists() else "pending")
    done=all((ROOT/f"lane{i}.finished").exists() for i in (0,1)) and all(
        r["state"]=="complete" and all(k in r for k in ("satellite","small","det")) for r in rows.values())
    paired=dict(detail={},delta={},gallery=None)
    if any("cd" in r for r in rows.values()):
        refs={}
        required={atlas.ref(k) for k,r in rows.items() if "cd" in r}
        for k in REFS:
            if k not in required:
                continue
            base=previous["rows"][k]
            require(base["state"]=="complete" and base["sha256"]==parse(zoom.ROOT/k/"checked.json")["sha256"],
                    "Missing comparison run")
            v=dict(state="parent",sha256=base["sha256"])
            for phase in zoom.PHASES[1:]:
                fields=get_phase(cache,zoom.ROOT,k,phase,v["sha256"])
                require(all(base[f]==item for f,item in fields.items()),"Prior result drift")
                v.update(fields)
            refs[k]=v
        paired=comparisons({**refs,**rows},cache,root=ROOT,contrasts=atlas.PAIRS,
                           filename="private-atlas.json",references=REFS)
        # The workstation validates gallery size against two reserved control
        # slots. A null slot carries no metrics, nor does it enter comparisons.
        paired=dict(paired,detail={**dict.fromkeys(REFS),**paired["detail"]})
    if done:
        require(paired["gallery"] and len(paired["delta"])==len(atlas.PAIRS),"Incomplete Atlas comparisons")
    decoder=dict(runs={},errors=[])
    for name,row in rows.items():
        for phase,field in (("segment","satellite"),("change","cd")):
            if field not in row:
                continue
            key=("probe",name,phase,row["sha256"])
            try:
                if key not in cache:
                    cache[key]=load(ROOT,name,phase,row)
                decoder["runs"].setdefault(name,{})[phase]=cache[key]
            except Exception:
                traceback.print_exc()
                decoder["errors"].append(name+"/"+phase)
    result=dict(done=done,lanes=lanes,rows=rows,decoder=decoder,**paired)
    plan=ROOT/"priority.plan"
    if plan.exists():
        require([line.split() for line in plan.read_text().splitlines()]==atlas.priority_plan(),
                "Unexpected priority schedule")
        result["priority"]=atlas.PRIORITY
        for i,sequence in enumerate(atlas.PRIORITY):
            if lanes[i] in ("paused","waiting","pending") and (ROOT/f"handoff{i}.waiting").exists():
                lanes[i]="handoff"
    return result


def publish(cache):
    html=(DEST/"index.html").read_text(encoding="utf8")
    require("data:image/" not in html and 'id="private-review"' not in html,"Private dashboard")
    d=json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    previous=d["zoom"]
    require(previous["ready"] and d["coverage"]["rows"]["local"]["sha256"]==zoom.SHA,"Missing references")
    data=d["atlas"]=snapshot(cache,previous)
    now=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    data["updated"]=now
    if previous["done"] or "priority" in data:
        d["updated"]=now
    if data["done"]:
        refs={k:dict(previous["rows"][k],state="parent") for k in REFS}
        report=dict(data,rows={**refs,**data["rows"]})
        atomic(ROOT/"RESULTS.md",markdown(report,title="4B 多类别辅助、方向边界与小变化解码"))
    atomic(ROOT/"summary.json",json.dumps(data,ensure_ascii=False,allow_nan=False))
    atomic(ROOT/"index.html",render(d))
    print(now,"lanes",data["lanes"],"previous",sum(r["state"]=="complete" for r in previous["rows"].values()),
          "verified",sum(r["state"]=="complete" for r in data["rows"].values()),
          "diagnostics",data["decoder"]["errors"],flush=True)
    return data["done"] and previous["done"]


if __name__=="__main__":
    cache={}
    if "--watch" not in sys.argv:
        publish(cache)
    else:
        deadline=time.monotonic()+72*3600
        while time.monotonic()<deadline:
            try:
                if publish(cache):
                    break
            except Exception:
                traceback.print_exc()
            time.sleep(90)
        else:
            raise SystemExit("Atlas publication timed out")
