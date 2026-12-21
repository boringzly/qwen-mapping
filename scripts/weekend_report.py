"""Server-side queue visibility. Publish scores only after their checks have passed."""
from datetime import datetime, timedelta, timezone
import argparse
import json
import time
import traceback

from scripts.dashboard import DEST, render
from scripts.extension_eval import verify, protocol, LABELS, PHASES
from scripts.extension_scores import masks
from scripts.night import EVAL, check_result, read, checksum, parse, require, atomic
from scripts.weekend import ALL_JOBS, JOBS, ROOT, PARCEL_VAL, steps, sunday


def read_phase(name,phase,sha,*,root=None):
    root = ROOT if root is None else root
    if phase=="segment":
        dest=root/"scores"/name
        result,truth={},{}
        for variant in PHASES:
            path=dest/(variant+".json")
            require(parse(path.with_suffix(".checked.json"))=={"result":checksum(path)},"Different segmentation output")
            r=parse(path)
            gold=verify(r,protocol(sha,variant))
            key="broad" if variant=="reword" else variant.split("_")[0]
            require(truth.setdefault(key,gold)==gold,"Rewording changed the labels")
            if variant in LABELS:
                main,_,_=masks(r,LABELS[variant])
                result[variant]=main
            elif variant!="fine":
                result[key+"_rewrite"]=masks(r,LABELS[key])[0]["macro"]
        return result
    if phase=="boundary":
        r=parse(root/name/"boundary.json")
        require(r["sha256"]==sha and r["manifest"]==PARCEL_VAL and r["n"]==118,"Different parcel set")
        return {"lines":r}
    folder=root/name/phase
    path=folder/"result.json"
    require(parse(folder/"checked.json")==dict(manifest=EVAL[phase][1],result=checksum(path)), "Unverified output")
    r=parse(path)
    check_result(phase,r)
    if phase=="legacy":
        return {"det":r["metrics"]["detect/default"]["f1_at_50"]}
    rows=list(read(folder/"review.jsonl"))
    require(len({x["id"] for x in rows})==len(rows)==22248,"Wrong change sample count")
    small=[v for v in rows if 0<v["positive"]*100<=v["pixels"]]
    tiny=[v for v in small if v["positive"]*1000<=v["pixels"]]
    require(len(small)==3964 and len(tiny)==803,"Wrong change strata")
    m=r["metrics"]["change/default"]
    band=r["change_by_area"]["cd/le_1pct"]
    for group,reference in ((rows,m),(small,band)):
        for key in ("tp","fp","fn"):
            require(sum(x[key] for x in group)==reference[key],"Change counts differ")
    return dict(cd=m["foreground_iou"],small=band["foreground_iou"],
                small_precision=band["tp"]/max(1,band["tp"]+band["fp"]),
                small_recall=band["tp"]/max(1,band["tp"]+band["fn"]),
                tiny=sum(x["tp"] for x in tiny)/sum(x["positive"]+x["fp"] for x in tiny),
                small_miss=sum(not x["tp"] for x in small),tiny_miss=sum(not x["tp"] for x in tiny),
                empty=m["empty_false_pixel_rate"])


def snapshot(cache):
    rows={}
    expanded=all((ROOT/f"sunday{i}.queue").is_file() for i in (0,1))
    jobs=ALL_JOBS if expanded else JOBS
    for name,(variant,seed,_,title) in jobs.items():
        step=0
        state=ROOT/(name+".state")
        log=ROOT/name/"logging.jsonl"
        current=state.read_text().strip() if state.exists() else "unregistered"
        budget=steps(variant)
        if log.exists():
            for line in reversed(log.read_text().splitlines()):
                if "global_step/max_steps" in line and line.endswith("}"):
                    step=int(json.loads(line)["global_step/max_steps"].split("/")[0])
                    break
        row=rows[name]=dict(title=title,seed=seed,state=current,total=budget,step=step)
        if name in sunday.EXTRA:
            row.update(reference=sunday.REFERENCE[name],reserve=name in sunday.RESERVE)
        try:
            if not (ROOT/(name+".train.done")).exists():
                continue
            row["step"]=budget
            sha=parse(ROOT/name/"checked.json")["sha256"]
            row["sha256"]=sha
            for phase in ("segment","boundary","change","legacy"):
                if not (ROOT/(name+"."+phase+".done")).exists():
                    continue
                key=name,phase,sha
                if key not in cache:
                    cache[key]=read_phase(name,phase,sha)
                row.update(cache[key])
        except Exception:
            traceback.print_exc()
            row["state"]="failed-check"
    complete=all(r["state"]=="complete" and all(k in r for k in ("det","small","aerial"))
                 and (not name.startswith("parcel") or "lines" in r) for name,r in rows.items())
    finished=all((ROOT/f"lane{i}.finished").is_file() for i in (0,1))
    if expanded:
        finished=finished and all((ROOT/f"sunday{i}.finished").is_file() for i in (0,1))
    return dict(done=complete,finished=finished,rows=rows)


def publish(data):
    path=DEST/"index.html"
    html=path.read_text(encoding="utf8")
    require("data:image/" not in html and 'id="private-review"' not in html,"Private page")
    d=json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    require(d["extension"]["done"] and d["extension"]["results"]["C"]["change"]["small_precision"]>0,
            "Finish the extension report first")
    d["weekend"]=data
    d["updated"]=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    atomic(path,render(d))
    print(d["updated"],len(data["rows"]),"jobs",[(k,r["state"],r["step"]) for k,r in data["rows"].items()
          if r["state"] not in ("queued","standby","deferred")],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--watch",action="store_true")
    cli=p.parse_args()
    cache={}
    for _ in range(2160):
        status=snapshot(cache)
        atomic(ROOT/"summary.json",json.dumps(status,ensure_ascii=False,allow_nan=False))
        publish(status)
        if status["finished"] or not cli.watch:
            break
        time.sleep(120)
