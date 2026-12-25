"""Matched CPU panel using immutable 4B logits. Publish only after full validation."""
from pathlib import Path
import json
import sys

import numpy as np

from scripts.night import atomic, checksum, parse, require
from scripts.sam_prior import ROOT as OLD, PANEL, WEIGHT, PARTS, load, prior_path, stream, SIZE
from scripts.sam_panel import evaluate, summarize, url, EXAMPLES, wait_for
from scripts.sam31 import Sam31, WEIGHT as SAM31, SOURCE, VARIANTS, concept

ROOT = Path("runs/sam31-v1")
WORKERS = 6


def protocol():
    return dict(panel=PANEL,parent=WEIGHT,sam31=SAM31,source=SOURCE,parts=WORKERS,
                code={k:checksum(Path(__file__).with_name(k+".py"))
                      for k in ("sam31","sam31_panel","sam_refine","sam_panel","sam_prior")})


def prepare():
    require(not ROOT.exists(),"Already initialized")
    count=0
    for i,sample in stream():
        concept(sample["prompt"],len(sample["native"]))
        count+=1
    require(count==SIZE,"Changed panel")
    (ROOT/"cases").mkdir(parents=True)
    atomic(ROOT/"protocol.json",json.dumps(protocol()))
    print("Verified all 584 prompt templates",flush=True)


def infer(i,sample,model):
    z,route=load(i,sample)
    images=[x.permute(1,2,0).contiguous().numpy() for x in sample["native"]]
    if route==sample["task"]:
        masks,stats=model.infer(z,images,sample["prompt"])
    else:
        masks,stats={k:np.zeros_like(z,dtype=bool) for k in VARIANTS},{}
    # The target is read only after the mask computation has returned.
    seg=sample["task"]=="segment"
    target=sample["target"][0,0]
    counts=evaluate(masks,target,seg)
    if i in EXAMPLES:
        atomic(ROOT/"cases"/f"{i}.json",json.dumps(dict(
            prompt=sample["prompt"],images=[url(x) for x in images],truth=url((target>0).numpy()),
            valid=url((target>=0).numpy()),masks={k:url(v & (target>=0).numpy()) for k,v in masks.items()}),
            ensure_ascii=False))
    return dict(index=i,prior=checksum(prior_path(i)),route_ok=route==sample["task"],
                pixels=int((target>=0).sum()),positive=int((target>0).sum()),stats=stats,
                source=sample["source"] if seg else None,metrics=counts)


def worker(part):
    require(0<=part<WORKERS and not (ROOT/f"worker{part}.json").exists(),"Existing or unknown worker")
    model=Sam31()
    results={}
    for i,sample in stream():
        if i%WORKERS!=part:
            continue
        path=ROOT/"cases"/f"{i}.counts.json"
        wait_for(prior_path(i))
        if not path.exists():
            atomic(path,json.dumps(infer(i,sample,model)))
        record=parse(path)
        require(record["index"]==i and record["prior"]==checksum(prior_path(i)),"4B prior changed")
        results[str(i)]=checksum(path)
        if len(results)==1 or len(results)%5==0:
            print("SAM 3.1",part,len(results),flush=True)
    require(set(results)=={str(i) for i in range(part,SIZE,WORKERS)},"Incomplete shard")
    atomic(ROOT/f"worker{part}.json",json.dumps(results))
    print("Complete",part,len(results),flush=True)


def publish():
    require(not (ROOT/"summary.json").exists(),"Already published")
    for part in range(WORKERS):
        marker=ROOT/f"worker{part}.json"
        wait_for(marker)
        require(parse(marker)=={str(i):checksum(ROOT/"cases"/f"{i}.counts.json")
                                for i in range(part,SIZE,WORKERS)},"Worker drift")
    for part in range(PARTS):
        wait_for(OLD/"priors"/f"part{part}.json")
    wait_for(OLD/"summary.json")
    prior=parse(OLD/"summary.json")
    require(prior["protocol"]["panel"]==PANEL and prior["protocol"]["parent"]==WEIGHT,"Mismatched baseline")
    rows=[]
    for i in range(SIZE):
        current,previous=[parse(p/"cases"/f"{i}.counts.json") for p in (ROOT,OLD)]
        require(current["metrics"]["base"]==previous["metrics"]["base"] and
                all(current[k]==previous[k] for k in ("route_ok","source","index","positive","pixels","prior"))
                and current["prior"]==checksum(prior_path(i)),"Unmatched base prediction")
        rows.append(current)
    data=summarize(rows,modes=VARIANTS,protocol=protocol())
    require(data["rows"]["base"]==prior["rows"]["base"],"Different Qwen CPU scores")
    for key in ("edge","object","recover"):
        data["rows"]["previous_"+key]=prior["rows"][key]
        data["effects"]["previous_"+key+" − base"]=prior["effects"][key+" − base"]
    images=[]
    for i in sorted(EXAMPLES):
        cur,old=[parse(p/"cases"/f"{i}.json") for p in (ROOT,OLD)]
        require(all(cur[k]==old[k] for k in ("prompt","images","truth","valid")) and
                cur["masks"]["base"]==old["masks"]["base"],"Gallery changed")
        for key in ("edge","object","recover"):
            cur["masks"]["previous_"+key]=old["masks"][key]
        images.append(cur)
    out=ROOT/"private-sam.json"
    atomic(out,json.dumps(images,ensure_ascii=False))
    data["gallery"]=checksum(out)
    atomic(ROOT/"summary.json",json.dumps(data,allow_nan=False,ensure_ascii=False))
    print("Verified",SIZE,len(images),flush=True)


if __name__=="__main__":
    arg=sys.argv[1]
    if arg=="prepare":
        prepare()
    else:
        require(parse(ROOT/"protocol.json")==protocol(),"Protocol mismatch")
        if arg=="publish":
            publish()
        else:
            worker(int(arg))
