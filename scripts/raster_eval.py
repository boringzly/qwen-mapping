"""Sealed, single-prompt map scoring. Never turn multiple query masks into a map."""
from collections import Counter
import fcntl
import gc

import numpy as np
import torch

from qwen_rs.data import read_inputs,model_inputs
from qwen_rs.raster_predict import output_map
from qwen_rs.runtime import open_checkpoint
from scripts import generation_job as job
from scripts.map_data import CD,SAT,VAL,key,target,training,validation,write,rgb
from scripts.night import checksum,parse,read,require
from scripts.raster_cache import PROMPT
from scripts.raster_geometry import geometry,summarize
from scripts.raster_scores import aggregate,counts,changes,picture,uri

ROOT=job.ROOT


def panel():
    _,land=validation("land",training("land"))
    unique={}
    for r in land:
        k=key(r)
        require(unique.setdefault(k,r)["mask"]==r["mask"],"Incompatible satellite label")
    require(len(unique)==500,"Wrong dense panel")
    for k,r in sorted(unique.items()):
        yield SAT,r,"land"
    # Fixed hash order, 64 samples in each stratum. Do not use prediction errors for selection.
    _,pairs=validation("change",training("change"))
    used=Counter()
    for r in sorted(pairs,key=key):
        y=target(CD,r)
        band="empty" if not y.any() else "small" if y.mean()<=.01 else "large"
        if used[band]<64:
            yield CD,r,band
            used[band]+=1
        if sum(used.values())==192:
            break
    require(len(used)==3 and min(used.values())==64,"Short boundary panel")


def ids(name):
    return ["last","first"] if name=="categorical" or name.endswith("_categorical") else ["last"]


@torch.no_grad()
def measure(name,folder,sha):
    dest=ROOT/(name+".maps.json")
    if dest.exists():
        require(parse(dest)["sha"]==sha,"Different full-map checkpoint")
        return
    require(checksum(folder/"rs.safetensors")==sha,"Incorrect map weights")
    device=torch.device("cuda")
    model,meta=open_checkpoint(folder,device)
    samples=[]
    gallery=[]
    seen=Counter()
    for base,r,band in panel():
        task=r["task"]
        prompt=PROMPT if task=="segment" else r["instruction"]
        inputs,size=read_inputs([base/p for p in r["images"]],768,True)
        pred=model(**model_inputs(inputs,device),prompt=prompt)
        require(pred["task"]==task,"Incorrect map routing")
        predictions={k:output_map(pred,size[::-1],first=k=="first").cpu() for k in ids(name)}
        y=torch.from_numpy(target(base,r))
        sample=dict(id=key(r),band=band,geometry={})
        if task=="segment":
            sample["counts"]={k:counts(y,p) for k,p in predictions.items()}
        for k,p in predictions.items():
            sample["geometry"][k]=geometry(y,p,task=="segment")
        samples.append(sample)
        if seen[band]<(6 if band=="land" else 2):
            gallery.append(dict(id=sample["id"],band=band,task=task,prompt=prompt,truth=picture(y,task),
                                images=[uri(im,True) for im in rgb(base,r)],
                                pred={k:picture(p,task) for k,p in predictions.items()}))
        seen[band]+=1
        del pred
    gallery_path=ROOT/(name+".private-maps.json")
    write(gallery_path,gallery)
    write(dest,dict(sha=sha,items=samples,gallery=checksum(gallery_path)))


def run(name,folder,sha):
    with (ROOT/"expanded.maps.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        measure("expanded",job.PARENT,job.SHA)
    gc.collect()
    torch.cuda.empty_cache()
    measure(name,folder,sha)


def metrics(name,sha):
    path=ROOT/(name+".maps.json")
    data=parse(path)
    require(data["sha"]==sha and checksum(ROOT/(name+".private-maps.json"))==data["gallery"],
            "Map results changed")
    items=data["items"]
    require([(r["id"],r["band"]) for r in items]==[(key(r),band) for _,r,band in panel()],
            "Incomplete full-map panel")
    out=dict(gallery=data["gallery"],counts=checksum(path))
    for k in ids(name):
        dense=aggregate([r["counts"][k] for r in items[:500]])
        require(dense["n"]==500 and dense["ten"][2]==10,"Missing dense class")
        out[k]=dict(land=dense,segment=summarize([r["geometry"][k] for r in items[:500]]),
                    change=summarize([r["geometry"][k] for r in items[500:]]))
    return out


def verify(name,sha,change):
    base=metrics("expanded",job.SHA)
    result=metrics(name,sha)
    rows=list(read(ROOT/name/"change/review.jsonl"))
    require(len(rows)==22248 and all("raster_first" in r and r["routed"] for r in rows),"Missing first step")
    first=changes([r["raster_first"]+[r["positive"],r["pixels"]] for r in rows])
    require(first["small_n"]==3964 and first["empty_n"]==12603,"Different change panel")
    if name=="onepass" or name.endswith("_onepass"):
        require(all(first[k]==change[k] for k in ("cd","small","small_miss","any_empty","empty_fp")),
                "Direct control differs from its first step")
    return dict(expanded=base,model=result,first_change=first)
