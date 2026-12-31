"""Private RGB and 4B binary responses for the labelled aerial building/road panel."""
from collections import Counter
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from safetensors.torch import save_file

from qwen_rs.data import read_inputs
from qwen_rs.runtime import open_checkpoint
from scripts.raster_cache import PARENT,SHA
from scripts.map_data import key,read,checksum,write,require

ROOT=Path("runs/carto-pilot-v1")
AIR=Path("/data/seg-1218-v1/abc")
SPLITS={"train":("C","6a3c6dfb136a1c93ef7669858d3f0e442dcca7ed61506df6e60dd4c89ad98e97"),
        "val":("aerial","2eb8e4d1a20c1f4d2a049ddb939f49a3068ced94f39e9445c7a9c747aaf51986")}
PROMPTS=("提取建筑","提取道路")


def aerial():
    splits={}
    for split,(folder,sha) in SPLITS.items():
        root=AIR/folder
        f=root/("instructions_"+split+".jsonl")
        require(checksum(f)==sha,"Changed aerial split")
        rows={}
        for r in read(f):
            if not r["group"].startswith("air-"):
                continue
            require(r["split"]==split and r["class_ids"]==list(range(8)) and
                    r["size"]==[1024,1024] and r["task"]=="segment","Different aerial schema")
            require(rows.setdefault(key(r),r)["mask"]==r["mask"],"Inconsistent label")
        require(len(rows)==(420 if split=="train" else 210),"Changed aerial panel")
        splits[split]=[(root,r) for _,r in sorted(rows.items(),key=lambda v:v[0])]
    for field in ("group","mask"):
        require(not {r[field] for _,r in splits["train"]}&{r[field] for _,r in splits["val"]},"Overlap")
    return splits


def pilot():
    result=[]
    for split,rows in aerial().items():
        group_count=Counter()
        for base,r in rows:
            g=r["group"]
            if group_count[g]>=(1 if split=="train" else 2):
                continue
            group_count[g]+=1
            result.append((base,r))
            if len(result)==(16 if split=="train" else 24):
                break
    require(len(result)==24 and sum(r["split"]=="val" for _,r in result)==8,"Short pilot")
    return result


def truth(base,row):
    y=np.asarray(Image.open(base/row["mask"]))
    require(y.shape==(1024,1024) and y.dtype==np.uint8 and y.max()<=7,"Aerial labels outside 0..7")
    return torch.from_numpy(y.copy())


@torch.no_grad()
def extract(net,inputs):
    logits=[]
    for prompt in PROMPTS:
        pred=net(**inputs,prompt=prompt)
        require(pred["task"]=="segment","Aerial routing failure")
        logits.append(pred["output"].float())
    return torch.cat(logits,1)


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    require(not torch.cuda.is_available() and checksum(PARENT/"rs.safetensors")==SHA,"Wrong model or device")
    rows=pilot()
    print("aerial",len(rows),flush=True)
    ROOT.mkdir(exist_ok=True)
    model,_=open_checkpoint(PARENT,torch.device("cpu"))
    torch.set_num_threads(16)
    items=[]
    for i,(base,r) in enumerate(rows):
        start=time.monotonic()
        inputs,_=read_inputs([base/r["images"][0]],768,True)
        response=extract(model,inputs)
        y=truth(base,r)
        f=ROOT/f"air-{i:02d}.safetensors"
        save_file(dict(rgb=inputs["native"].contiguous(),prior=response.contiguous(),truth=y),str(f))
        items.append(dict(split=r["split"],sha=checksum(f),key=key(r)))
        print(i,r["split"],[int((y==k).sum()) for k in (1,2)],round(time.monotonic()-start,1),flush=True)
    write(ROOT/"aerial.json",dict(parent=SHA,prompts=PROMPTS,items=items))


if __name__=="__main__":
    run()
