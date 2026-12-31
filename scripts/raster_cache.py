"""Private, fixed CPU probe of the frozen 4B parent. Never write an image or path to Git."""
from collections import Counter
from pathlib import Path
import time

import torch
from safetensors.torch import save_file

from qwen_rs.data import read_inputs
from qwen_rs.runtime import open_checkpoint
from scripts.generation_job import PARENT, SHA, TRAIN
from scripts.map_data import CD, SAT, VAL, checksum, key, read, require, target, training, validation, write

CACHE=Path("runs/raster-pilot-v1")
DATA=Path("runs/joint-input-v1/expanded")
PROMPT="生成整幅影像的地物分类图，逐像素标注耕地、林地、水域、草地、居民地、道路、大棚、园地、裸地、硬化地表和其他。"


def choose(rows,root,task,n):
    seen=set()
    count=Counter()
    for r in sorted(rows,key=key):
        if r["size"]!=[512,512] or r["group"] in seen:
            continue
        if task=="segment":
            band="land"
        else:
            y=target(root,r)
            band="empty" if not y.any() else "small" if y.mean()<=.01 else "large"
            if count[band]>=n//3:
                continue
        seen.add(r["group"])
        count[band]+=1
        yield root,r,band
        if len(seen)==n:
            return
    raise ValueError("Insufficient independent pilot groups")


def selection():
    require(checksum(DATA/"instructions_train.jsonl")==TRAIN,"Training set changed")
    rows=list(read(DATA/"instructions_train.jsonl"))
    parts={}
    for task,kind in (("segment","land"),("change","change")):
        base,val=validation(kind,training(kind))
        train=[r for r in rows if r["task"]==task and
               r["dataset"] in (("land-cover-v2",) if kind=="land" else ("cd","cd-extension"))]
        require(not {r["group"] for r in train}&{r["group"] for r in val},"Shared group")
        parts[task]=list(choose(train,DATA,task,12))+list(choose(val,base,task,6))
    return [x for pair in zip(*parts.values(),strict=True) for x in pair]


def extract(args,out,native):
    task,frames,_,_,clues,*_=args
    mask,aux=out
    if task=="segment":
        return aux["map_logits"],clues[:,:64],native.float()/127.5-1
    return mask,(frames[:1]-frames[1:]).abs(),(native[:1].float()-native[1:].float()).abs()/255


@torch.no_grad()
def cache():
    require(not torch.cuda.is_available() and checksum(PARENT/"rs.safetensors")==SHA,"Wrong device or parent")
    torch.set_num_threads(16)
    items=selection()
    print("Selection",Counter((r["split"],b) for _,r,b in items),flush=True)
    CACHE.mkdir(exist_ok=True)
    manifest=[]
    model,_=open_checkpoint(PARENT,torch.device("cpu"))
    for i,(root,row,band) in enumerate(items):
        now=time.monotonic()
        x,_=read_inputs([root/p for p in row["images"]],768,True)
        task=row["task"]
        prompt=PROMPT if task=="segment" else row["instruction"]
        capture=[]
        hook=model.evidence_decoder.scene_time.register_forward_hook(
            lambda _,args,out:capture.append(extract(args,out,x["native"])))
        try:
            pred=model(**x,prompt=prompt)
        finally:
            hook.remove()
        require(pred["task"]==task and len(capture)==1,"Wrong pilot routing: "+pred["task"])
        prior,features,rgb=capture[0]
        truth=torch.from_numpy(target(root,row))[None]
        f=CACHE/f"{i:02d}.safetensors"
        save_file(dict(prior=prior.float().contiguous(),features=features.float().contiguous(),
                       rgb=rgb.contiguous(),truth=truth),str(f))
        manifest.append(dict(split=row["split"],task=task,band=band,key=key(row),sha=checksum(f)))
        print(i,task,tuple(prior.shape),tuple(features.shape),round(time.monotonic()-now,2),flush=True)
    write(CACHE/"manifest.json",dict(parent=SHA,items=manifest,prompt=PROMPT))


if __name__=="__main__":
    cache()
