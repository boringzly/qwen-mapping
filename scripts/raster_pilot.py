"""Small paired experiment on frozen expanded features, never promoted to a production model."""
from pathlib import Path
import sys
from scripts.raster_geometry import geometry,summarize

import torch
from safetensors.torch import load_file,save_file

from qwen_rs.raster import RasterHead
from scripts.map_data import checksum,key,require,rgb,write
from scripts.night import parse
from scripts.raster_cache import CACHE,PROMPT,SHA,selection
from scripts.raster_scores import aggregate,binary_counts,changes,counts,picture,uri

NAMES=("expanded","onepass","first","categorical")
EPOCHS=3
OUT=CACHE/"geometry"


def train(mode,train_set,folder,edges,rollout):
    torch.manual_seed(42)
    model=RasterHead(mode)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    order=torch.Generator().manual_seed(42)
    log=[]
    for epoch in range(EPOCHS):
        losses=[]
        for i in torch.randperm(len(train_set),generator=order):
            x,y=train_set[int(i)]
            opt.zero_grad(set_to_none=True)
            loss=model.objective(model.condition(*x),y,geometry=edges,rollout=rollout)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        log.append(sum(losses)/len(losses))
        print(mode,epoch+1,log[-1],flush=True)
    for m in model.out:
        require(m.weight.count_nonzero()>0,"Missing task")
    file=folder/(mode+".safetensors")
    save_file(model.state_dict(),str(file))
    loaded=RasterHead(mode)
    loaded.load_state_dict(load_file(str(file)),strict=True)
    return loaded.eval(),dict(sha=checksum(file),loss=log,params=sum(p.numel() for p in model.parameters()))


def run(edges=False,rollout=False):
    folder=CACHE/"rollout" if rollout else OUT if edges else CACHE
    folder.mkdir(exist_ok=True)
    require(not (folder/"summary.json").exists(),"Pilot already complete")
    require(not torch.cuda.is_available(),"Pilot reserved for CPU")
    torch.set_num_threads(6)
    items=selection()
    manifest=parse(CACHE/"manifest.json")
    require(len(items)==len(manifest["items"])==36 and manifest["parent"]==SHA and
            manifest["prompt"]==PROMPT,"Parent or allocation changed")
    train_set,held=[],[]
    for i,(base,row,band) in enumerate(items):
        f=CACHE/f"{i:02d}.safetensors"
        require(manifest["items"][i]==dict(key=key(row),band=band,sha=checksum(f),task=row["task"],
                                           split=row["split"]),"Changed sample")
        d=load_file(str(f))
        x=(d["prior"],d["features"],d["rgb"])
        if row["split"]=="train":
            train_set.append((x,d["truth"]))
        else:
            held.append((x,d["truth"][0],base,row,band))
    require(len(train_set)==24 and len(held)==12,"Different split")
    direct,a=train("onepass",train_set,folder,edges,rollout)
    flow,b=train("categorical",train_set,folder,edges,rollout)
    contours={k:dict(segment=[],change=[]) for k in NAMES}
    require(a["params"]==b["params"],"Mismatched control")
    land,cd=({k:[] for k in NAMES} for _ in range(2))
    gallery=[]
    with torch.no_grad():
        for x,y,base,row,band in held:
            task=row["task"]
            context=flow.condition(*x)
            end,first=flow.sample(context)
            preds=(context[1],direct.sample(direct.condition(*x))[0],first,end)
            images={}
            for k,z in zip(NAMES,preds,strict=True):
                take=z[0].argmax(0) if task=="segment" else (z[0,1]>=z[0,0]).long()
                if task=="segment":
                    land[k].append(counts(y,take))
                else:
                    cd[k].append(binary_counts(y,take))
                contours[k][task].append(geometry(y,take,task=="segment"))
                images[k]=picture(take,task)
            gallery.append(dict(task=task,band=band,prompt=PROMPT if task=="segment" else row["instruction"],
                                images=[uri(im,True) for im in rgb(base,row)],truth=picture(y,task),pred=images))
    for data in (land,cd):
        require(all(len(v)==6 for v in data.values()),"Partial trial")
    result={k:dict(land=aggregate(land[k]),change=changes(cd[k])) for k in NAMES}
    write(folder/"private-gallery.json",gallery)
    write(folder/"counts.json",dict(land=land,cd=cd,contours=contours))
    raw=parse(folder/"counts.json")
    for k in NAMES:
        require(result[k]==dict(land=aggregate(raw["land"][k]),change=changes(raw["cd"][k])),"Count mismatch")
        result[k]["geometry"]={task:summarize(values) for task,values in raw["contours"][k].items()}
        print(k,result[k]["land"]["seven"],result[k]["change"],flush=True)
    write(folder/"summary.json",dict(parent=SHA,geometry=edges,rollout=rollout,train=24,val=12,epochs=EPOCHS,seed=42,steps=24*EPOCHS,
        models=dict(onepass=a,categorical=b),results=result,counts=checksum(folder/"counts.json"),
        gallery=checksum(folder/"private-gallery.json"),manifest=checksum(CACHE/"manifest.json")))


if __name__=="__main__":
    run("--geometry" in sys.argv or "--rollout" in sys.argv,"--rollout" in sys.argv)
