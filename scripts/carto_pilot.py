"""Matched, frozen-4B trials on existing native aerial, satellite and change samples."""
from collections import Counter
import sys
import random

import numpy as np
import torch
from safetensors.torch import load_file,save_file

from qwen_rs.cartography import make_head,KINDS,line_segments,margin
from qwen_rs.carto_loss import objective
from qwen_rs.raster import RasterHead
from scripts.map_data import checksum,key,require,rgb,write
from scripts.night import parse
from scripts.carto_cache import ROOT,SHA,pilot
from scripts.raster_cache import CACHE,selection
from scripts.carto_metrics import score,measure,target_info
from scripts.raster_export import png

PARENT=CACHE/"pilot-bundle/final"
PARENT_SHA="be9ffc64a175668194363692cdd923502d333f6884b395bf76c115b6685399ce"
NAMES=("expanded","previous","area","shape")
EPOCHS=5
SIDE=256


@torch.no_grad()
def cases():
    air=parse(ROOT/"aerial.json")
    old=parse(CACHE/"manifest.json")
    require(air["parent"]==old["parent"]==SHA and checksum(PARENT/"rs.safetensors")==PARENT_SHA,
            "Unverified 4B weights")
    rows=[]
    for i,(base,r) in enumerate(pilot()):
        f=ROOT/f"air-{i:02d}.safetensors"
        require(air["items"][i]==dict(split=r["split"],sha=checksum(f),key=key(r)),"Aerial cache changed")
        d=load_file(str(f))
        photo=d["rgb"].float()/255
        for j,kind in enumerate(("building","road")):
            z=d["prior"][:,j:j+1]
            rows.append((r["split"],kind,(z,photo,photo),d["truth"].eq(j+1).byte(),z,base,r))
    branch=CACHE/"rollout/categorical.safetensors"
    require(checksum(branch)==parse(PARENT/"rs.json")["pilot"]["source"],"Different map branch")
    net=RasterHead("categorical")
    net.load_state_dict(load_file(str(branch)),strict=True)
    net.eval()
    for i,(base,r,_) in enumerate(selection()):
        f=CACHE/f"{i:02d}.safetensors"
        require(old["items"][i]["key"]==key(r) and old["items"][i]["sha"]==checksum(f),"4B cache changed")
        d=load_file(str(f))
        context=net.condition(d["prior"],d["features"],d["rgb"])
        full=net.sample(context)[0]
        y=d["truth"][0]
        if r["task"]=="segment":
            kind="land"
            old_z,z=[margin(x,6) for x in (context[1],full)]
            im=photo=(d["rgb"]+1)/2
            y=torch.where(y==255,255,(y==6).byte())
        else:
            kind="change"
            old_z,z=[x[:,1:]-x[:,:1] for x in (context[1],full)]
            im=d["rgb"]
            photo=torch.from_numpy(np.stack(rgb(base,r))).float().mean(0).permute(2,0,1)[None]/255
        rows.append((r["split"],kind,(z,im,photo),y,old_z,base,r))
    return rows


def crop(inputs,y,rng,side=SIDE):
    h,w=y.shape
    focus=(y==1).nonzero()
    if len(focus) and rng.random()<.70:
        i,j=focus[rng.randrange(len(focus))].tolist()
        top=max(0,min(h-side,i-rng.randrange(side)))
        left=max(0,min(w-side,j-rng.randrange(side)))
    else:
        top,left=rng.randrange(h-side+1),rng.randrange(w-side+1)
    tokens=inputs[-1].shape[1]==1024
    if tokens:
        if h!=w or h!=1024 or side%32:
            raise ValueError("Expected aligned aerial crop")
        top,left=top//32*32,left//32*32
    section=(...,slice(top,top+side),slice(left,left+side))
    flip=rng.randrange(8)
    def transform(x):
        window=section
        if tokens and x.ndim==4 and x.shape[1]==1024:
            window=(...,slice(top//32,(top+side)//32),slice(left//32,(left+side)//32))
        patch=x[window].rot90(flip%4,(-2,-1))
        return (patch.flip(-1) if flip>=4 else patch).contiguous()
    return tuple(transform(x) for x in inputs),transform(y)


def update(net,opt,inputs,y,kind,rng,geometric,tuned=False):
    x,t=crop(inputs,y,rng,384 if inputs[-1].shape[1]==1024 else SIDE)
    opt.zero_grad(set_to_none=True)
    loss=objective(net(*x,kind),t,kind,geometric,tuned,inputs[-1].shape[1]==1024)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return float(loss.detach())


def fit(folder,train,version,epochs):
    require(all(split=="train" for split,*_ in train),"Only training features may be used")
    logs={}
    for name in ("area","shape"):
        torch.manual_seed(42)
        rng=random.Random(42)
        net=make_head(version)
        opt=torch.optim.AdamW(net.parameters(),lr=.0015 if version==1 else .0009,weight_decay=.01)
        history=[]
        for epoch in range(epochs):
            order=list(range(len(train)))
            rng.shuffle(order)
            loss=0.
            for i in order:
                _,kind,x,y,*_=train[i]
                loss+=update(net,opt,x,y,kind,rng,name=="shape",version==2)
            history.append(loss/len(train))
            print(name,epoch+1,history[-1],flush=True)
        f=folder/(name+".safetensors")
        save_file(net.state_dict(),str(f))
        logs[name]=dict(sha=checksum(f),parameters=sum(p.numel() for p in net.parameters()),loss=history)
    write(folder/"fit.json",logs)


def preview(y):
    return png(y.cpu().numpy().astype(np.uint8)*255)


@torch.no_grad()
def test(folder,held,version):
    info=parse(folder/"fit.json")
    nets={}
    for k in ("area","shape"):
        f=folder/(k+".safetensors")
        require(checksum(f)==info[k]["sha"],"Cartographic weights changed")
        net=make_head(version)
        net.load_state_dict(load_file(str(f)),strict=True)
        nets[k]=net.eval()
    gallery=[]
    stats={k:{n:[] for n in NAMES} for k in KINDS}
    for idx,(split,k,x,y,old_z,base,r) in enumerate(held):
        require(split=="val","Unseen cases only")
        truth=target_info(y,k)
        masks=dict(expanded=old_z[0,0]>=0,previous=x[0][0,0]>=0)
        for n,net in nets.items():
            logits,raw=net(*x,k)
            masks[n]=logits[0,0]>=0
        lines=line_segments(raw,y.shape)
        require(torch.isfinite(lines).all(),"Invalid endpoints")
        for n,m in masks.items():
            stats[k][n].append(measure(m,truth,k,lines if n=="shape" else None))
        gallery.append(dict(kind=k,prompt=r["instruction"] if k=="change" else
                            dict(building="提取建筑",road="提取道路",land="生成整图并提取道路")[k],
                            source=[png(im) for im in rgb(base,r)],truth=preview(y==1),
                            pred={n:preview(m) for n,m in masks.items() if n!="expanded"},
                            lines=lines.round(decimals=2).tolist(),counts={n:stats[k][n][-1] for n in NAMES}))
        print("held",idx,k,len(lines),flush=True)
    write(folder/"private.json",gallery)
    write(folder/"counts.json",stats)
    return stats


def run():
    torch.set_num_threads(5)
    require(not torch.cuda.is_available(),"CPU pilot")
    data=cases()
    train=[r for r in data if r[0]=="train"]
    held=[r for r in data if r[0]=="val"]
    require(len(train)==56 and len(held)==28,"Unexpected trial size")
    version=2 if "--dedicated" in sys.argv else 1
    epochs=10 if version==2 else EPOCHS
    if version==2:
        train=train+2*[r for r in train if r[1]=="building"]
    folder=ROOT/("dedicated" if version==2 else "trial")
    folder.mkdir(exist_ok=True)
    if not (folder/"fit.json").exists():
        fit(folder,train,version,epochs)
    test(folder,held,version)
    stats=parse(folder/"counts.json")
    results={k:{n:score(rows) for n,rows in values.items()} for k,values in stats.items()}
    report=dict(parent=PARENT_SHA,seed=42,epochs=epochs,steps=len(train)*epochs,train=Counter(t[1] for t in data if t[0]=='train'),
                val=Counter(t[1] for t in held),results=results,fit=parse(folder/"fit.json"),
                gallery=checksum(folder/"private.json"),counts=checksum(folder/"counts.json"),
                air=checksum(ROOT/"aerial.json"),prior=checksum(CACHE/"manifest.json"))
    write(folder/"summary.json",report)
    print("Pilot",checksum(folder/"summary.json"),flush=True)


if __name__=="__main__":
    run()
