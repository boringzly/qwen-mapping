"""Train matched cartographic branches on all aligned 4B map data, with immutable parent weights."""
from collections import Counter
import hashlib
import random
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file,save_file

from qwen_rs.data import read_inputs,read_target,model_inputs
from qwen_rs.runtime import open_checkpoint
from qwen_rs.cartography import KINDS,condition,line_segments,make_head,roof_inputs
from scripts.carto_cache import aerial,truth,PROMPTS,SPLITS
from scripts.carto_metrics import target_info,measure,score
from scripts.carto_pack import bundle
from scripts.carto_pilot import update
from scripts.generation_job import TRAIN,expected_meta,SERIES
from scripts.map_data import SAT_SHA,CD_SHA,key,read,require,checksum,write,training,validation,target
from scripts.night import parse
from scripts.raster_cache import DATA,PROMPT

ROOT=Path("runs/carto-v1")
PREV=Path("runs/raster-v1")
PIN="f9ceffd67289457a78e35d422af19105ce73b57e1da192919cada275a00afedb"
NAMES=("onepass","categorical")
ARMS=("area","shape")
SIZE=dict(train=dict(building=420,road=420,land=9700,change=25500),
          val=dict(building=210,road=210,land=500,change=22248))
REPEATS=dict(building=16,road=8,land=1,change=1)
STRIDE=200
SEED=42


def panels():
    require(checksum(DATA/"instructions_train.jsonl")==TRAIN,"Expanded training source changed")
    train=list(read(DATA/"instructions_train.jsonl"))
    require(len(train)==49000 and all(r["split"]=="train" for r in train),"Training split mismatch")
    data={s:[(kind,base,r) for base,r in items for kind in ("building","road")] for s,items in aerial().items()}
    for k in ("land","change"):
        base,held=validation(k,training(k))
        items=[r for r in train if (r["task"]=="change" if k=="change" else str(r["dataset"]) in ("land-cover-v2","3"))]
        for field in (key,lambda r:r["group"]):
            require(not set(map(field,items))&set(map(field,held)),"Validation leakage")
        for source,split,rows in ((DATA,"train",items),(base,"val",held)):
            unique={}
            for r in rows:
                require(r["split"]==split and unique.setdefault(key(r),r)["mask"]==r["mask"],"Conflicting labels")
            data[split].extend((k,source,r) for _,r in sorted(unique.items()))
    for s,items in data.items():
        require(dict(Counter(k for k,_,_ in items))==SIZE[s],"Changed panel")
    random.Random(SEED).shuffle(data["train"])
    return data


def plan(data):
    require(SERIES=="raster" and checksum(PREV/"ready.json")==PIN,"Different generation queue")
    files=set(parse(PREV/"ready.json")["code"])
    files.update(str(p) for p in Path("scripts").glob("carto*.py"))
    files.update(("scripts/run_carto.sh","qwen_rs/data.py","qwen_rs/cartography.py","qwen_rs/carto_loss.py",
                  "qwen_rs/vector_export.py","qwen_rs/diagnostics.py","qwen_rs/landcover.py"))
    return dict(parent_plan=PIN,parents=list(NAMES),train=TRAIN,aerial={k:v[1] for k,v in SPLITS.items()},
                satellite=SAT_SHA,change=CD_SHA,seed=SEED,repeats=REPEATS,counts=SIZE,
                steps=sum(SIZE["train"][k]*v for k,v in REPEATS.items()),
                order={s:hashlib.sha256("".join(k+key(r) for k,_,r in rows).encode()).hexdigest()
                       for s,rows in data.items()},code={k:checksum(Path(k)) for k in sorted(files)})


def parent(name):
    audit=PREV/(name+".audit.json")
    require(parse(PREV/(name+".verified.json"))==dict(plan=PIN,sha=checksum(audit)),"Unsealed map weights")
    record=parse(audit)
    ck=PREV/name/"final"
    sha=checksum(ck/"rs.safetensors")
    require(record["plan"]==PIN and record["job"]==name and record["row"]["weights"]==record["weights"][name]==sha
            and parse(ck/"rs.json")==expected_meta(name),"Changed parent")
    return ck,sha


def label(k,base,r):
    if k in ("road","building"):
        return (truth(base,r)==(1 if k=="building" else 2)).byte()
    if r["split"]=="val":
        y=torch.from_numpy(target(base,r))
    else:
        t=read_target(base,r,"default",tuple(r["size"]),joint=k=="land")
        if k=="change":
            return torch.where(t[0,0]<0,255,t[0,0].byte())
        y=t[1][0,0]
    return torch.where(y==255,255,(y==6).byte()) if k=="land" else y


@torch.no_grad()
def example(net,device,k,base,r):
    p=PROMPTS[0] if k=="building" else PROMPTS[1] if k=="road" else PROMPT if k=="land" else r["instruction"]
    inputs,_=read_inputs([base/file for file in r["images"]],768,True)
    x=model_inputs(inputs,device)
    result=net(**x,prompt=p)
    values=condition(result,x["native"],k)
    if k=="building":
        values=roof_inputs(net,values,x["native"])
    y=label(k,base,r)
    require(y.shape==values[0].shape[-2:] and values[0].isfinite().all(),"Grid/logits differ")
    return values,y


def progress(folder,seal,phase,i,total):
    write(folder/"status.json",dict(**seal,phase=phase,i=i,total=total))
    print(phase,i,total,flush=True)
    require(not (ROOT/"stop").exists(),"Paused after save")


def learn(net,device,folder,seal,rows):
    nets={}
    opts={}
    for n in ARMS:
        torch.manual_seed(SEED)
        nets[n]=make_head(3).to(device)
        opts[n]=torch.optim.AdamW(nets[n].parameters(),lr=.00035,weight_decay=.01)
    last=folder/"resume.pt"
    start=0
    losses={n:0. for n in ARMS}
    if last.exists():
        state=torch.load(last,map_location="cpu",weights_only=True)
        require(state["seal"]==seal,"Checkpoint belongs to another trial")
        for n in ARMS:
            nets[n].load_state_dict(state["models"][n])
            opts[n].load_state_dict(state["opts"][n])
        start,losses=state["index"],state["losses"]
    progress(folder,seal,"train",start,len(rows))
    for i in range(start,len(rows)):
        k,base,r=rows[i]
        x,y=example(net,device,k,base,r)
        y=y.to(device)
        for n in ARMS:
            rng=random.Random(SEED+i)
            for _ in range(REPEATS[k]):
                losses[n]+=update(nets[n],opts[n],x,y,k,rng,n=="shape",True)
        if (i+1)%STRIDE==0 or i+1==len(rows):
            tmp=folder/"next.pt"
            torch.save(dict(index=i+1,seal=seal,losses=losses,models={n:m.state_dict() for n,m in nets.items()},
                            opts={n:o.state_dict() for n,o in opts.items()}),tmp)
            tmp.replace(last)
            progress(folder,seal,"train",i+1,len(rows))
    result={}
    for n,model in nets.items():
        f=folder/(n+".safetensors")
        save_file(model.cpu().state_dict(),str(f))
        result[n]=checksum(f)
    write(folder/"fit.json",dict(seal=seal,weights=result,losses=losses))


@torch.no_grad()
def evaluate(net,device,folder,seal,rows,fit):
    nets={}
    for n in ARMS:
        f=folder/(n+".safetensors")
        require(checksum(f)==fit[n],"Refiner weights changed")
        nets[n]=make_head(3)
        nets[n].load_state_dict(load_file(str(f)),strict=True)
        nets[n].to(device).eval()
    progress(folder,seal,"val",0,len(rows))
    for i in range(0,len(rows),STRIDE):
        end=min(i+STRIDE,len(rows))
        part=folder/f"val-{i:05d}.json"
        if not part.exists():
            records=[]
            for k,base,r in rows[i:end]:
                x,y=example(net,device,k,base,r)
                gold=target_info(y,k)
                stats=dict(previous=measure(x[0][0,0]>=0,gold,k))
                for name,model in nets.items():
                    z,raw=model(*x,k)
                    require(z.isfinite().all() and raw.isfinite().all(),"Nonfinite outputs")
                    lines=line_segments(raw,y.shape).cpu() if name=="shape" else None
                    stats[name]=measure(z[0,0]>=0,gold,k,lines)
                records.append(dict(kind=k,id=key(r),stats=stats))
            write(part,dict(seal=seal,fit=fit,records=records))
        progress(folder,seal,"val",end,len(rows))


def rescore(folder,seal,rows,fit):
    data={k:{n:[] for n in ("previous",*ARMS)} for k in KINDS}
    for i in range(0,len(rows),STRIDE):
        saved=parse(folder/f"val-{i:05d}.json")
        require(saved["seal"]==seal and saved["fit"]==fit,"Incorrect panel")
        for (k,_,r),result in zip(rows[i:i+STRIDE],saved["records"],strict=True):
            require(result["id"]==key(r) and result["kind"]==k and r["split"]=="val","Case mismatch")
            for n,items in data[k].items():
                m=result["stats"][n]
                require(m["n"]==1 and all(isinstance(a,int) and a>=0 for a in m.values()),"Bad counts")
                require(m["tp"]+m["fn"]==result["stats"]["previous"]["tp"]+result["stats"]["previous"]["fn"],
                        "Ground truth changed")
                items.append(m)
    return {k:{n:score(items) for n,items in arms.items()} for k,arms in data.items()}


def run():
    torch.set_num_threads(2)
    command=sys.argv[1]
    rows=panels()
    info=plan(rows)
    ready=ROOT/"ready.json"
    if command=="prepare":
        ROOT.mkdir(exist_ok=True)
        if not ready.exists():
            write(ready,info)
        require(parse(ready)==info,"Plan changed")
        print(checksum(ready),info["counts"],info["steps"])
        return
    require(command in NAMES and torch.cuda.device_count()==1 and parse(ready)==info,"Wrong lane, device or plan")
    folder=ROOT/command
    folder.mkdir(exist_ok=True)
    ck,sha=parent(command)
    seal=dict(job=command,plan=checksum(ready),parent=sha)
    device=torch.device("cuda")
    net,_=open_checkpoint(ck,device)
    net.requires_grad_(False)
    if not (folder/"fit.json").exists():
        learn(net,device,folder,seal,rows["train"])
    fit=parse(folder/"fit.json")
    require(fit["seal"]==seal,"Wrong refiner")
    weights=fit["weights"]
    evaluate(net,device,folder,seal,rows["val"],weights)
    results=rescore(folder,seal,rows["val"],weights)
    require(all(m["n"]==SIZE["val"][k] for k,a in results.items() for m in a.values()),"Short evaluation")
    model_sha=bundle(ck,sha,folder/"shape.safetensors",weights["shape"],folder/"final",command,3)
    _,again=parent(command)
    require(again==sha and results==rescore(folder,seal,rows["val"],weights),"Changed during evaluation")
    write(folder/"verified.json",dict(**seal,fit=weights,adapter=model_sha,results=results))
    progress(folder,seal,"complete",len(rows["val"]),len(rows["val"]))


if __name__=="__main__":
    run()
