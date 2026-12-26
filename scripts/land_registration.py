"""Controlled land study with training-only offsets, identical pixel coverage and raw validation."""
from contextlib import redirect_stdout
import fcntl
from io import StringIO
from itertools import combinations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from qwen_rs.land_offsets import move_labels
from scripts import land_offsets as scan, land_sam_features as dense, land_trial, sam_land_predict as source
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked,gallery
from scripts.map_data import ROOT,DIGEST,SAT_SHA,key,training,validation,write
from scripts.night import checksum,parse,require


OUT = ROOT/"land-registration"
ARMS = ("same_area","to_rgb","to_center")
BATCH,EPOCHS,SEED,STEPS = dense.BATCH,dense.EPOCHS,dense.SEED,dense.STEPS
OFFSET_PLAN = "f3ccea7d579d065a9ebadea45bf4abbb513f7213bad8ed6e33a4890528f22bec"
OFFSET_AUDIT = "7348d88354e2916e3336fff09b06f351901f3b05d119fe249b87696db58e3d4d"
OFFSET_INDEX = "a4edf1e0c45ea15f09543e90ac774df90e4a0a9f8a2563859546799f83623cc6"


def guard():
    scan.guard()
    dense.guard()
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    require(parse(scan.OUT/"plan.json")==scan.plan() and checksum(scan.OUT/"plan.json")==OFFSET_PLAN and
            checksum(scan.OUT/"private-index.json")==OFFSET_INDEX and checksum(scan.OUT/"audit.json")==OFFSET_AUDIT
            and parse(scan.OUT/"checked.json")==dict(index=OFFSET_INDEX,audit=OFFSET_AUDIT,plan=OFFSET_PLAN),
            "Changed training offsets")
    cfg=dense.plan()
    require(parse(dense.OUT/"plan.json")==cfg and checksum(dense.OUT/"plan.json")==source.PLAN and
            checksum(dense.OUT/"epoch.pt")==source.WEIGHTS and checksum(dense.OUT/"audit.json")==source.AUDIT,
            "Changed dual reference")
    center=parse(scan.OUT/"audit.json")["accepted"]["median"]
    code={name:checksum(Path(name)) for name in ("scripts/land_registration.py","scripts/sam_land_predict.py")}
    return dict(cfg,arms=list(ARMS),reference=source.AUDIT,branch="dual",offsets=OFFSET_AUDIT,index=OFFSET_INDEX,
                center=np.rint(center).astype(int).tolist(),mask="intersection",code={**cfg["code"],**code})


def build(name):
    require(name in ARMS,"Unknown training arm")
    return dense.build("dual")


def status(stage,n,total,**extra):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                  train=DIGEST,val=SAT_SHA,**extra))
    print(stage,n,total,flush=True)


def labels(y,estimate,center):
    """Only operate on a training loader's copy. No wrap or filling from adjacent tiles."""
    if not estimate["accepted"]:
        return np.stack((y,y,y))
    a,b=estimate["offset"]
    cy,cx=center
    candidate=np.stack((y,move_labels(y,(a,b)),move_labels(y,(a-cy,b-cx))))
    candidate[:,(candidate==255).any(axis=0)]=255
    return candidate


class Inputs(dense.Inputs):
    def __init__(self,rows,order,index,center):
        features,binding=dense.sealed(rows)
        require(binding==parse(dense.OUT/"audit.json")["cache"],"Changed SAM cache")
        super().__init__(rows,dense.fusion.index(rows),order,features)
        self.index,self.center=index,center

    def __getitem__(self,j):
        r=self.rows[int(self.ids[j])]
        x,z,q,y,s=super().__getitem__(j)
        return x,z,q,labels(y,self.index[key(r)],self.center),s


def initialize():
    models,opts=dense.initialize()
    for m in models.values():
        m.sam.mode="dual"
    return dict(zip(ARMS,models.values())),dict(zip(ARMS,opts.values()))


def update(models,opts,batch,step):
    x,z,q,ys,s=batch
    losses={}
    for j,name in enumerate(ARMS):
        data=x,z,q,ys[:,j].contiguous(),s
        losses.update(dense.update({name:models[name]},{name:opts[name]},data,step))
    return losses


def train(rows,cfg,smoke=False):
    path=OUT/"epoch.pt"
    marker=OUT/"inference.json"
    index=parse(scan.OUT/"private-index.json")
    require(len(rows)==len(index)==9100 and {key(r) for r in rows}==set(index)
            and all(r["split"]=="train" for r in rows),"Changed training split")
    models,opts=initialize()
    first=0
    if not smoke and marker.exists():
        require(parse(marker)==dict(weights=checksum(path),plan=checksum(OUT/"plan.json")),"Changed freeze")
    if not smoke and path.exists():
        state=torch.load(path,map_location="cpu",weights_only=True)
        first=state["epoch"]
        require(state["plan"]==cfg and 1<=first<=EPOCHS and (not marker.exists() or first==EPOCHS),
                "Invalid checkpoint")
        for name,m in models.items():
            m.load_state_dict(state["models"][name],strict=True)
            opts[name].load_state_dict(state["opts"][name])
    with serial_adam():
        for ep in range(first,EPOCHS):
            order=np.random.default_rng(SEED+ep).permutation(len(rows))
            if smoke:
                order=sorted(order,key=lambda i:not index[key(rows[i])]["accepted"])[:2*BATCH]
            ds=Inputs(rows,order,index,cfg["center"])
            batches=DataLoader(ds,batch_size=BATCH,num_workers=0 if smoke else 3)
            require(len(batches)==(2 if smoke else STEPS//EPOCHS),"Wrong training budget")
            for i,batch in enumerate(batches):
                guard()
                step=ep*len(batches)+i+1
                if smoke:
                    y=batch[3]
                    require(torch.equal(y==255,(y[:,:1]==255).expand_as(y)) and
                            (y[:,0]!=y[:,1]).any() and (y[:,1]!=y[:,2]).any(),"Bad matched labels")
                losses=update(models,opts,batch,step)
                if smoke:
                    print("Training-only test",step,losses,flush=True)
                elif step==1 or step%50==0 or i+1==len(batches):
                    status("train",step,STEPS,loss=losses)
            if smoke:
                require(all(m.sam.mode=="dual" and m.sam.project[-1].weight.detach().abs().sum()>0
                            for m in models.values()) and all(float(s["step"])==2
                            for opt in opts.values() for s in opt.state.values()),"Missing update")
                return
            tmp=path.with_suffix(".tmp")
            torch.save(dict(plan=cfg,epoch=ep+1,models={k:m.state_dict() for k,m in models.items()},
                            opts={k:o.state_dict() for k,o in opts.items()}),tmp)
            tmp.replace(path)
    if not marker.exists():
        write(marker,dict(weights=checksum(path),plan=checksum(OUT/"plan.json")))
    return models


def audit(root,rows,dest):
    torch.set_num_threads(2)
    old,prior=checked(dense,dense.build,dense.STEPS,source.PLAN)
    new,arms=checked(sys.modules[__name__],build,STEPS,checksum(OUT/"plan.json"))
    def maps(tile):
        guard()
        return dict(dual=old(tile)["dual"],**new(tile))
    controls=dict(dual=prior["dual"],**arms)
    pairs=list(combinations(["tiles",*controls],2))
    report=compare_maps(OUT,root,rows,controls,maps,pairs)
    require(report["rows"]["dual"]==parse(dense.OUT/"audit.json")["rows"]["dual"] and
            len(report["effects"])==len(pairs),"Changed comparison")
    report.update(reference=source.AUDIT,plan=checksum(OUT/"plan.json"),offsets=OFFSET_AUDIT)
    gallery(rows,new,ARMS,report,dest/"private-gallery.json")
    report["gallery"]=checksum(dest/"private-gallery.json")
    write(dest/"audit.json",report)


def main(task):
    torch.set_num_threads(dense.cache.THREADS)
    require(__debug__ and task in ("prepare","run","check"),"Unknown action")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        rows=training("land")
        root,val=validation("land",rows)
        require(set(map(key,rows)).isdisjoint(map(key,val)),"Tile overlap")
        cfg=plan()
        path=OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Changed plan")
        print("Plan",checksum(path),cfg["params"],flush=True)
        fixture=dict(plan=checksum(path),n=2*BATCH)
        if task=="prepare" and not (OUT/"smoke.json").exists():
            train(rows,cfg,smoke=True)
            write(OUT/"smoke.json",fixture)
        require(parse(OUT/"smoke.json")==fixture,"Missing training-only smoke")
        if task=="run" and not (OUT/"audit.json").exists():
            if not (OUT/"status.json").exists() or parse(OUT/"status.json")["stage"]!="complete":
                nets=train(rows,cfg)
                land_trial.evaluate(nets,root,val,OUT,dense.Forecast(nets,root),guard,status)
            audit(root,val,OUT)
        if task=="check":
            with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
                audit(root,val,Path(tmp))
                for name in ("private-gallery.json","audit.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name),"Different replay")
            print("Replayed",checksum(OUT/"audit.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
