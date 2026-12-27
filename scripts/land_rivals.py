"""Matched continuation with interior competition, evaluated against the frozen resume control."""
from contextlib import redirect_stdout
import fcntl
from io import StringIO
from itertools import combinations
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from qwen_rs.land_rivals import ARMS, SCALE, MIN_CELLS, interiors, weights, ranking
from scripts import centered_land_predict as centered, land_hierarchy as previous
from scripts import land_registration as reg, land_sam_features as dense, land_context, land_trial
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, training, validation, write
from scripts.night import checksum, parse, require


OUT = ROOT/"land-rivals"
BATCH,EPOCHS,STEPS = reg.BATCH,reg.EPOCHS,reg.STEPS
PARENT = "02f83ed79831c389424054b9f1f97d4a256bf50f774d496dc893f76ea9d08eae"
REFERENCE = "4a946609dab1ea4d26953c796838cb14c33074ef3d532fc12d30e4b129582115"
SEAL = "716fb4e08a3028495f7c8475099c7bcdc33a33703253141a64511884c64c1e61"
LR = previous.LR
SEED = reg.SEED+EPOCHS
CONTROL = "hier_resume"


def guard():
    previous.guard()
    require(not (OUT/"stop").exists(), "Paused")


def build(arm):
    require(arm in ARMS,"Unknown comparison")
    return centered.load_model().train().requires_grad_(True)


def plan():
    base = previous.plan()
    require(checksum(previous.OUT/"plan.json")==PARENT and base==parse(previous.OUT/"plan.json")
            and checksum(previous.OUT/"audit.json")==REFERENCE and checksum(previous.OUT/"verified.sha256")==SEAL
            and base["seed"]==SEED and base["lr"]==LR and base["source"]==centered.WEIGHTS
            and (BATCH,EPOCHS,STEPS)==(previous.BATCH,previous.EPOCHS,previous.STEPS),
            "Wrong continuation control")
    files = ("qwen_rs/land_rivals.py", "scripts/land_rivals.py", "scripts/run_land_rivals.sh",
             "scripts/land_context.py", "scripts/land_detail_audit.py", "scripts/land_trial.py")
    return dict(train=DIGEST,val=SAT_SHA,arms=list(ARMS),reference=REFERENCE,parent=PARENT,control=CONTROL,
                primary="rival_tile - rival_pixel",center=base["center"],index=reg.OFFSET_INDEX,
                seed=SEED,lr=LR,batch=BATCH,epochs=EPOCHS,steps=STEPS,init=centered.WEIGHTS,loss="both + rival",
                scale=SCALE,min_cells=MIN_CELLS,interior=3,params=sum(p.numel() for p in build(ARMS[0]).parameters()),
                code={**base["code"],**{p:checksum(Path(p)) for p in files}})


def initialize():
    torch.manual_seed(SEED)
    models = {k:build(k) for k in ARMS}
    models[ARMS[1]].load_state_dict(models[ARMS[0]].state_dict())
    return models,{k:torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01) for k,net in models.items()}


def update(models,opts,batch,step):
    x,z,q,y,s = batch
    q,s = (v.float().contiguous(memory_format=torch.channels_last) for v in (q,s))
    hist = dense.detail.histogram(y[:,2].contiguous())
    ids,keep = interiors(hist)
    factors = weights(ids,keep)
    lr = LR*min(1.,step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
    losses,initial = {},[]
    for k,model in models.items():
        opt = opts[k]
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        scores = model(x,z.float(),q,s)
        core = dense.parent.objective(scores,hist,"both")
        if step==1:
            initial.append(float(core.detach()))
        loss = core+SCALE*ranking(scores,ids,factors[k])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses[k] = float(loss.detach())
    if step==1:
        require(len(set(initial))==1,"Different starting models")
    return losses


def savepoint(models,opts,cfg,cache,epoch,step,path):
    torch.save(dict(plan=cfg,cache=cache,epoch=epoch,steps=step,
                    models={k:m.state_dict() for k,m in models.items()},
                    opts={k:o.state_dict() for k,o in opts.items()}),path)


def status(stage,n,total,**extra):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                  train=DIGEST,val=SAT_SHA,**extra))
    print(stage,n,total,flush=True)


def train(rows,cfg,smoke=False):
    path=OUT/"epoch.pt"
    marker=OUT/"inference.json"
    index=parse(reg.scan.OUT/"private-index.json")
    require(len(rows)==len(index)==9100 and {key(r) for r in rows}==set(index)
            and all(r["split"]=="train" for r in rows),"Changed training split")
    require(sum(v["accepted"] for v in index.values())==3177, "Changed accepted offsets")
    cache=dense.sealed(rows)[1]
    models,opts=initialize()
    first=0
    if smoke:
        require(not path.exists() and not marker.exists(), "Pilot only before training")
    if marker.exists():
        require(parse(marker)==dict(weights=checksum(path),plan=checksum(OUT/"plan.json")),"Changed freeze")
    if not smoke and path.exists():
        first,n=land_context.load_state(path,models,opts,cfg,cache)
        require(1<=first<=EPOCHS and n==first*(STEPS//EPOCHS) and
                (not marker.exists() or first==EPOCHS),"Invalid checkpoint")
    with serial_adam():
        for ep in range(first,EPOCHS):
            order=np.random.default_rng(SEED+ep).permutation(len(rows))
            if smoke:
                order=sorted(order,key=lambda i:not index[key(rows[i])]["accepted"])[:2*BATCH]
            ds=reg.Inputs(rows,order,index,cfg["center"])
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
                    h = dense.detail.histogram(y[:,2].contiguous())
                    ids,valid = interiors(h)
                    w = weights(ids,valid)
                    require(valid.any() and not torch.equal(*w.values()) and all(
                        torch.isclose(v.sum(),v.new_tensor(1.)) for v in w.values()),"Invalid training weights")
                    print("Training-only test",step,valid.sum().item(),losses,flush=True)
                elif step==1 or step%50==0 or i+1==len(batches):
                    status("train",step,STEPS,loss=losses)
            if smoke:
                require(len(set(losses.values()))==2, "Identical variants")
                with TemporaryDirectory() as tmp:
                    check=Path(tmp)/"pilot.pt"
                    savepoint(models,opts,cfg,cache,1,2,check)
                    fresh,optim=initialize()
                    require(land_context.load_state(check,fresh,optim,cfg,cache)==(1,2),"Bad restore")
                    args=[batch[j][:1].float() for j in (0,1,2,4)]
                    a,b=[dense.predict({k:m.eval() for k,m in nets.items()},*args) for nets in (models,fresh)]
                    for k in ARMS:
                        torch.testing.assert_close(models[k].state_dict(),fresh[k].state_dict(),atol=0,rtol=0)
                        require(np.array_equal(a[k],b[k]),"Different forecast")
                return
            tmp=path.with_suffix(".tmp")
            savepoint(models,opts,cfg,cache,ep+1,step,tmp)
            tmp.replace(path)
    if not marker.exists():
        write(marker,dict(weights=checksum(path),plan=checksum(OUT/"plan.json")))
    return models


def audit(root,rows,dest):
    torch.set_num_threads(2)
    old,prior=checked(previous,previous.build,STEPS,PARENT)
    new,arms=checked(sys.modules[__name__],build,STEPS,checksum(OUT/"plan.json"))
    cache=dense.sealed(training("land"))[1]
    state=torch.load(OUT/"epoch.pt",map_location="cpu",weights_only=True)
    require(state["cache"]==cache and state["steps"]==STEPS,"Wrong features")
    def maps(tile):
        guard()
        return {CONTROL:old(tile)[CONTROL],**new(tile)}
    controls={CONTROL:prior[CONTROL],**arms}
    pairs=list(combinations(["tiles",*controls],2))
    report=compare_maps(OUT,root,rows,controls,maps,pairs)
    require(report["rows"][CONTROL]==parse(previous.OUT/"audit.json")["rows"][CONTROL] and
            len(report["effects"])==len(pairs)==6,"Changed reference")
    report.update(reference=REFERENCE,plan=checksum(OUT/"plan.json"),cache=cache,index=reg.OFFSET_INDEX)
    gallery(rows,new,ARMS,report,dest/"private-gallery.json")
    report["gallery"]=checksum(dest/"private-gallery.json")
    write(dest/"audit.json",report)


def main(task):
    torch.set_num_threads(dense.cache.THREADS)
    require(__debug__ and not torch.cuda.is_available() and task in ("prepare","run","check"),"Unknown action")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        rows=training("land")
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
        if task=="prepare":
            return
        root,val=validation("land",rows)
        require(set(map(key,rows)).isdisjoint(map(key,val)),"Tile overlap")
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
