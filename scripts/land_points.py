"""Matched pixel refinement on a frozen Qwen + FLUX.2 + SAM 3.1 land expert."""
from contextlib import redirect_stdout
import fcntl
from io import StringIO
from itertools import combinations
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from qwen_rs import land_points as points
from scripts import land_sam_features as dense, sam_land_predict as source, land_trial
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, training, validation, key, write
from scripts.night import checksum, parse, require


OUT = ROOT/"land-points"
ARMS = points.MODES
BATCH,EPOCHS,SEED,LR = 8,4,1237,.001
STEPS = math.ceil(9100/BATCH)*EPOCHS
PREDICTIONS = "45d473f7ecd435d00c59986d21429c801082f554215002c8e24dd15d9cef9c00"


def guard():
    dense.guard()
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    require(checksum(dense.OUT/"audit.json")==source.AUDIT and
            checksum(dense.OUT/"plan.json")==source.PLAN and parse(dense.OUT/"plan.json")==dense.plan()
            and checksum(dense.OUT/"epoch.pt")==source.WEIGHTS
            and checksum(dense.OUT/"predictions.json")==PREDICTIONS,"Changed SAM reference")
    code = {p:checksum(Path(p)) for p in ("qwen_rs/land_points.py","scripts/land_points.py",
                "scripts/sam_land_predict.py","scripts/land_sam_features.py","scripts/land_trial.py")}
    return dict(arms=list(ARMS),train=DIGEST,val=SAT_SHA,reference=source.AUDIT,weights=source.WEIGHTS,
                predictions=PREDICTIONS,cache=parse(dense.OUT/"audit.json")["cache"],seed=SEED,
                epochs=EPOCHS,batch=BATCH,steps=STEPS,lr=LR,warmup=100,points=points.POINTS,
                threads=dense.cache.THREADS,params=sum(p.numel() for p in points.PointHead(ARMS[0]).parameters()),
                stride=1,loss="weighted CE",frozen="dual",code=code)


def status(stage,n,total,**extra):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                  train=DIGEST,val=SAT_SHA,**extra))
    print(stage,n,total,flush=True)


def batches(rows,epoch,smoke=False):
    require(len(rows)==9100 and all(r["split"]=="train" for r in rows),"Use training data only")
    index,binding=dense.sealed(rows)
    require(binding==parse(dense.OUT/"audit.json")["cache"],"Changed SAM inputs")
    ids=np.random.default_rng(SEED+epoch).permutation(len(rows))
    ds=dense.Inputs(rows,dense.fusion.index(rows),ids[:2*BATCH] if smoke else ids,index)
    return DataLoader(ds,batch_size=BATCH,num_workers=0 if smoke else 2)


def init():
    torch.manual_seed(SEED)
    backbone=source.load_model()
    nets={k:points.PointHead(k) for k in ARMS}
    for model in nets.values():
        model.load_state_dict(nets[ARMS[0]].state_dict())
    opts={k:torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=.01) for k,m in nets.items()}
    return backbone,nets,opts


@torch.no_grad()
def inputs(backbone,batch):
    x,z,q,_,s=batch
    q,s=(v.float().contiguous(memory_format=torch.channels_last) for v in (q,s))
    logits=backbone(x,z.float(),q,s)
    require(not backbone.training and not logits.requires_grad and torch.isfinite(logits).all(),
            "Invalid frozen maps")
    return points.grids(logits,x)


def update(backbone,nets,opts,batch,step):
    g = inputs(backbone,batch)
    y = batch[3].flatten(1)
    # The point indices depend only on source confidence and the optimizer step.
    uniform,hard=points.sample_indices(g[0],torch.Generator().manual_seed(SEED*100000+step))
    regular=points.features(g,uniform)
    losses={}
    for name,net in nets.items():
        opt=opts[name]
        opt.param_groups[0]["lr"]=LR*min(1.,step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
        opt.zero_grad(set_to_none=True)
        ids=hard if name=="uncertain_rgb" else uniform
        f=points.features(g,hard) if name=="uncertain_rgb" else regular
        value=points.objective(net(f),y.gather(1,ids))
        require(torch.isfinite(value),"Nonfinite point loss")
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses[name]=float(value.detach())
    return losses


def smoke(rows):
    backbone,nets,opts=init()
    require(not any(p.requires_grad for p in backbone.parameters()),"Backbone must stay frozen")
    with serial_adam():
        for step,batch in enumerate(batches(rows,0,True),1):
            g=tuple(x[:1] for x in inputs(backbone,batch))
            if step==1:
                reference=g[0][0].argmax(0).numpy()
                require(all(np.array_equal(z,reference) for z in points.classify(nets,g).values()),
                        "Incorrect initial interpolation")
            print("Training sample",step,update(backbone,nets,opts,batch,step),flush=True)
    require(step==2 and all(net.net[-1].weight.count_nonzero()>0 for net in nets.values())
            and not any(p.grad is not None for p in backbone.parameters()),"Incorrect point updates")


def train(rows,cfg):
    backbone,nets,opts=init()
    path=OUT/"epoch.pt"
    marker=OUT/"inference.json"
    if marker.exists():
        require(parse(marker)==dict(weights=checksum(path),plan=checksum(OUT/"plan.json")),"Changed freeze")
    first=0
    if path.exists():
        state=torch.load(path,map_location="cpu",weights_only=True)
        first=state["epoch"]
        require(state["plan"]==cfg and 1<=first<=EPOCHS and (not marker.exists() or first==EPOCHS),
                "Changed point checkpoint")
        for k,m in nets.items():
            m.load_state_dict(state["models"][k],strict=True)
            opts[k].load_state_dict(state["opts"][k])
    with serial_adam():
        for ep in range(first,EPOCHS):
            loader=batches(rows,ep)
            require(len(loader)*EPOCHS==STEPS,"Changed training steps")
            for i,batch in enumerate(loader):
                guard()
                step=ep*len(loader)+i+1
                values=update(backbone,nets,opts,batch,step)
                if step==1 or step%50==0 or i+1==len(loader):
                    status("train",step,STEPS,loss=values)
            tmp=path.with_suffix(".tmp")
            torch.save(dict(plan=cfg,epoch=ep+1,models={k:m.state_dict() for k,m in nets.items()},
                            opts={k:o.state_dict() for k,o in opts.items()}),tmp)
            tmp.replace(path)
    if not marker.exists():
        write(marker,dict(weights=checksum(path),plan=checksum(OUT/"plan.json")))
    return backbone,nets


class Forecast:
    def __init__(self,backbone,nets,root):
        self.backbone,self.nets=backbone,nets
        self.encoder=dense.Forecast({"dual":backbone},root)
        self.index=parse(dense.OUT/"predictions.json")

    @torch.inference_mode()
    def __call__(self,images):
        x,z,q,s=self.encoder.features(images)
        g=points.grids(self.backbone(x,z,q,s),x)
        tile=key(dict(images=images))
        path=dense.OUT/"dual"/(tile+".png")
        require(checksum(path)==self.index["dual"+tile],"Changed baseline map")
        with Image.open(path) as predicted:
            require(np.array_equal(np.array(predicted),g[0][0].argmax(0).numpy()),
                    "Frozen baseline not reproduced")
        return points.classify(self.nets,g)


def audit(root,rows,dest):
    torch.set_num_threads(2)
    old,prior=checked(dense,dense.build,dense.STEPS,source.PLAN)
    new,arms=checked(sys.modules[__name__],points.PointHead,STEPS,checksum(OUT/"plan.json"))
    def maps(tile):
        guard()
        return dict(dual=old(tile)["dual"],**new(tile))
    controls=dict(dual=prior["dual"],**arms)
    pairs=list(combinations(["tiles",*controls],2))
    report=compare_maps(OUT,root,rows,controls,maps,pairs)
    require(report["rows"]["dual"]==parse(dense.OUT/"audit.json")["rows"]["dual"] and
            len(report["effects"])==len(pairs),"Changed comparison")
    report.update(reference=source.AUDIT,plan=checksum(OUT/"plan.json"))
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
            smoke(rows)
            write(OUT/"smoke.json",fixture)
        require(parse(OUT/"smoke.json")==fixture,"Missing training-only smoke")
        if task=="run" and not (OUT/"audit.json").exists():
            if not (OUT/"status.json").exists() or parse(OUT/"status.json")["stage"]!="complete":
                model,nets=train(rows,cfg)
                land_trial.evaluate(nets,root,val,OUT,Forecast(model,nets,root),guard,status)
            audit(root,val,OUT)
        if task=="check":
            with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
                audit(root,val,Path(tmp))
                for name in ("private-gallery.json","audit.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name),"Different replay")
            print("Replayed",checksum(OUT/"audit.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
