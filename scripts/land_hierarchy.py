"""Separate extra training, coarse supervision and fine-class supervision on the same tiles."""
from contextlib import redirect_stdout
import copy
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

from qwen_rs.land_hierarchy import ARMS, AUX, Hierarchy, auxiliary
from scripts import land_children as labels, land_context as base, land_registration as reg
from scripts import land_sam_features as dense, land_trial, centered_land_predict as centered
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, training, validation, write
from scripts.night import checksum, parse, require


OUT = ROOT/"land-hierarchy"
CHILDREN = "ae2361afdef0143a931ca95bc0db18af27e865523355f69a8f086c8add219143"
PARENT,REFERENCE = base.PARENT,base.REFERENCE
BATCH,EPOCHS,STEPS = reg.BATCH,reg.EPOCHS,reg.STEPS
LR = .0001


def guard():
    labels.guard()
    base.guard()
    require(not (OUT/"stop").exists(),"Paused")


def build(arm):
    require(arm in ARMS,"Unknown decoder")
    return Hierarchy(centered.load_model().train().requires_grad_(True)).to(memory_format=torch.channels_last)


def plan():
    cfg = reg.plan()
    require(cfg==parse(reg.OUT/"plan.json") and checksum(reg.OUT/"plan.json")==PARENT and
            checksum(reg.OUT/"audit.json")==REFERENCE and checksum(reg.OUT/"epoch.pt")==centered.WEIGHTS,
            "Changed segmentation checkpoint")
    reference = parse(labels.OUT/"audit.json")
    require(checksum(labels.OUT/"audit.json")==CHILDREN and
            checksum(labels.OUT/"verified.sha256")=="0055f82b4c5af25012ad3e34122ff03ddf1b53a87f5a6b10627906733682ad77"
            and parse(labels.OUT/"plan.json")==labels.plan() and reference["plan"]==checksum(labels.OUT/"plan.json")
            and checksum(labels.OUT/"private-index.json")==reference["index"]
            and reference["n"]==9100 and reference["train"]==DIGEST,"Unverified label cache")
    files = ("scripts/land_hierarchy.py","scripts/run_land_hierarchy.sh","qwen_rs/land_hierarchy.py",
             "scripts/land_context.py","scripts/centered_land_predict.py","scripts/land_children.py",
             "qwen_rs/landcover.py","qwen_rs/land_offsets.py")
    return dict(cfg,arms=list(ARMS),parent=PARENT,reference=REFERENCE,source=centered.WEIGHTS,children=CHILDREN,
                seed=reg.SEED+EPOCHS,lr=LR,init="to_center",branch="dual",aux=AUX,aux_stride=4,
                primary="hier_fine - hier_broad",loss="both plus training-only parent or child CE",
                params=sum(p.numel() for p in build(ARMS[0]).parameters()),
                code={**cfg["code"],**{f:checksum(Path(f)) for f in files}})


class Inputs(reg.Inputs):
    def __init__(self,rows,order,index,center,children):
        super().__init__(rows,order,index,center)
        self.children = children

    def __getitem__(self,j):
        x,z,q,ys,s = super().__getitem__(j)
        row = self.rows[int(self.ids[j])]
        fine = labels.load(row,self.children)
        child = reg.labels(fine,self.index[key(row)],self.center)[2]
        labels.validate(child,ys[2])
        return x,z,q,ys[2],s,child


def initialize():
    torch.manual_seed(reg.SEED+EPOCHS)
    first = build(ARMS[0])
    nets = {k:copy.deepcopy(first) for k in ARMS}
    opts = {k:torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=.01) for k,m in nets.items()}
    return nets,opts


def status(stage,n,total,**kw):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                 train=DIGEST,val=SAT_SHA,**kw))
    print(stage,n,total,flush=True)


def check_pilot(nets,state,sample):
    for k,m in nets.items():
        require((m.aux.weight.grad.abs().sum().item()>0)==(k!="hier_resume") and
                m.decoder.sam.project[-1].weight.grad.abs().sum()>0,"Wrong gradient path")
        m.eval()
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"test.pt"
        torch.save(state,path)
        fresh,opts = initialize()
        require(base.load_state(path,fresh,opts,state["plan"],state["cache"])==(1,2),"Restore failure")
        for k in nets:
            torch.testing.assert_close(nets[k].state_dict(),fresh[k].state_dict(),rtol=0,atol=0)
            fresh[k].eval()
        with torch.no_grad():
            a,b = [dense.predict(ms,*sample) for ms in (nets,fresh)]
        require(all(np.array_equal(a[k],b[k]) for k in ARMS),"Reload changed model")
    print("Training crops, parent equality, gradients and reload verified",flush=True)


def train(rows,cfg,smoke=False):
    index = parse(reg.scan.OUT/"private-index.json")
    children = parse(labels.OUT/"private-index.json")
    binding = dense.sealed(rows)[1]
    require(len(rows)==len(index)==9100 and set(map(key,rows))==set(index)==set(children)
            and binding==parse(dense.OUT/"audit.json")["cache"] and all(r["split"]=="train" for r in rows),
            "Unaligned training cohort")
    nets,opts = initialize()
    path,marker = OUT/"epoch.pt",OUT/"inference.json"
    first = 0
    if marker.exists():
        require(not smoke and parse(marker)==dict(weights=checksum(path),plan=checksum(OUT/"plan.json")),
                "Changed inference model")
    if path.exists():
        first,done = base.load_state(path,nets,opts,cfg,binding)
        require(not smoke and 1<=first<=EPOCHS and done==first*(STEPS//EPOCHS)
                and (first==EPOCHS or not marker.exists()),"Different step count")
    with serial_adam():
        for ep in range(first,EPOCHS):
            order = np.random.default_rng(cfg["seed"]+ep).permutation(len(rows))
            if smoke:
                order = np.array([i for yes in (True,False)
                                  for i in [i for i in order if index[key(rows[i])]["accepted"]==yes][:BATCH]])
            ds = Inputs(rows,order,index,cfg["center"],children)
            loader = DataLoader(ds,batch_size=BATCH,num_workers=0 if smoke else 3)
            require(len(loader)==(2 if smoke else STEPS//EPOCHS),"Wrong number of batches")
            for i,(x,z,q,y,s,child) in enumerate(loader):
                guard()
                step = ep*len(loader)+i+1
                q,s = (v.float().contiguous(memory_format=torch.channels_last) for v in (q,s))
                z = z.float()
                h = dense.detail.histogram(y)
                if smoke:
                    sample = tuple(u[:1] for u in (x,z,q,s))
                    if i==0:
                        with torch.no_grad():
                            expected = centered.load_model()(*sample)
                            for m in nets.values():
                                torch.testing.assert_close(m.eval()(*sample),expected,rtol=0,atol=0)
                                m.train()
                losses,main = {},[]
                for k,m in nets.items():
                    opt = opts[k]
                    opt.param_groups[0]["lr"] = LR*min(1.,step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
                    opt.zero_grad(set_to_none=True)
                    scores,aux = m(x,z,q,s)
                    orig = dense.parent.objective(scores,h,"both")
                    main.append(float(orig.detach()))
                    obj = orig+auxiliary(k,aux,y,child)
                    obj.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    losses[k] = float(obj.detach())
                if step==1:
                    require(len(set(main))==1 and losses[ARMS[0]]<losses[ARMS[1]]<losses[ARMS[2]],
                            "Different initial scores or missing child classes")
                if not smoke and (step==1 or step%50==0 or i+1==len(loader)):
                    status("train",step,STEPS,loss=losses)
            state = dict(plan=cfg,cache=binding,epoch=ep+1,steps=step,
                         models={k:m.state_dict() for k,m in nets.items()},
                         opts={k:o.state_dict() for k,o in opts.items()})
            if smoke:
                check_pilot(nets,state,sample)
                return
            tmp = path.with_suffix(".tmp")
            torch.save(state,tmp)
            tmp.replace(path)
    if not marker.exists():
        write(marker,dict(plan=checksum(OUT/"plan.json"),weights=checksum(path)))
    return nets


def audit(root,rows,dest):
    torch.set_num_threads(2)
    old,prior = checked(reg,reg.build,STEPS,PARENT)
    new,arms = checked(sys.modules[__name__],build,STEPS,checksum(OUT/"plan.json"))
    cache = dense.sealed(training("land"))[1]
    require(torch.load(OUT/"epoch.pt",map_location="cpu",weights_only=True)["cache"] == cache,
            "Changed feature cache")

    def maps(tile):
        guard()
        return dict(new(tile),to_center=old(tile)["to_center"])

    pairs = list(combinations(["tiles","to_center",*ARMS],2))
    report = compare_maps(OUT,root,rows,{"to_center":prior["to_center"],**arms},maps,pairs)
    require(report["rows"]["to_center"] == parse(reg.OUT/"audit.json")["rows"]["to_center"]
            and len(report["effects"]) == len(pairs) == 10, "Changed control")
    report.update(reference=REFERENCE, children=CHILDREN, offsets=reg.OFFSET_AUDIT, cache=cache,
                  plan=checksum(OUT/"plan.json"))
    gallery(rows,new,ARMS,report,dest/"private-gallery.json")
    report["gallery"] = checksum(dest/"private-gallery.json")
    write(dest/"audit.json",report)


def main(task):
    torch.set_num_threads(dense.cache.THREADS)
    require(__debug__ and task in ("prepare","run","check") and not torch.cuda.is_available(),"CPU only")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        rows = training("land")
        cfg,path = plan(),OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg, "Changed plan")
        print("Plan",checksum(path),cfg["params"],flush=True)
        fixture = dict(plan=checksum(path), n=2*BATCH)
        if task=="prepare" and not (OUT/"smoke.json").exists():
            train(rows,cfg,smoke=True)
            write(OUT/"smoke.json",fixture)
        require(parse(OUT/"smoke.json")==fixture, "Missing training-only smoke")
        if task=="prepare":
            return
        root,val = validation("land",rows)
        require(set(map(key,rows)).isdisjoint(map(key,val)), "Tile overlap")
        if task=="run" and not (OUT/"audit.json").exists():
            if not (OUT/"status.json").exists() or parse(OUT/"status.json")["stage"]!="complete":
                nets = train(rows,cfg)
                land_trial.evaluate(nets,root,val,OUT,dense.Forecast(nets,root),guard,status)
            audit(root,val,OUT)
        if task=="check":
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                audit(root,val,Path(tmp))
                for name in ("private-gallery.json","audit.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name), "Replay differs")
            print("Replayed",checksum(OUT/"audit.json"),flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
