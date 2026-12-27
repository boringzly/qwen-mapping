"""Matched local class-map refinements over the frozen, registered SAM and Qwen expert."""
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
from torch.nn import functional as F
from torch.utils.data import DataLoader

from qwen_rs.land_lines import ARMS, RADIUS, THIN_WEIGHT, HALO, LineDecoder, quadrant, narrow_regions, objective
from scripts import land_context as prior, land_registration as reg, land_sam_features as dense, land_trial
from scripts import centered_land_predict as centered, land_zone_audit as locations
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, training, validation, target, write
from scripts.night import checksum, parse, require

OUT = ROOT/"land-lines"
EPOCHS, STEPS, BATCH = reg.EPOCHS, reg.STEPS, reg.BATCH
ZONES = "50d3c5065a06ebc97bce9421d479c4a142568e3650e7d976b9677feef6a3acd7"
LR = .0005


def guard():
    prior.guard()
    require(not (OUT/"stop").exists(), "Paused")


def build(arm):
    return LineDecoder(arm)


def plan():
    config = prior.plan()
    require(EPOCHS==4 and BATCH==8 and STEPS==4552 and
            checksum(locations.OUT/"audit.json")==ZONES and
            parse(locations.OUT/"checked.json")["sha"]==ZONES, "Different spatial reference")
    files = ("scripts/land_lines.py","qwen_rs/land_lines.py","scripts/run_land_lines.sh",
             "scripts/land_zone_audit.py","scripts/land_context.py","scripts/land_detail.py",
             "scripts/land_trial.py","scripts/cpu_adam.py")
    return dict(config,arms=list(ARMS),design=["mean_rgb","native_rgb","native_rgb_thin_loss"],
                init="zero native residual",params=sum(p.numel() for p in build(ARMS[0]).parameters()),
                radius=RADIUS,thin=THIN_WEIGHT,halo=HALO,lr=LR,zones=ZONES,primary="line_thin - line_native",
                stride=1,loss="native weighted cross entropy",windows="quadrant (index+epoch) % 4",
                code={**config["code"],**{p:checksum(Path(p)) for p in files}})


def initialize():
    torch.manual_seed(reg.SEED)
    first = build(ARMS[0]).to(memory_format=torch.channels_last)
    models = {k:copy.deepcopy(first) for k in ARMS}
    for k,m in models.items():
        m.average = k==ARMS[0]
    return models,{k:torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=.01) for k,m in models.items()}


def status(stage,n,total,**extra):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                 train=DIGEST,val=SAT_SHA,**extra))
    print(stage,n,total,flush=True)


def windows(tensor,fields,trim=False):
    require(len(tensor)==len(fields),"Mismatched crop keys")
    return torch.cat([quadrant(tensor[j:j+1],int(f),trim) for j,f in enumerate(fields)],0)


def update(base,models,opts,batch,step,fields):
    x,z,q,ys,s = batch
    require(torch.equal(ys[:,0]==255,ys[:,2]==255),"Unmatched training support")
    with torch.no_grad():
        q,s = (v.float().contiguous(memory_format=torch.channels_last) for v in (q,s))
        frozen = windows(base(x,z.float(),q,s),fields)
        image = windows(x,fields)
        y = windows(ys[:,2],fields)
        zones = [windows(mask,fields,True) for mask in narrow_regions(y)]
        y = windows(y,fields,True)
    losses = {}
    for k,net in models.items():
        opt = opts[k]
        opt.param_groups[0]["lr"] = LR*min(1.,step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
        opt.zero_grad(set_to_none=True)
        logits = net(frozen,image)
        if step==1:
            ref = F.interpolate(frozen,scale_factor=2,mode="bilinear",align_corners=False)
            require(torch.equal(ref,logits),"Different starting map")
        loss = objective(windows(logits,fields,True),y,zones if k=="line_thin" else None)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses[k] = float(loss.detach())
    return losses


@torch.inference_mode()
def decode(base,nets,x,z,q,s):
    frozen = base(x,z,q,s)
    maps = {}
    for k,m in nets.items():
        logits = m(frozen,x)
        require(logits.shape==(1,11,512,512) and torch.isfinite(logits).all(),"Invalid native scores")
        maps[k] = logits[0].argmax(0).byte().numpy()
    return maps


class Forecast(prior.Forecast):
    def __call__(self,images):
        return decode(self.frozen,self.nets,*self.features(images))


def fixture(models,opts,state,base,batch):
    x,z,q,_,s = batch
    for m in models.values():
        require(m.head[1].weight.detach().abs().sum()>0 and m.project[1].weight.grad.abs().sum()>0,
                "No gradients")
        m.eval()
    require(not base.training and all(p.grad is None for p in base.parameters()),"Unfrozen control")
    sample = (x[:1],z[:1].float(),q[:1].float(),s[:1].float())
    reference = decode(base,models,*sample)
    with TemporaryDirectory() as tmp:
        p = Path(tmp)/"test.pt"
        torch.save(state,p)
        fresh,optim = initialize()
        require(prior.load_state(p,fresh,optim,state["plan"],state["cache"])==(1,2),"Load failure")
        for k in ARMS:
            torch.testing.assert_close(fresh[k].state_dict(),models[k].state_dict(),atol=0,rtol=0)
            fresh[k].eval()
        actual = decode(base,fresh,*sample)
        require(all(np.array_equal(actual[k],reference[k]) for k in ARMS),"Reload changed map")
    print("Verified training-only updates, zero residual, gradients, frozen parent and checkpoint",flush=True)


def train(rows,cfg,smoke=False):
    index = parse(reg.scan.OUT/"private-index.json")
    require(len(rows)==len(index)==9100 and set(map(key,rows))==set(index) and
            all(r["split"]=="train" for r in rows) and sum(v["accepted"] for v in index.values())==3177,
            "Unexpected training set")
    binding = dense.sealed(rows)[1]
    require(binding==parse(dense.OUT/"audit.json")["cache"],"Unexpected SAM features")
    models,opts = initialize()
    base = centered.load_model()
    path,marker = OUT/"epoch.pt",OUT/"inference.json"
    first = 0
    if marker.exists():
        require(not smoke and parse(marker)==dict(weights=checksum(path),plan=checksum(OUT/"plan.json")),
                "Changed frozen state")
    if path.exists():
        first,done = prior.load_state(path,models,opts,cfg,binding)
        require(not smoke and 1<=first<=EPOCHS and done==first*(STEPS//EPOCHS)
                and (not marker.exists() or first==EPOCHS),"Invalid restart")
    with serial_adam():
        for ep in range(first,EPOCHS):
            order = np.random.default_rng(reg.SEED+ep).permutation(len(rows))
            if smoke:
                order = np.array(sorted(order,key=lambda i:not index[key(rows[i])]["accepted"])[:2*BATCH])
            dataset = reg.Inputs(rows,order,index,cfg["center"])
            batches = DataLoader(dataset,batch_size=BATCH,num_workers=0 if smoke else 3)
            require(len(batches)==(2 if smoke else STEPS//EPOCHS),"Different step budget")
            for i,batch in enumerate(batches):
                guard()
                step = ep*len(batches)+i+1
                fields = (order[i*BATCH:(i+1)*BATCH]+ep)%4
                losses = update(base,models,opts,batch,step,fields)
                if smoke and step==1:
                    require(losses["line_average"]==losses["line_native"]<losses["line_thin"],
                            "Thin supervision inactive")
                if not smoke and (step==1 or step%50==0 or i+1==len(batches)):
                    status("train",step,STEPS,loss=losses)
            state = dict(plan=cfg,cache=binding,epoch=ep+1,steps=step,
                         models={k:m.state_dict() for k,m in models.items()},
                         opts={k:o.state_dict() for k,o in opts.items()})
            if smoke:
                fixture(models,opts,state,base,batch)
                return
            tmp = path.with_suffix(".tmp")
            torch.save(state,tmp)
            tmp.replace(path)
    if not marker.exists():
        write(marker,dict(weights=checksum(path),plan=checksum(OUT/"plan.json")))
    return models


def audit(root,rows,dest):
    torch.set_num_threads(2)
    original,ref = checked(reg,reg.build,STEPS,prior.PARENT)
    read,scores = checked(sys.modules[__name__],build,STEPS,checksum(OUT/"plan.json"))
    cache = dense.sealed(training("land"))[1]
    require(torch.load(OUT/"epoch.pt",map_location="cpu",weights_only=True)["cache"]==cache,"Cache drift")
    arms = ("to_center",*ARMS)
    bands = {k:np.zeros((3,11,11),np.int64) for k in arms}
    images = {key(r):r for r in rows}

    def maps(tile):
        guard()
        frozen = dict(read(tile),to_center=original(tile)["to_center"])
        y = target(root,images[tile])
        valid = y!=255
        group = locations.areas(y)[valid]*121+y[valid].astype(np.int64)*11
        for k,m in frozen.items():
            bands[k] += np.bincount(group+m[valid],minlength=363).reshape(3,11,11)
        return frozen

    report = compare_maps(OUT,root,rows,dict(scores,to_center=ref["to_center"]),maps,
                          list(combinations(("tiles",*arms),2)))
    known = parse(locations.OUT/"audit.json")["rows"]["to_center"]
    require(report["rows"]["to_center"]==parse(reg.OUT/"audit.json")["rows"]["to_center"] and
            all(known[k]["matrix"]==bands["to_center"][i].tolist() for i,k in enumerate(locations.ZONES)),
            "Changed baseline")
    require(all(m.sum(0).tolist()==report["rows"][k]["matrix"] for k,m in bands.items()),"Band mismatch")
    zones = {k:{z:m[i].tolist() for i,z in enumerate(locations.ZONES)} for k,m in bands.items()}
    report.update(reference=prior.REFERENCE,source=centered.WEIGHTS,offsets=reg.OFFSET_AUDIT,cache=cache,
                  plan=checksum(OUT/"plan.json"),zone_source=ZONES,zones=zones)
    gallery(rows,read,ARMS,report,dest/"private-gallery.json")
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
        root,val = validation("land",rows)
        require(set(map(key,rows)).isdisjoint(map(key,val)), "Tile overlap")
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
        if task=="run" and not (OUT/"audit.json").exists():
            if not (OUT/"status.json").exists() or parse(OUT/"status.json")["stage"]!="complete":
                nets = train(rows,cfg)
                land_trial.evaluate(nets,root,val,OUT,Forecast(nets,root),guard,status)
            audit(root,val,OUT)
        if task=="check":
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                audit(root,val,Path(tmp))
                for name in ("private-gallery.json","audit.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name), "Replay differs")
            print("Replayed",checksum(OUT/"audit.json"),flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
