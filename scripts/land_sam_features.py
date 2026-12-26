"""Matched dense SAM 3.1 feature ablations with a previous no-SAM control."""
import copy
import fcntl
from itertools import combinations
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from qwen_rs.sam_land import MODES, SamLandDecoder
from scripts import land_support as parent, land_fusion as fusion, land_detail as detail
from scripts import map_aligned as base, sam_land_cache as cache, land_trial
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, DATA, training, validation, key, rgb, write
from scripts.night import checksum, parse, require

OUT = ROOT/"land-sam-features-v4"
ARMS = MODES
BATCH,EPOCHS,SEED,STEPS,LR = parent.BATCH,parent.EPOCHS,parent.SEED,parent.STEPS,parent.LR
CACHE = "8f48f7c2797e0772d0cb8e55eab57e10c5c821b3860277aa535daa634634a27f"
REFERENCE = "5aa8a96f59c443af23a05729a447fb0ad0cf9794a580d50cdd565375eb963ab9"
PARENT_PLAN = "5a5779922e14d0b7a3890cd0a1b151ac26a3e4ffe31001856de93b3676cff01c"


def guard():
    parent.guard()
    cache.guard()
    require(not (OUT/"stop").exists(),"Paused")


def build(mode):
    return SamLandDecoder(parent.parent.Pyramid(),mode)


def plan():
    require(checksum(parent.OUT/"audit.json")==REFERENCE and
            checksum(parent.OUT/"plan.json")==PARENT_PLAN and
            checksum(cache.OUT/"plan.json")==CACHE and parse(cache.OUT/"plan.json")==cache.spec(),
            "Changed comparison or SAM 3.1 protocol")
    cfg = parent.plan()
    require(cfg==parse(parent.OUT/"plan.json") and cache.THREADS==cfg["threads"],"Changed training budget")
    code = {p:checksum(Path(p)) for p in ("qwen_rs/sam_land.py","scripts/land_trial.py",
                                          "scripts/land_sam_features.py","scripts/sam_land_cache.py")}
    return dict(cfg,arms=list(ARMS),reference=REFERENCE,sam=CACHE,init="edge",loss="both",
                params=sum(p.numel() for p in build(ARMS[0]).parameters()),code={**cfg["code"],**code})


def sealed(rows):
    path = cache.OUT/"index.json"
    stamp = dict(plan=CACHE,n=9100,index=checksum(path))
    require(parse(cache.OUT/"checked.json")==stamp,"Incomplete SAM cache")
    index = parse(path)
    require(len(rows)==len(index)==9100 and {key(r) for r in rows}==set(index) and
            all(v["key"]==k and v["plan"]==CACHE for k,v in index.items()),"Wrong SAM training set")
    return index,stamp


class Inputs(fusion.Pairs):
    def __init__(self,rows,index,order,features):
        super().__init__(rows,index,order)
        self.sam_features = features

    def __getitem__(self,j):
        r = self.rows[int(self.ids[j])]
        return (*super().__getitem__(j),cache.load(r,self.sam_features[key(r)]))


def status(stage,n,total,**extra):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                  train=DIGEST,val=SAT_SHA,**extra))
    print(stage,n,total,flush=True)


def initialize():
    torch.manual_seed(SEED)
    backbone = parent.source.load_model().train().requires_grad_(True)
    first = SamLandDecoder(backbone,ARMS[0]).to(memory_format=torch.channels_last)
    nets = {k:copy.deepcopy(first) for k in ARMS}
    for mode,net in nets.items():
        net.sam.mode = mode
    opts = {k:torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=.01) for k,m in nets.items()}
    return nets,opts


def update(nets,opts,batch,step):
    x,z,q,y,s = batch
    s = s.float().contiguous(memory_format=torch.channels_last)
    h = detail.histogram(y)
    q = q.float().contiguous(memory_format=torch.channels_last)
    z = z.float()
    losses = {}
    for k,net in nets.items():
        opt = opts[k]
        opt.param_groups[0]["lr"] = LR*min(1.,step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
        opt.zero_grad(set_to_none=True)
        loss = parent.objective(net(x,z,q,s),h,"both")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses[k] = float(loss.detach())
    return losses


def train(rows,cfg):
    require(len(rows)==9100 and all(r["split"]=="train" for r in rows),"Expected only training tiles")
    path = OUT/"epoch.pt"
    marker = OUT/"inference.json"
    nets,opts = initialize()
    index = fusion.index(rows)
    features,binding = sealed(rows)
    first = 0
    if marker.exists():
        require(parse(marker)==dict(weights=checksum(path),plan=checksum(OUT/"plan.json")),"Frozen weights changed")
    if path.exists():
        state = torch.load(path,map_location="cpu",weights_only=True)
        first = state["epoch"]
        require(state["plan"]==cfg and state["cache"]==binding and 1<=first<=EPOCHS and (not marker.exists() or first==EPOCHS),
                "Wrong checkpoint")
        for k in ARMS:
            nets[k].load_state_dict(state["models"][k],strict=True)
            opts[k].load_state_dict(state["opts"][k])
    with serial_adam():
        for ep in range(first,EPOCHS):
            order = np.random.default_rng(SEED+ep).permutation(len(rows))
            ds = Inputs(rows,index,order,features)
            batches = DataLoader(ds,batch_size=BATCH,num_workers=3,prefetch_factor=2)
            require(len(batches)*EPOCHS==STEPS,"Wrong schedule")
            for i,batch in enumerate(batches):
                guard()
                step = ep*len(batches)+i+1
                losses = update(nets,opts,batch,step)
                if step==1 or step%50==0 or i+1==len(batches):
                    status("train",step,STEPS,loss=losses)
            tmp = OUT/"epoch.tmp"
            torch.save(dict(plan=cfg,cache=binding,epoch=ep+1,models={k:m.state_dict() for k,m in nets.items()},
                       opts={k:o.state_dict() for k,o in opts.items()}),tmp)
            tmp.replace(path)
    if not marker.exists():
        write(marker,dict(weights=checksum(path),plan=checksum(OUT/"plan.json")))
    return nets


class Forecast:
    """Only reads RGB and the frozen encoders. Validation features never enter the cache."""
    def __init__(self,nets,root):
        self.nets,self.root = nets,root
        self.models = None

    @torch.inference_mode()
    def features(self,images):
        if self.models is None:
            # Threaded trig kernels can crash in the positional table constructor
            # after CPU AdamW. Keep all actual feature encoding at eight threads.
            threads = torch.get_num_threads()
            try:
                torch.set_num_threads(1)
                sam = cache.Sam31()
            finally:
                torch.set_num_threads(threads)
            self.models = sam,base.encoder(),fusion.visual.encoder()
        sam,vae,vision = self.models
        image = rgb(self.root,dict(images=images))
        require(len(image)==1,"Expected one RGB image")
        s = torch.from_numpy(cache.encode(sam,image[0]))[None].float().contiguous(memory_format=torch.channels_last)
        x = torch.from_numpy(image[0])[None].permute(0,3,1,2).float()/127.5-1
        q = torch.from_numpy(fusion.visual.encode(vision,x))[None].float().contiguous(memory_format=torch.channels_last)
        z = base.encode(vae,x).half().float()
        return x,z,q,s

    def __call__(self,images):
        return predict(self.nets,*self.features(images))


@torch.inference_mode()
def predict(nets,x,z,q,s):
    out = {}
    for k,net in nets.items():
        logits = net(x,z,q,s)
        require(logits.shape==(1,11,256,256) and torch.isfinite(logits).all(),"Bad feature decoder output")
        out[k] = F.interpolate(logits,(512,512),mode="bilinear",align_corners=False)[0].argmax(0).byte().numpy()
    return out


def audit(root,rows,train_rows):
    torch.set_num_threads(2)
    _,binding = sealed(train_rows)
    state = torch.load(OUT/"epoch.pt",map_location="cpu",weights_only=True)
    require(state["cache"]==binding,"Changed training index")
    read,prior = checked(parent,lambda _:parent.parent.Pyramid(),parent.STEPS,PARENT_PLAN)
    new,arms = checked(sys.modules[__name__],build,STEPS,checksum(OUT/"plan.json"))
    controls = dict(both=prior["both"],**arms)
    def maps(tile):
        guard()
        return dict(both=read(tile)["both"],**new(tile))
    summary = compare_maps(OUT,root,rows,controls,maps,list(combinations(["tiles",*controls],2)))
    require(summary["rows"]["both"]==parse(parent.OUT/"audit.json")["rows"]["both"],"Changed control")
    summary.update(reference=REFERENCE,cache=binding,plan=checksum(OUT/"plan.json"))
    gallery(rows,new,ARMS,summary,OUT/"private-gallery.json")
    summary["gallery"] = checksum(OUT/"private-gallery.json")
    write(OUT/"audit.json",summary)
    print("Verified",checksum(OUT/"audit.json"),flush=True)


def smoke(rows):
    # Use the first two complete training batches, even while the rest are encoding.
    ids = np.arange(2*BATCH)
    features = {}
    for i in ids:
        path = cache.artifact(rows[i])
        record = parse(path.with_suffix(".json"))
        require(record["plan"]==CACHE and record["key"]==path.stem,"Unexpected smoke inputs")
        features[path.stem] = record
    batches = DataLoader(Inputs(rows,fusion.index(rows),ids,features),batch_size=BATCH,num_workers=0)
    nets,opts = initialize()
    with serial_adam():
        for step,batch in enumerate(batches,1):
            print("Training fixture",step,update(nets,opts,batch,step),flush=True)
    for mode,net in nets.items():
        net.eval()
        require(net.sam.project[-1].weight.detach().abs().sum()>0 and
                all(float(s["step"])==2 for s in opts[mode].state.values()),"Missing update")
    x,z,q,_,s = batch
    forecast = Forecast(nets,DATA)
    # The original BF16 VAE used pairs in training and single images in validation.
    # Require exact equality within each protocol, including the raw SAM and Qwen grids.
    with torch.inference_mode():
        for i in range(2):
            xx,zz,qq,ss = forecast.features(rows[BATCH+i]["images"])
            for name,fresh,saved in (("RGB",xx,x),("Qwen",qq,q),("SAM",ss,s)):
                require(torch.equal(fresh,saved[i:i+1].float()),"Different "+name+" features")
            cached = predict(nets,x[i:i+1].contiguous(memory_format=torch.channels_last),zz,
                             q[i:i+1].float().contiguous(memory_format=torch.channels_last),
                             s[i:i+1].float().contiguous(memory_format=torch.channels_last))
            direct = predict(nets,xx,zz,qq,ss)
            require(set(direct)==set(ARMS) and all(np.array_equal(direct[k],cached[k]) for k in ARMS),
                    "Inconsistent single-image inference")
            print("Single-image replay",i,"VAE pair vs single max",float((zz-z[i:i+1]).abs().max()),flush=True)
        pair = base.encode(forecast.models[1],base.images(DATA,rows[BATCH:BATCH+2])).half().float()
        require(torch.equal(pair,z[:2].float()),"Different training VAE pair")
    print("Passed training-only smoke",flush=True)


def main(task):
    torch.set_num_threads(cache.THREADS)
    require(__debug__ and task in ("prepare","smoke","run"),"Unexpected task")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        rows = training("land")
        root,val = validation("land",rows)
        cfg = plan()
        path = OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Plan drift")
        print("Plan",checksum(path),cfg["params"],flush=True)
        if task=="smoke":
            smoke(rows)
            write(OUT/"smoke.json",dict(plan=checksum(path),n=2*BATCH))
        if task=="run":
            require(parse(OUT/"smoke.json")==dict(plan=checksum(path),n=2*BATCH),"Run training-only smoke first")
            final = OUT/"audit.json"
            if final.exists():
                require(parse(final)["scores"]==checksum(OUT/"scores.json"),"Changed results")
                return
            if not (OUT/"status.json").exists() or parse(OUT/"status.json")["stage"]!="complete":
                nets = train(rows,cfg)
                land_trial.evaluate(nets,root,val,OUT,Forecast(nets,root),guard,status)
            audit(root,val,rows)


if __name__=="__main__":
    main(sys.argv[1])
