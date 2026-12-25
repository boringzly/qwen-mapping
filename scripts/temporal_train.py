"""Prepare and train a matched three-arm CPU study on the existing change training split."""
from collections import Counter
import copy
import fcntl
import math
from pathlib import Path
import random
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from qwen_rs.change_expert import packed_pair
from qwen_rs.specialist import objective
from qwen_rs.temporal_fusion import ARMS, TemporalFusion
from scripts import change_expert as base, change_vision as vision
from scripts.cpu_adam import serial_adam
from scripts.map_data import ROOT, CD_SHA, DATA, DIGEST, key, rgb, target, training, validation, write
from scripts.night import checksum, parse, require

OUT = ROOT/"cd-fusion"
QPLAN = "d5e48b0328c4556c21b038b83876e122b98b11883baeb050ac5395d175d65458"
SEED,BATCH,EPOCHS,TOTAL = base.SEED,base.BATCH,base.EPOCHS,base.TOTAL


def guard():
    require(not torch.cuda.is_available(),"Expected offline CPU image")
    require(not any((d/"stop").exists() for d in (ROOT,OUT,base.cache.OUT,vision.OUT)), "Paused")
    require(shutil.disk_usage(ROOT).free>150*1024**3,"Low disk")


def protocol():
    require(checksum(vision.OUT/"plan.json")==QPLAN and parse(vision.OUT/"plan.json")==vision.spec()
            and checksum(base.cache.OUT/"plan.json")==base.CACHE and
            parse(base.cache.OUT/"plan.json")==base.cache.protocol(), "Cache protocol drift")
    params = [sum(p.numel() for p in TemporalFusion(k).parameters()) for k in ARMS]
    require(len(set(params))==1,"Unequal model size")
    return dict(vision=QPLAN,vae=base.CACHE,train=DIGEST,validation=CD_SHA,seed=SEED,arms=list(ARMS),
                batch=BATCH,epochs=EPOCHS,total=TOTAL,params=params[0],threads=8,adam_threads=1,
                threshold=.5,torch=str(torch.__version__),code={n:checksum(Path(n)) for n in (
                    "scripts/temporal_train.py","qwen_rs/temporal_fusion.py","scripts/cpu_adam.py",
                    "scripts/change_expert.py","scripts/change_encoding.py","scripts/change_vision.py",
                    "scripts/map_data.py","qwen_rs/change_expert.py","qwen_rs/specialist.py")})


def checked(rows):
    idx,vae_sha = base.checked_index(rows)
    p = vision.OUT/"index.json"
    sha = checksum(p)
    require(parse(vision.OUT/"checked.json")==dict(n=13200,plan=QPLAN,sha=sha),"Incomplete vision cache")
    v = parse(p)
    require(set(v)==set(idx) and len(v)==13200,"Different training keys")
    return (idx,v),dict(plan=checksum(OUT/"plan.json"),vision=sha,vae=vae_sha)


def crop_origin(y,rng):
    """Match change_expert.crop on its original eight-pixel grid, including its RNG order."""
    h,w = y.shape
    require(w==h and w in (512,1024),"Unexpected training size")
    i,j = rng.randint(0,(h-512)//8),rng.randint(0,(w-512)//8)
    if h>512 and y.any() and rng.random()<.65:
        a,b = divmod(int(rng.choice(np.flatnonzero(y))),w)
        i = min((h-512)//8,max(0,(a-rng.randint(40,472))//8))
        j = min((w-512)//8,max(0,(b-rng.randint(40,472))//8))
    return i,j


def vision_crop(v,i,j):
    """An odd origin is a half-cell at stride 16. Interpolate once, then store fp16."""
    if v.ndim!=4 or v.shape[0]!=2 or v.dtype!=np.float16 or min(i,j)<0:
        raise ValueError("Invalid paired feature grid")
    y,x = i//2,j//2
    dy,dx = i%2,j%2
    a = v[:,:,y:y+32+dy,x:x+32+dx]
    require(a.shape[2:]==(32+dy,32+dx),"Crop outside image")
    if dy or dx:
        a = a.astype(np.float32)
        if dy:
            a = (a[:,:,1:]+a[:,:,:-1])*.5
        if dx:
            a = (a[:,:,:,1:]+a[:,:,:,:-1])*.5
    return a.astype(np.float16,copy=True)


class Pairs(Dataset):
    def __init__(self,rows,index,epoch):
        require(all(r["split"]=="train" and r["dataset"]=="cd" and r["task"]=="change" for r in rows)
                and 0<=epoch<EPOCHS,"Training pairs only")
        self.rows,self.index,self.epoch = rows,index,epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,idx):
        row = self.rows[idx]
        k = key(row)
        z = base.cache.load(row,self.index[0][k])
        v = vision.load(row,self.index[1][k])
        x = np.stack(rgb(DATA,row))
        y = target(DATA,row)
        require(x.shape==(2,*y.shape,3),"Unmatched RGB dates")
        i,j = crop_origin(y,random.Random(SEED+1000003*self.epoch+idx))
        r,c = slice(i*8,i*8+512),slice(j*8,j*8+512)
        return x[:,r,c].copy(),z[:,:,i:i+64,j:j+64].copy(),y[r,c].copy(),vision_crop(v,i,j)


def initialize():
    torch.manual_seed(SEED)
    nets = {k:TemporalFusion(k).to(memory_format=torch.channels_last) for k in ARMS}
    for k in ARMS[1:]:
        nets[k].load_state_dict(nets[ARMS[0]].state_dict(),strict=True)
    opts = {k:torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01) for k,m in nets.items()}
    return nets,opts


def inputs(images,z,v):
    require(v.shape==(len(images),2,2048,images.shape[2]//16,images.shape[3]//16)
            and torch.isfinite(v).all(),"Unaligned or nonfinite Qwen features")
    q = v.flatten(0,1).float().contiguous(memory_format=torch.channels_last)
    plain,full = packed_pair(images),packed_pair(images,z)
    return {k:(plain if k=="qwen" else full,q) for k in ARMS}


def update(nets,opts,batch,step):
    images,z,y,v = batch
    gold = F.avg_pool2d(y.float()[:,None],2)[:,0]
    args = inputs(images,z,v)
    losses = {}
    for k,net in nets.items():
        opt = opts[k]
        opt.param_groups[0]["lr"] = .001*min(1.,step/200)*(.05+.95*(1+math.cos(math.pi*step/TOTAL))/2)
        opt.zero_grad(set_to_none=True)
        loss = objective(net(*args[k]),gold)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses[k] = float(loss.detach())
    return losses


def train(rows):
    index,config = checked(rows)
    ckpt = OUT/"epoch.pt"
    require(not (OUT/"inference.json").exists(), "Already frozen")
    nets,opts = initialize()
    first = 0
    if ckpt.exists():
        old = torch.load(ckpt,map_location="cpu",weights_only=True)
        first = old["epoch"]
        require(old["config"]==config and 1<=first<=EPOCHS, "Training plan changed")
        for k in ARMS:
            nets[k].load_state_dict(old["models"][k],strict=True)
            opts[k].load_state_dict(old["opts"][k])
            require(all(float(v["step"])==first*len(rows)//BATCH for v in opts[k].state.values()),
                    "Incomplete optimizer state")
    for epoch in range(first,EPOCHS):
        order = np.random.default_rng(SEED+epoch).permutation(len(rows)).tolist()
        batches = DataLoader(Pairs(rows,index,epoch),sampler=order,batch_size=BATCH,num_workers=2,prefetch_factor=1)
        require(len(batches)*EPOCHS==TOTAL,"Unexpected number of updates")
        for j,batch in enumerate(batches):
            guard()
            step = epoch*len(batches)+j+1
            losses = update(nets,opts,batch,step)
            if step==1 or step%50==0:
                write(OUT/"train.json",dict(**config,n=step,total=TOTAL,loss=losses))
                print("train",step,TOTAL,losses,flush=True)
        tmp = OUT/"epoch.tmp"
        torch.save(dict(config=config,epoch=epoch+1,models={k:m.state_dict() for k,m in nets.items()},
                        opts={k:o.state_dict() for k,o in opts.items()}),tmp)
        tmp.replace(ckpt)
    write(OUT/"inference.json",dict(**config,weights=checksum(ckpt),epoch=EPOCHS))


def frozen(rows):
    _,cfg = checked(rows)
    ckpt = OUT/"epoch.pt"
    p = OUT/"inference.json"
    require(parse(p)==dict(**cfg,weights=checksum(ckpt),epoch=EPOCHS),"Wrong final weights")
    state = torch.load(ckpt,map_location="cpu",weights_only=True)
    require(state["config"]==cfg and state["epoch"]==EPOCHS,"Unfinished training")
    nets = {}
    for k in ARMS:
        net = TemporalFusion(k).to(memory_format=torch.channels_last)
        net.load_state_dict(state["models"][k],strict=True)
        require(len(state["opts"][k]["state"])==len(list(net.parameters())) and
                all(float(v["step"])==TOTAL for v in state["opts"][k]["state"].values())
                and all(torch.isfinite(v).all() for v in net.state_dict().values()),"Invalid model state")
        nets[k] = net.eval().requires_grad_(False)
    return nets,checksum(p)


@torch.inference_mode()
def predict(nets,images,z,v):
    args = inputs(images,z,v)
    out = {}
    for k in ARMS:
        logits = nets[k](*args[k])
        require(torch.isfinite(logits).all(),"Nonfinite change logit")
        out[k] = F.interpolate(logits,images.shape[2:4],mode="bilinear",align_corners=False)[:,0]>=0
    return out


def smoke(rows):
    # Real training samples only. No weights, labels, or masks are published by this check.
    vae_idx,_ = base.checked_index(rows)
    chosen,v_idx = [],{}
    for size in (512,1024):
        for row in rows:
            if row["size"]!=[size,size]:
                continue
            meta = vision.artifact(row).with_suffix(".json")
            if not meta.exists():
                continue
            m = parse(meta)
            require(m["key"]==key(row) and m["plan"]==QPLAN,"Wrong vision feature")
            chosen.append(row)
            v_idx[key(row)] = m["sha"]
            if len(chosen)%(BATCH*2)==0:
                break
    require(len(chosen)==BATCH*4 and len(v_idx)==len(chosen),"Not enough verified training pairs")
    paired = [v for ab in zip(chosen[:BATCH*2],chosen[BATCH*2:],strict=True) for v in ab]
    ds = Pairs(paired,(vae_idx,v_idx),0)
    old = base.Pairs(paired,vae_idx,0)
    for j in range(len(ds)):
        require(all(np.array_equal(a,b) for a,b in zip(ds[j][:3],old[j],strict=True)),"Mismatched crop")
    batches = DataLoader(ds,batch_size=BATCH,num_workers=2,prefetch_factor=1)
    nets,opts = initialize()
    for step,batch in enumerate(batches,1):
        loss = update(nets,opts,batch,step)
        print("Smoke",step,loss,flush=True)
        if step==2:
            saved = copy.deepcopy(({k:m.state_dict() for k,m in nets.items()},{k:o.state_dict() for k,o in opts.items()}))
            nets,opts = initialize()
            for k in ARMS:
                nets[k].load_state_dict(saved[0][k])
                opts[k].load_state_dict(saved[1][k])
    require(all(float(s["step"])==4 for o in opts.values() for s in o.state.values()),"Bad smoke resume")
    for net in nets.values():
        net.eval()
    for row in (paired[0],paired[1]):
        x = torch.from_numpy(np.stack(rgb(DATA,row)))[None]
        z = torch.from_numpy(base.cache.load(row,vae_idx[key(row)]))[None]
        v = torch.from_numpy(vision.load(row,v_idx[key(row)]))[None]
        pred = predict(nets,x,z,v)
        swap = predict(nets,x.flip(1),z.flip(1),v.flip(1))
        require(all(torch.equal(pred[k],swap[k]) for k in ARMS),"Different reversed-date predictions")
    print("Verified",len(ds),"paired crops, optimizer state and both native resolutions",flush=True)


def main(task):
    torch.set_num_threads(8)
    guard()
    require(task in ("smoke","prepare","train","verify"),"Unknown training phase")
    rows = training("change")
    _,val = validation("change",rows)
    require(Counter(tuple(r["size"]) for r in val)=={(512,512):12558,(1024,1024):9690}
            and len({key(r) for r in val})==22248 and not {key(r) for r in val}.intersection(key(r) for r in rows),
            "Invalid validation split")
    plan = protocol()
    if task=="smoke":
        print("Testing",plan["params"],flush=True)
        with serial_adam():
            smoke(rows)
        return
    OUT.mkdir(exist_ok=True)
    with (OUT/"training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p = OUT/"plan.json"
        if task=="prepare" and not p.exists():
            write(p,plan)
        require(parse(p)==plan,"Plan drift")
        if task=="prepare":
            print("Ready",checksum(p),flush=True)
        elif task=="train":
            with serial_adam():
                train(rows)
        else:
            print("Verified",frozen(rows)[1],flush=True)


if __name__=="__main__":
    main(sys.argv[1])
