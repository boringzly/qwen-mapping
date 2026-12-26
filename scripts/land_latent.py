"""Matched supervised class maps and FLUX.2 latent synthesis, without diffusion sampling."""
from collections import Counter
import fcntl
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from qwen_rs.latent_map import LatentMap, map_loss
from scripts import flux_label_cache as cache, land_support as parent, land_trial
from scripts import map_aligned as vae, land_fusion as fusion
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import DIGEST, ROOT, SAT_SHA, key, target, validation, save_png, write
from scripts.night import checksum, parse, require


OUT = ROOT/"land-latent"
CACHE = "d4489c8354d95bd1e8c5c537b04183fd2d4fbfb1d159b0941b747441c87e0ef7"
PILOT = "01f59d6609b430fc886c0f270f17f8766407a5ace582786bc5c6582755d46b60"
REFERENCE = "5aa8a96f59c443af23a05729a447fb0ad0cf9794a580d50cdd565375eb963ab9"
PARENT = "5a5779922e14d0b7a3890cd0a1b151ac26a3e4ffe31001856de93b3676cff01c"
ARMS = ("semantic","palette","generated","rotated")
PAIRS = (("tiles","semantic"),("both","semantic"),("semantic","palette"),
         ("palette","generated"),("rotated","generated"),("semantic","generated"),("both","generated"))
SEED,BATCH,EPOCHS,STEPS = parent.SEED,parent.BATCH,parent.EPOCHS,parent.STEPS
LOSS,HEAD_LR = .2,.001


def guard():
    parent.guard()
    cache.guard()


def build():
    torch.manual_seed(SEED)
    backbone = parent.source.load_model().train().requires_grad_(True)
    return LatentMap(backbone,cache.palette(CACHE)).to(memory_format=torch.channels_last)


def plan():
    require(checksum(cache.OUT/"plan.json")==CACHE and parse(cache.OUT/"plan.json")==cache.plan()
            and checksum(cache.OUT/"pilot.json")==PILOT, "Different label codec")
    cfg = parent.plan()
    require(checksum(parent.OUT/"plan.json")==PARENT and parse(parent.OUT/"plan.json")==cfg and
            checksum(parent.OUT/"audit.json")==REFERENCE,"Parent changed")
    net = build()
    code = {p:checksum(Path(p)) for p in ("scripts/land_latent.py","qwen_rs/latent_map.py",
           "scripts/flux_label_cache.py","scripts/land_trial.py","scripts/cpu_adam.py")}
    return dict(cfg,arms=list(ARMS),contrasts=[list(p) for p in PAIRS],reference=REFERENCE,init="edge",
                loss="both",label_cache=CACHE,latent_weight=LOSS,head_lr=HEAD_LR,
                params=sum(p.numel() for p in net.parameters()),code={**cfg["code"],**code})


def status(stage,n,total,**extra):
    guard()
    write(OUT/"status.json",dict(plan=checksum(OUT/"plan.json"),stage=stage,n=n,total=total,
                                  train=DIGEST,val=SAT_SHA,**extra))
    print(stage,n,total,flush=True)


def binding():
    stamp = dict(n=cache.SIZE,plan=CACHE,index=checksum(cache.OUT/"index.json"),pilot=PILOT)
    require(stamp==parse(cache.OUT/"checked.json"),"Label archive not verified")
    return stamp


class Inputs(fusion.Pairs):
    def __init__(self,rows,index,ids,labels):
        super().__init__(rows,index,ids)
        self.labels = labels

    def __getitem__(self,j):
        x,z,q,y = super().__getitem__(j)
        i = int(self.ids[j])
        s = i-i%2
        path = cache.OUT/"labels"/f"{s}.npy"
        record = self.labels[str(s)]
        require(record["plan"]==CACHE and record["sha"]==checksum(path) and
                record["keys"][i%2]==key(self.rows[i]) and
                record["labels"][i%2]==hashlib.sha256(y.tobytes()).hexdigest(),"Misaligned target")
        return x,z,q,y,cache.check_codes(path,2)[i%2]


def optimizer(net):
    return torch.optim.AdamW([dict(params=net.backbone.parameters(),lr=parent.LR),
                              dict(params=net.offset.parameters(),lr=HEAD_LR)],weight_decay=.01)


def update(net,opt,batch,step):
    x,z,q,y,goal = batch
    scale = min(1.,step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
    for param,lr in zip(opt.param_groups,(parent.LR,HEAD_LR),strict=True):
        param["lr"] = lr*scale
    opt.zero_grad(set_to_none=True)
    logits,anchor,delta = net(x,z.float(),q.float().contiguous(memory_format=torch.channels_last))
    semantic = parent.objective(logits,parent.detail.histogram(y),"both")
    latent = map_loss(anchor+delta,goal.float(),y)
    loss = semantic+LOSS*latent
    require(torch.isfinite(loss),"Nonfinite loss")
    loss.backward()
    for module in (net.backbone,net.offset):
        torch.nn.utils.clip_grad_norm_(module.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return [float(t.detach()) for t in (semantic,latent)]


def train(rows,cfg):
    guard()
    stamp = binding()
    index = fusion.index(rows)
    labels = parse(cache.OUT/"index.json")
    require(len(labels)==4550 and all(r["split"]=="train" for r in rows),"Unexpected targets")
    net = build()
    opt = optimizer(net)
    path = OUT/"epoch.pt"
    first = 0
    if path.exists():
        saved = torch.load(path,map_location="cpu",weights_only=True)
        first = saved["epoch"]
        require(saved["plan"]==cfg and saved["cache"]==stamp and 1<=first<=EPOCHS, "Wrong checkpoint")
        net.load_state_dict(saved["model"],strict=True)
        opt.load_state_dict(saved["opt"])
    with serial_adam():
        for epoch in range(first,EPOCHS):
            order = np.random.default_rng(SEED+epoch).permutation(len(rows))
            ds = Inputs(rows,index,order,labels)
            batches = DataLoader(ds,batch_size=BATCH,num_workers=3,prefetch_factor=2)
            require(len(batches)*EPOCHS==STEPS,"Changed training schedule")
            for i,batch in enumerate(batches):
                guard()
                step = epoch*len(batches)+i+1
                losses = update(net,opt,batch,step)
                if step==1 or step%50==0 or i+1==len(batches):
                    status("train",step,STEPS,loss=losses)
            tmp = OUT/"epoch.tmp"
            torch.save(dict(plan=cfg,epoch=epoch+1,cache=stamp,model=net.state_dict(),opt=opt.state_dict()),tmp)
            tmp.replace(path)
    write(OUT/"inference.json",dict(plan=checksum(OUT/"plan.json"),weights=checksum(path)))


def frozen(cfg):
    path = OUT/"epoch.pt"
    require(parse(OUT/"inference.json")==dict(weights=checksum(path),plan=checksum(OUT/"plan.json")),
            "Wrong weight binding")
    saved = torch.load(path,map_location="cpu",weights_only=True)
    require(saved["plan"]==cfg and saved["epoch"]==EPOCHS and saved["cache"]==binding(),"Incomplete training")
    net = build()
    net.load_state_dict(saved["model"],strict=True)
    state = saved["opt"]["state"]
    require(len(state)==len(list(net.parameters())) and all(int(x["step"])==STEPS for x in state.values())
            and all(torch.isfinite(x).all() for x in net.state_dict().values())
            and torch.equal(net.anchors,cache.palette(CACHE)),"Wrong optimizer or model state")
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def predict(net,codec,x,z,q):
    logits,p,d = net(x,z,q)
    require(logits.shape==(1,11,256,256) and torch.isfinite(logits).all(),"Invalid logits")
    hard = F.interpolate(logits,(512,512),mode="bilinear",align_corners=False)[0].argmax(0).byte().numpy()
    outputs = {"semantic":hard}
    raw = {}
    for name,latent in (("palette",p),("generated",p+d),("rotated",p+d.flip((-2,-1)))):
        raw[name] = cache.decode(codec,latent)
        outputs[name] = cache.colors(raw[name])[0]
    return outputs,raw


class Forecast:
    def __init__(self,net,root):
        self.net,self.root = net,root
        self.models = None
        (OUT/"rgb").mkdir(exist_ok=True)

    @torch.inference_mode()
    def __call__(self,images):
        if self.models is None:
            self.models = vae.encoder(),fusion.visual.encoder()
        codec,vision = self.models
        row = dict(images=images)
        x = vae.images(self.root,[row])
        z = vae.encode(codec,x).half().float()
        q = torch.from_numpy(fusion.visual.encode(vision,x))[None].float().contiguous(memory_format=torch.channels_last)
        output,raw = predict(self.net,codec,x,z,q)
        name = key(row)
        hashes = {}
        for k,a in raw.items():
            path = OUT/"rgb"/(name+"-"+k+".png")
            save_png(path,a)
            hashes[k] = checksum(path)
        write(OUT/"rgb"/(name+".json"),dict(config=checksum(OUT/"inference.json"),hashes=hashes))
        return output


def audit(root,rows):
    torch.set_num_threads(2)
    prior,metrics = checked(parent,lambda _:parent.parent.Pyramid(),parent.STEPS,PARENT)
    marker = checksum(OUT/"inference.json")
    report = parse(OUT/"scores.json")
    frozen_status = parse(OUT/"status.json")
    index = parse(OUT/"predictions.json")
    require(report==dict(plan=checksum(OUT/"plan.json"),weights=checksum(OUT/"epoch.pt"),
                         index=checksum(OUT/"predictions.json"),n=1000,unique=500,rows=frozen_status["rows"])
            and set(report["rows"])==set(ARMS) and len(index)==500*len(ARMS) and
            frozen_status["stage"]=="complete" and frozen_status["scores"]==checksum(OUT/"scores.json"),
            "Missing predictions")
    edits = {k:Counter() for k in ARMS[1:]}
    images = {key(r):r for r in rows}
    rgb_index = {}
    def read(tile):
        guard()
        meta = parse(OUT/(tile+".json"))
        raw = parse(OUT/"rgb"/(tile+".json"))
        require(meta["config"]==raw["config"]==marker,"Changed model")
        results = {}
        for k in ARMS:
            path = OUT/k/(tile+".png")
            require(checksum(path)==meta["sha"][k]==index[k+tile],"Changed mask")
            with Image.open(path) as image:
                results[k] = np.array(image)
        return results
    def collect(tile):
        result = read(tile)
        y = target(root,images[tile])
        valid = y!=255
        base = result["semantic"]
        path = OUT/"rgb"/(tile+".json")
        raw = parse(path)
        rgb_index[tile] = checksum(path)
        for k,count in edits.items():
            f = OUT/"rgb"/(tile+"-"+k+".png")
            require(raw["hashes"][k]==checksum(f),"Changed color raster")
            with Image.open(f) as im:
                hard,near = cache.colors(np.array(im))
            require(np.array_equal(hard,result[k]),"Wrong decoded colors")
            changed = valid&(base!=hard)
            count.update(valid=int(valid.sum()),near=int((near&valid).sum()),wrong=int(((hard!=y)&valid).sum()),
                         changed=int(changed.sum()),corrected=int((changed&(hard==y)).sum()),
                         damaged=int((changed&(base==y)).sum()))
        return dict(both=prior(tile)["both"],**result)
    controls = dict(both=metrics["both"],**report["rows"])
    result = compare_maps(OUT,root,rows,controls,collect,PAIRS)
    require(result["rows"]["both"]==parse(parent.OUT/"audit.json")["rows"]["both"],"Reference drift")
    m = np.array(result["rows"]["semantic"]["matrix"])
    for k,v in edits.items():
        require(v["valid"]==m.sum() and v["wrong"]==m.sum()-np.trace(m)+v["damaged"]-v["corrected"],
                "Inconsistent class edits")
    if not (OUT/"rgb-index.json").exists():
        write(OUT/"rgb-index.json",rgb_index)
    require(parse(OUT/"rgb-index.json")==rgb_index,"Changed generation index")
    gallery(rows,read,ARMS,result,OUT/"private-gallery.json")
    result.update(edits=edits,plan=checksum(OUT/"plan.json"),reference=REFERENCE,cache=binding(),
                  colors=checksum(OUT/"rgb-index.json"),gallery=checksum(OUT/"private-gallery.json"))
    if not (OUT/"audit.json").exists():
        write(OUT/"audit.json",result)
    require(parse(OUT/"audit.json")==result,"Different replay")
    print("Verified",checksum(OUT/"audit.json"),flush=True)


def smoke(rows):
    ids = list(range(BATCH))
    labels = {str(i):parse(cache.OUT/"labels"/f"{i}.json") for i in ids[::2]}
    ds = Inputs(rows,fusion.index(rows),ids,labels)
    batch = next(iter(DataLoader(ds,batch_size=BATCH)))
    x,z,q,y,goal = batch
    net = build()
    net.eval()
    args = (x[:1],z[:1].float(),q[:1].float().contiguous(memory_format=torch.channels_last))
    with torch.no_grad():
        logits,p,d = net(*args)
        require(torch.equal(logits,net.backbone(*args)) and not d.any(),"Initial logits drift")
    opt = optimizer(net)
    net.train()
    with serial_adam():
        first = update(net,opt,batch,1)
        last = update(net,opt,batch,2)
    require(bool(net.offset[-1].weight.abs().max()>0),"No map update")
    codec = vae.encoder()
    require(np.array_equal(cache.encode(codec,y[:2].numpy()),goal[:2].numpy()),"Different label codes")
    hist,colors = predict(net.eval(),codec,*args)
    require(set(hist)==set(ARMS) and all(np.array_equal(cache.colors(a)[0],hist[k]) for k,a in colors.items()),
            "Training raster mismatch")
    print("Passed training-only pilot",first,last,flush=True)


def main(task):
    torch.set_num_threads(cache.THREADS)
    require(task in ("prepare","train","evaluate","audit"),"Unknown stage")
    guard()
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = cache.checked_rows()
        cfg = plan()
        path = OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Different experiment")
        digest = checksum(path)
        print("Plan",digest,cfg["params"],flush=True)
        stamp = dict(plan=digest,n=BATCH)
        if task=="prepare" and not (OUT/"smoke.json").exists():
            smoke(rows)
            write(OUT/"smoke.json",stamp)
        require(parse(OUT/"smoke.json")==stamp,"Run training-only fixture")
        if task=="prepare":
            return
        if task=="train" and not (OUT/"inference.json").exists():
            train(rows,cfg)
        net = frozen(cfg)
        if task=="train":
            return
        root,val = validation("land",rows)
        if task=="evaluate":
            state = OUT/"status.json"
            if not state.exists() or parse(state)["stage"]!="complete":
                land_trial.evaluate(dict.fromkeys(ARMS,net),root,val,OUT,Forecast(net,root),guard,status)
        else:
            audit(root,val)


if __name__=="__main__":
    main(sys.argv[1])
