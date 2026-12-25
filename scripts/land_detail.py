"""Two matched multiscale decoders on the fixed FLUX.2 training features, CPU only."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import shutil

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from qwen_rs.diagnostics import edge_counts
from scripts import map_aligned as base
from scripts.map_data import ROOT, DATA, DIGEST, SAT_SHA, training, validation, key, target, write, save_png
from scripts.map_specialist import score_land
from scripts.night import parse, checksum, require

OUT = ROOT/"land-detail"
ARMS = ("context","boundary")
BATCH, EPOCHS, SEED = base.BATCH, base.EPOCHS, base.SEED
WEIGHT = .3


def conv(c,d,k=3,s=1):
    return nn.Sequential(nn.Conv2d(c,d,k,s,k//2,bias=False),nn.BatchNorm2d(d),nn.SiLU())


class Block(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.branch = nn.Sequential(conv(width,width),nn.Conv2d(width,width,3,padding=1,bias=False),
                                    nn.BatchNorm2d(width))

    def forward(self,x):
        return F.silu(x+self.branch(x))


class LandDecoder(nn.Module):
    """Pyramid at strides 8/16/32, RGB skip at 4, subpixel prediction at 2."""
    def __init__(self):
        super().__init__()
        self.low = nn.Sequential(conv(80,48,1),Block(48))
        self.mid = nn.Sequential(conv(48,80,3,2),Block(80))
        self.high = nn.Sequential(conv(80,112,3,2),Block(112),Block(112))
        self.mid_up = nn.Sequential(conv(192,64,1),Block(64))
        self.low_up = nn.Sequential(conv(112,48,1),Block(48),nn.Conv2d(48,96,1),nn.PixelShuffle(2))
        self.fine = nn.Sequential(conv(24+12,32,1),conv(32,32),nn.Conv2d(32,44,1),nn.PixelShuffle(2))

    def forward(self,packed):
        def merge(a,b):
            return torch.cat((a,F.interpolate(b,a.shape[-2:],mode="bilinear",align_corners=False)),1)
        a = self.low(packed)
        b = self.mid(a)
        c = self.high(b)
        d = self.mid_up(merge(b,c))
        f = self.low_up(merge(a,d))
        # Invert the 4x4 RGB packing, then regroup 2x2 cells in their original spatial order.
        skip = F.pixel_unshuffle(F.pixel_shuffle(packed[:,:48],4),2)
        return self.fine(torch.cat([f,skip],1))


def histogram(y):
    cells = F.pixel_unshuffle(y[:,None].long(),2)
    out = torch.zeros(len(y),12,*cells.shape[-2:],device=y.device)
    out.scatter_add_(1,cells.masked_fill(cells==255,11),torch.full_like(cells,.25,dtype=torch.float32))
    return out[:,:11]


def band(hist):
    # Include mixed cells. Require a fully labelled 3x3 neighborhood, ignoring exterior.
    support = F.max_pool2d(hist,3,1,1)>0
    complete = -F.max_pool2d(-hist.sum(1,keepdim=True),3,1,1)==1
    return (support.sum(1,keepdim=True)>1) & complete


def objective(z,h,edge):
    loss = base.objective(z,h)
    if edge:
        weights = band(h)*h
        loss = loss-WEIGHT*(z.log_softmax(1)*weights).sum()/weights.sum().clamp_min(1)
    return loss


def guard():
    require(not (ROOT/"stop").exists() and not (OUT/"stop").exists(), "Paused")
    require(shutil.disk_usage(OUT).free>=80*1024**3, "Low disk")


def status(stage,n,total,**extra):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,train=DIGEST,val=SAT_SHA,
                                plan=checksum(OUT/"plan.json"),**extra))
    print(stage,n,total,flush=True)


def plan():
    require(parse(base.OUT/"plan.json")==base.plan() and
            parse(base.OUT/"status.json")["scores"]==checksum(base.OUT/"scores.json"),
            "Check original experiment")
    return dict(train=DIGEST,val=SAT_SHA,batch=BATCH,epochs=EPOCHS,seed=SEED,arms=list(ARMS),edge=WEIGHT,
                reference=checksum(base.OUT/"scores.json"),index=checksum(base.OUT/"index.json"),
                params=sum(p.numel() for p in LandDecoder().parameters()),
                code={p:checksum(Path(p)) for p in ("scripts/land_detail.py","scripts/map_aligned.py",
                    "scripts/map_data.py","scripts/map_specialist.py","qwen_rs/diagnostics.py")})


def train(rows,cfg):
    require(len(rows)==9100 and all(r["split"]=="train" for r in rows), "Training split changed")
    index = parse(base.OUT/"index.json")
    require(len(index)==4550, "Incomplete training feature index")
    for i in range(0,len(rows),2):
        meta = parse(base.OUT/"features"/f"{i}.json")
        require(meta==dict(keys=[key(r) for r in rows[i:i+2]],sha=index[str(i)]), "Wrong training features")
    torch.manual_seed(SEED)
    models = {k:LandDecoder().to(memory_format=torch.channels_last) for k in ARMS}
    models["boundary"].load_state_dict(models["context"].state_dict())
    opts = {k:torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01) for k,m in models.items()}
    steps = math.ceil(len(rows)/BATCH)
    first = 0
    ckpt = OUT/"epoch.pt"
    frozen = OUT/"inference.json"
    if frozen.exists():
        require(parse(frozen)==dict(plan=checksum(OUT/"plan.json"),weights=checksum(ckpt)),
                "Prediction weights changed")
    if ckpt.exists():
        state = torch.load(ckpt,map_location="cpu",weights_only=True)
        first = state["epoch"]
        require(state["plan"]==cfg and 1<=first<=EPOCHS and (not frozen.exists() or first==EPOCHS),
                "Training checkpoint drift")
        for k in ARMS:
            models[k].load_state_dict(state["models"][k])
            opts[k].load_state_dict(state["opts"][k])
    for ep in range(first,EPOCHS):
        order = np.random.default_rng(SEED+ep).permutation(len(rows))
        for j in range(steps):
            ids = order[BATCH*j:BATCH*(j+1)]
            batch = [rows[i] for i in ids]
            latent = []
            for i in ids:
                f = base.OUT/"features"/f"{i-i%2}.npy"
                require(checksum(f)==index[f.stem], "Training feature drift")
                latent.append(np.load(f,allow_pickle=False)[i%2])
            x = base.features(base.images(DATA,batch),torch.from_numpy(np.stack(latent)).float(),"rgb_vae")
            x = x.contiguous(memory_format=torch.channels_last)
            h = histogram(torch.from_numpy(np.stack([target(DATA,r) for r in batch])))
            step = ep*steps+j+1
            losses = {}
            for k,net in models.items():
                opt = opts[k]
                opt.param_groups[0]["lr"] = .001*min(1.,step/150)*(.05+.95*(1+math.cos(math.pi*step/(steps*EPOCHS)))/2)
                opt.zero_grad(set_to_none=True)
                loss = objective(net(x),h,k=="boundary")
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses[k] = float(loss.detach())
            if step==1 or step%50==0 or j+1==steps:
                status("train",step,steps*EPOCHS,loss=losses)
        tmp = OUT/"epoch.tmp"
        torch.save(dict(plan=cfg,epoch=ep+1,models={k:v.state_dict() for k,v in models.items()},
                        opts={k:v.state_dict() for k,v in opts.items()}),tmp)
        tmp.replace(ckpt)
    if not frozen.exists():
        write(frozen,dict(plan=checksum(OUT/"plan.json"),weights=checksum(ckpt)))
    return models


@torch.inference_mode()
def evaluate(models,root,rows):
    require(len(rows)==1000 and all(r["split"]=="val" for r in rows), "Unexpected validation split")
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    require(len(groups)==500 and all(len(v)==2 for v in groups.values()), "Wrong validation requests")
    enc = base.encoder()
    totals = {k:defaultdict(Counter) for k in ARMS}
    for k,net in models.items():
        net.eval()
        (OUT/k).mkdir(exist_ok=True)
    records = {}
    for j,(tile,rs) in enumerate(groups.items(),1):
        require(rs[0]["mask"]==rs[1]["mask"], "Mismatched targets")
        marker = OUT/(tile+".json")
        if not marker.exists():
            x = base.images(root,rs[:1])
            packed = base.features(x,base.encode(enc,x),"rgb_vae").contiguous(memory_format=torch.channels_last)
            for k,net in models.items():
                logits = net(packed)
                require(logits.shape==(1,11,256,256) and torch.isfinite(logits).all(), "Invalid logits")
                p = F.interpolate(logits,(512,512),mode="bilinear",align_corners=False)[0].argmax(0)
                save_png(OUT/k/(tile+".png"),p.byte().numpy())
            write(marker,dict(config=checksum(OUT/"inference.json"),
                              sha={k:checksum(OUT/k/(tile+".png")) for k in ARMS}))
        meta = parse(marker)
        require(meta["config"]==checksum(OUT/"inference.json"), "Mismatched snapshot")
        predictions = {}
        for k in ARMS:
            path = OUT/k/(tile+".png")
            records[k+tile] = checksum(path)
            require(records[k+tile]==meta["sha"][k], "Map changed")
            with Image.open(path) as im:
                p = torch.from_numpy(np.array(im))
            require(p.dtype==torch.uint8 and p.shape==(512,512) and p.max()<11, "Invalid class IDs")
            predictions[k] = p
        y = torch.from_numpy(target(root,rs[0]))
        valid = y!=255
        for r in rs:
            label = r["foreground"]
            g = y==label
            for k,code in predictions.items():
                p = code==label
                c = totals[k][label]
                c.update(edge_counts(p,g,valid))
                c.update(n=1,empty=int(not g.any()),tp=int((p&g).sum()),
                         fp=int((p&~g&valid).sum()),fn=int((~p&g).sum()))
        if j==1 or j%20==0:
            status("validation",j,len(groups))
    require(len(records)==1000, "Incomplete panel")
    write(OUT/"predictions.json",records)
    scores = {k:score_land(c) for k,c in totals.items()}
    write(OUT/"scores.json",dict(rows=scores,n=len(rows),unique=len(groups),plan=checksum(OUT/"plan.json"),
                               weights=checksum(OUT/"epoch.pt"),index=checksum(OUT/"predictions.json")))
    status("complete",len(rows),len(rows),scores=checksum(OUT/"scores.json"),rows=scores)


def run():
    import fcntl
    torch.set_num_threads(8)
    require(not torch.cuda.is_available(), "Expected a CPU run")
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        cfg = plan()
        if not (OUT/"plan.json").exists():
            write(OUT/"plan.json",cfg)
        require(parse(OUT/"plan.json")==cfg, "Plan changed")
        if (OUT/"status.json").exists() and parse(OUT/"status.json")["stage"]=="complete":
            return
        rows = training("land")
        root,val = validation("land",rows)
        print("Parameters",cfg["params"],flush=True)
        models = train(rows,cfg)
        evaluate(models,root,val)


if __name__=="__main__":
    run()
