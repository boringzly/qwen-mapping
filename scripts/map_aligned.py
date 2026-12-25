"""Spatially registered RGB land-cover control vs the same decoder with frozen FLUX.2 VAE features.

CPU-only. Train on full maps and score both models on the same satellite instructions.
No example prompt, diffusion sampling, generated training labels or validation exports.
"""
from collections import Counter, defaultdict
import math
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from qwen_rs.diagnostics import edge_counts
from scripts.map_data import ROOT, DATA, DIGEST, SAT_SHA, training, validation, target, rgb, key, write, save_png
from scripts.map_flux import MODEL, DIGESTS, REVISION
from scripts.map_specialist import score_land
from scripts.night import parse, checksum, require

OUT=ROOT/"aligned"
VAE="vae/diffusion_pytorch_model.safetensors"
ARMS=("rgb","rgb_vae")
EPOCHS,BATCH,SEED=8,8,1225


def plan():
    return dict(seed=SEED,epochs=EPOCHS,batch=BATCH,train=DIGEST,val=SAT_SHA,vae=DIGESTS[VAE],flux=REVISION,
                code={f:checksum(Path(f)) for f in ("scripts/map_aligned.py","scripts/map_data.py",
                "scripts/map_specialist.py","qwen_rs/diagnostics.py")})


def guard():
    require(not (ROOT/"stop").exists() and not (OUT/"stop").exists(),"Paused")
    require(shutil.disk_usage(OUT).free>=80*1024**3,"Insufficient disk")


def progress(stage,n,total,**extra):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,train=DIGEST,val=SAT_SHA,
                                 plan=checksum(OUT/"plan.json"),**extra))
    print(stage,n,total,flush=True)


def encoder():
    from diffusers import AutoencoderKLFlux2
    require(checksum(MODEL/VAE)==DIGESTS[VAE],"Different VAE")
    return AutoencoderKLFlux2.from_pretrained(str(MODEL/"vae"),local_files_only=True,
             use_safetensors=True,torch_dtype=torch.bfloat16).eval().requires_grad_(False)


def images(base,rows):
    x=np.stack([rgb(base,r)[0] for r in rows])
    require(x.shape==(len(rows),512,512,3) and x.dtype==np.uint8,"Unexpected image")
    return torch.from_numpy(x).permute(0,3,1,2).float()/127.5-1


@torch.no_grad()
def encode(net,x):
    z=net.encode(x.bfloat16()).latent_dist.mode().float()
    require(z.shape==(len(x),32,64,64) and torch.isfinite(z).all().item(),"Invalid latents")
    return z


def store_features(rows):
    require(len(rows)==9100 and all(r["split"]=="train" for r in rows),"Training only")
    folder=OUT/"features"
    folder.mkdir(exist_ok=True)
    net=None
    index={}
    for i in range(0,len(rows),2):
        batch=rows[i:i+2]
        path=folder/f"{i}.npy"
        record=folder/f"{i}.json"
        keys=[key(r) for r in batch]
        if not record.exists():
            if net is None:
                net=encoder()
            z=encode(net,images(DATA,batch))
            tmp=path.with_suffix(".tmp")
            with tmp.open("wb") as handle:
                np.save(handle,z.half().numpy(),allow_pickle=False)
            tmp.replace(path)
            write(record,dict(keys=keys,sha=checksum(path)))
        digest=checksum(path)
        require(parse(record)==dict(keys=keys,sha=digest),"Changed feature shard")
        index[str(i)]=digest
        if i==0 or (i+2)%50==0:
            progress("encode",i+2,len(rows))
    write(OUT/"index.json",index)
    return index


def features(x,z,arm):
    require(arm in ARMS and z.shape==(len(x),32,x.shape[-2]//8,x.shape[-1]//8),"Grid mismatch")
    local=F.pixel_unshuffle(F.avg_pool2d(x,2),4)
    return torch.cat([local,z/3 if arm=="rgb_vae" else torch.zeros_like(z)],1)


class Residual(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(48,48,3,dilation=d,padding=d,bias=False),nn.BatchNorm2d(48),
                               nn.SiLU(),nn.Conv2d(48,48,1,bias=False),nn.BatchNorm2d(48))

    def forward(self,x):
        return F.silu(x+self.net(x))


def decoder():
    return nn.Sequential(nn.Conv2d(80,48,1,bias=False),nn.BatchNorm2d(48),nn.SiLU(),
                         *(Residual(d) for d in (1,2,4,8,2,1)),
                         nn.Conv2d(48,44,1),nn.PixelShuffle(2))


def fractions(y):
    # Each cell contributes its true class proportions. Void pixels add zero loss.
    values=F.pixel_unshuffle(y[:,None].long(),4)
    out=torch.zeros(len(y),12,*values.shape[-2:])
    out.scatter_add_(1,values.masked_fill(values==255,11),torch.full_like(values,1/16,dtype=torch.float32))
    return out[:,:11]


def objective(logits,hist):
    require(logits.shape==hist.shape,"Wrong map scale")
    weight=logits.new_tensor([.6,1.,1.,1.3,1.4,1.2,2.2,1.8,1.5,1.1,1.3])
    ce=-(logits.log_softmax(1)*hist*weight[None,:,None,None]).sum()/hist.sum().clamp_min(1.)
    p=logits.softmax(1)
    axes=(0,2,3)
    f=hist.sum(1,keepdim=True)
    mass=hist.sum(axes)
    dice=1-(2*(p*hist).sum(axes)+1)/((p*f).sum(axes)+mass+1)
    return ce+.6*(dice*(mass>0)).sum()/(mass>0).sum().clamp_min(1)


def train(rows,index,cfg):
    require(all(r["split"]=="train" for r in rows),"Cannot train on validation")
    torch.manual_seed(SEED)
    models={k:decoder() for k in ARMS}
    models["rgb_vae"].load_state_dict(models["rgb"].state_dict())
    opts={k:torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01) for k,m in models.items()}
    ckpt=OUT/"epoch.pt"
    if (OUT/"inference.json").exists():
        spec=parse(OUT/"inference.json")
        require(spec["weights"]==checksum(ckpt) and spec["plan"]==checksum(OUT/"plan.json"),
                "Prior predictions belong to a different model")
    start=0
    if ckpt.exists():
        s=torch.load(ckpt,weights_only=True,map_location="cpu")
        require(s["plan"]==cfg and s["index"]==checksum(OUT/"index.json"),"Changed experiment")
        for k in ARMS:
            models[k].load_state_dict(s["models"][k])
            opts[k].load_state_dict(s["opts"][k])
        start=s["epoch"]
        require(0<=start<=EPOCHS and (not (OUT/"inference.json").exists() or start==EPOCHS),"Invalid epoch")
    steps=math.ceil(len(rows)/BATCH)
    for epoch in range(start,EPOCHS):
        order=np.random.default_rng(SEED+epoch).permutation(len(rows))
        for j in range(steps):
            ids=order[BATCH*j:BATCH*(j+1)]
            batch=[rows[i] for i in ids]
            x=images(DATA,batch)
            hist=fractions(torch.from_numpy(np.stack([target(DATA,r) for r in batch])))
            zs=[]
            for i in ids:
                path=OUT/"features"/f"{i-i%2}.npy"
                require(checksum(path)==index[path.stem],"Feature changed")
                zs.append(np.load(path,allow_pickle=False)[i%2])
            z=torch.from_numpy(np.stack(zs)).float()
            step=steps*epoch+j+1
            losses={}
            for k,m in models.items():
                opt=opts[k]
                opt.param_groups[0]["lr"]=.001*min(1.,step/150)*(.05+.95*(1+math.cos(math.pi*step/(steps*EPOCHS)))/2)
                opt.zero_grad(set_to_none=True)
                loss=objective(m(features(x,z,k)),hist)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses[k]=loss.item()
            if step==1 or step%100==0 or j+1==steps:
                progress("train",step,steps*EPOCHS,loss=losses)
        tmp=OUT/"epoch.tmp"
        torch.save(dict(epoch=epoch+1,plan=cfg,index=checksum(OUT/"index.json"),
                        models={k:v.state_dict() for k,v in models.items()},
                        opts={k:v.state_dict() for k,v in opts.items()}),tmp)
        tmp.replace(ckpt)
    if not (OUT/"inference.json").exists():
        write(OUT/"inference.json",dict(weights=checksum(ckpt),plan=checksum(OUT/"plan.json")))
    return models


@torch.inference_mode()
def evaluate(models,base,val):
    require(len(val)==1000 and all(r["split"]=="val" for r in val),"Validation only")
    groups=defaultdict(list)
    for r in val:
        groups[key(r)].append(r)
    require(len(groups)==500 and all(len(rs)==2 for rs in groups.values()),"Invalid image pairs")
    net=encoder()
    stats={k:defaultdict(Counter) for k in ARMS}
    for k,m in models.items():
        m.eval()
        (OUT/k).mkdir(exist_ok=True)
    records={}
    for j,(tile,rs) in enumerate(groups.items(),1):
        require(rs[0]["mask"]==rs[1]["mask"],"Conflicting labels")
        x=images(base,rs[:1])
        predictions={}
        marker=OUT/(tile+".json")
        if not marker.exists():
            z=encode(net,x)
            for k in ARMS:
                logits=models[k](features(x,z,k))
                require(torch.isfinite(logits).all().item(),"Invalid output")
                out=F.interpolate(logits,(512,512),mode="bilinear",align_corners=False)[0].argmax(0)
                save_png(OUT/k/(tile+".png"),out.byte().numpy())
            write(marker,dict(config=checksum(OUT/"inference.json"),
                        sha={k:checksum(OUT/k/(tile+".png")) for k in ARMS}))
        record=parse(marker)
        require(record["config"]==checksum(OUT/"inference.json"),"Prediction checkpoint drift")
        for k in ARMS:
            path=OUT/k/(tile+".png")
            predictions[k]=torch.from_numpy(np.array(Image.open(path)))
            require(predictions[k].shape==(512,512) and predictions[k].max()<11,"Invalid map")
            records[k+tile]=checksum(path)
            require(records[k+tile]==record["sha"][k],"Changed class map")
        y=torch.from_numpy(target(base,rs[0]))
        valid=y!=255
        for r in rs:
            label=r["foreground"]
            g=y==label
            for k,pred in predictions.items():
                p=pred==label
                c=stats[k][label]
                c.update(edge_counts(p,g,valid))
                c.update(n=1,empty=int(not g.any()),tp=int((p&g).sum()),fp=int((p&~g&valid).sum()),fn=int((~p&g).sum()))
        if j==1 or j%20==0:
            progress("validation",j,len(groups))
    require(len(records)==1000,"Missing predictions")
    write(OUT/"predictions.json",records)
    rows={k:score_land(v) for k,v in stats.items()}
    write(OUT/"scores.json",dict(rows=rows,weights=checksum(OUT/"epoch.pt"),
          index=checksum(OUT/"predictions.json"),n=len(val),unique=len(groups),plan=checksum(OUT/"plan.json")))
    progress("complete",len(val),len(val),scores=checksum(OUT/"scores.json"),rows=rows)


def run():
    import fcntl
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=plan()
        if not (OUT/"plan.json").exists():
            write(OUT/"plan.json",cfg)
        require(parse(OUT/"plan.json")==cfg,"Protocol changed")
        if (OUT/"status.json").exists() and parse(OUT/"status.json")["stage"]=="complete":
            return
        guard()
        rows=training("land")
        base,val=validation("land",rows)
        require(Counter(key(r) for r in val)==dict.fromkeys({key(r) for r in val},2)
                and len({(key(r),r["mask"]) for r in val})==500,"Unpaired validation requests")
        index=store_features(rows)
        models=train(rows,index,cfg)
        evaluate(models,base,val)


if __name__=="__main__":
    torch.set_num_threads(8)
    run()
