"""Matched RGB segmentation using frozen Qwen3-VL patches, FLUX.2 VAE features, or both.

All three models receive the same RGB input, category supervision and training order.
The language model and the diffusion generator do not participate in this specialist study.
"""
from collections import Counter, defaultdict
import copy
import fcntl
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from qwen_rs.diagnostics import edge_counts
from scripts import map_aligned as base, qwen_land_cache as visual
from scripts.map_data import ROOT, DATA, DIGEST, SAT_SHA, key, training, validation, target, write, save_png
from scripts.map_specialist import score_land
from scripts.night import checksum, parse, require

OUT = ROOT/"land-fusion"
CACHE = "bd9781437a8c087740d6935977806847cec3fd6ad8b328d30d0df1a674505f62"
ARMS = ("vae","qwen","joint")
BATCH,EPOCHS,SEED = base.BATCH,base.EPOCHS,base.SEED
STEPS = math.ceil(9100/BATCH)*EPOCHS


class Fusion(nn.Module):
    """Project the two pre-merger Qwen levels at stride 16 before fusing at stride 8."""
    def __init__(self,arm):
        super().__init__()
        require(arm in ARMS,"Unknown feature combination")
        self.arm = arm
        self.project = nn.Sequential(nn.BatchNorm2d(2048,affine=False),nn.Conv2d(2048,32,1,bias=False),
                                     nn.BatchNorm2d(32),nn.SiLU())
        self.core = base.decoder()
        self.core[0] = nn.Conv2d(112,48,1,bias=False)

    def forward(self,x,z,q):
        b = len(x)
        require(x.ndim==4 and x.shape[1]==3 and q.shape==(b,2048,x.shape[2]//16,x.shape[3]//16),
                "Unmatched Qwen features")
        packed = base.features(x,z,"rgb" if self.arm=="qwen" else "rgb_vae")
        # A zero input disables the entire semantic branch, including learned offsets.
        v = self.project(torch.zeros_like(q) if self.arm=="vae" else q)
        v = F.interpolate(v,packed.shape[-2:],mode="bilinear",align_corners=False)
        if self.arm=="vae":
            v = v*0
        return self.core(torch.cat([packed,v],1).contiguous(memory_format=torch.channels_last))


def plan():
    require(parse(visual.OUT/"plan.json")==visual.spec() and checksum(visual.OUT/"plan.json")==CACHE,
            "Changed Qwen feature protocol")
    require(parse(base.OUT/"plan.json")==base.plan() and
            parse(base.OUT/"status.json")["scores"]==checksum(base.OUT/"scores.json") and
            parse(base.OUT/"scores.json")["weights"]==checksum(base.OUT/"epoch.pt"),
            "Unverified VAE study")
    return dict(train=DIGEST,val=SAT_SHA,qwen=CACHE,vae=checksum(base.OUT/"index.json"),
                reference=checksum(base.OUT/"scores.json"),params=sum(p.numel() for p in Fusion("joint").parameters()),
                arms=list(ARMS),seed=SEED,steps=STEPS,batch=BATCH,epochs=EPOCHS,threads=visual.THREADS,
                code={p:checksum(Path(p)) for p in ("scripts/land_fusion.py","scripts/qwen_land_cache.py",
                    "scripts/map_aligned.py","scripts/map_data.py","scripts/map_specialist.py","qwen_rs/diagnostics.py")})


def status(stage,n,total,**extra):
    visual.guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,train=DIGEST,val=SAT_SHA,
        plan=checksum(OUT/"plan.json"),**extra))
    print(stage,n,total,flush=True)


def index(rows):
    path = visual.OUT/"index.json"
    require(parse(visual.OUT/"checked.json")==dict(plan=CACHE,n=9100,index=checksum(path)), "Unverified cache")
    result = parse(path)
    require(len(result)==len(rows)==9100 and set(result)=={key(r) for r in rows}, "Missing images")
    return result


class Pairs(Dataset):
    def __init__(self,rows,features,ids):
        require(len(rows)==9100 and all(r["split"]=="train" and r["dataset"]=="land-cover-v2" and
                r["task"]=="segment" for r in rows), "Expected training tiles")
        self.rows,self.features,self.ids = rows,features,ids
        self.codes = parse(base.OUT/"index.json")
        require(len(self.codes)==4550, "Wrong VAE index")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,j):
        i = int(self.ids[j])
        r = self.rows[i]
        q = visual.load(r,self.features[key(r)])
        s = i-i%2
        path = base.OUT/"features"/f"{s}.npy"
        sha = self.codes[str(s)]
        require(parse(path.with_suffix(".json"))==dict(keys=[key(a) for a in self.rows[s:s+2]],sha=sha)
                and checksum(path)==sha,"Wrong VAE entry")
        z = np.load(path,allow_pickle=False)[i%2]
        require(z.shape==(32,64,64) and np.isfinite(z).all(), "Invalid VAE grid")
        return base.images(DATA,[r])[0],z,q,target(DATA,r)


def initialize():
    torch.manual_seed(SEED)
    seed = Fusion("vae").to(memory_format=torch.channels_last)
    models = {k:copy.deepcopy(seed) for k in ARMS}
    for k,m in models.items():
        m.arm = k
    opts = {k:torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01) for k,m in models.items()}
    return models,opts


def update(models,opts,batch,step):
    x,z,q,y = batch
    h = base.fractions(y)
    q = q.float().contiguous(memory_format=torch.channels_last)
    z = z.float()
    losses = {}
    for k,net in models.items():
        opt = opts[k]
        opt.param_groups[0]["lr"] = .001*min(1.,step/150)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
        opt.zero_grad(set_to_none=True)
        loss = base.objective(net(x,z,q),h)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses[k] = float(loss.detach())
    return losses


def train(rows,cfg):
    features = index(rows)
    digest = checksum(visual.OUT/"index.json")
    models,opts = initialize()
    first = 0
    path = OUT/"epoch.pt"
    marker = OUT/"inference.json"
    if marker.exists():
        require(parse(marker)==dict(weights=checksum(path),plan=checksum(OUT/"plan.json")), "Changed model")
    if path.exists():
        state = torch.load(path,map_location="cpu",weights_only=True)
        first = state["epoch"]
        require(state["plan"]==cfg and state["qwen"]==digest and 1<=first<=EPOCHS and
                (not marker.exists() or first==EPOCHS), "Checkpoint does not match protocol")
        for k in ARMS:
            models[k].load_state_dict(state["models"][k],strict=True)
            opts[k].load_state_dict(state["opts"][k])
    for ep in range(first,EPOCHS):
        order = np.random.default_rng(SEED+ep).permutation(len(rows))
        ds = Pairs(rows,features,order)
        batches = DataLoader(ds,batch_size=BATCH,num_workers=3,prefetch_factor=2)
        require(len(batches)*EPOCHS==STEPS, "Changed training schedule")
        for i,batch in enumerate(batches):
            visual.guard()
            step = ep*len(batches)+i+1
            losses = update(models,opts,batch,step)
            if step==1 or step%50==0 or i+1==len(batches):
                status("train",step,STEPS,loss=losses)
        tmp = OUT/"epoch.tmp"
        torch.save(dict(plan=cfg,qwen=digest,epoch=ep+1,models={k:m.state_dict() for k,m in models.items()},
                   opts={k:opt.state_dict() for k,opt in opts.items()}),tmp)
        tmp.replace(path)
    if not marker.exists():
        write(marker,dict(weights=checksum(path),plan=checksum(OUT/"plan.json")))
    return models


@torch.inference_mode()
def predict(models,x,vae,vision):
    z = base.encode(vae,x).half().float()
    q = torch.from_numpy(visual.encode(vision,x))[None].float().contiguous(memory_format=torch.channels_last)
    out = {}
    for k,net in models.items():
        logits = net(x,z,q)
        require(logits.shape==(1,11,128,128) and torch.isfinite(logits).all(), "Invalid class logits")
        out[k] = F.interpolate(logits,(512,512),mode="bilinear",align_corners=False)[0].argmax(0).byte().numpy()
    return out


def evaluate(models,root,rows):
    require(len(rows)==1000 and all(r["split"]=="val" for r in rows), "Validation only")
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    require(len(groups)==500 and all(len(v)==2 for v in groups.values()), "Unmatched queries")
    for k,m in models.items():
        m.eval()
        (OUT/k).mkdir(exist_ok=True)
    frozen = checksum(OUT/"inference.json")
    vae,vision = base.encoder(),visual.encoder()
    records = {}
    stats = {k:defaultdict(Counter) for k in ARMS}
    for j,(tile,rs) in enumerate(groups.items(),1):
        visual.guard()
        a,b = rs
        require(a["mask"]==b["mask"] and a["group"]==b["group"] and a["foreground"]!=b["foreground"],
                "Unmatched evaluation tiles")
        marker = OUT/f"{tile}.json"
        if not marker.exists():
            maps = predict(models,base.images(root,[a]),vae,vision)
            for k,code in maps.items():
                save_png(OUT/k/f"{tile}.png",code)
            write(marker,dict(config=frozen,sha={k:checksum(OUT/k/f"{tile}.png") for k in ARMS}))
        meta = parse(marker)
        require(meta["config"]==frozen, "Wrong inference settings")
        output = {}
        for k in ARMS:
            path = OUT/k/f"{tile}.png"
            records[k+tile] = checksum(path)
            require(records[k+tile]==meta["sha"][k], "Changed prediction")
            with Image.open(path) as im:
                code = torch.from_numpy(np.array(im))
            require(code.shape==(512,512) and code.dtype==torch.uint8 and code.max()<=10, "Wrong class grid")
            output[k] = code
        y = torch.from_numpy(target(root,a))
        valid = y!=255
        for r in rs:
            label = r["foreground"]
            g = y==label
            for k,code in output.items():
                p = code==label
                c = stats[k][label]
                c.update(edge_counts(p,g,valid))
                c.update(n=1,empty=int(not g.any()),tp=int((p&g).sum()),
                         fp=int((p&~g&valid).sum()),fn=int((~p&g).sum()))
        if j==1 or j%20==0:
            status("validation",j,len(groups))
    require(len(records)==1500,"Missing predictions")
    write(OUT/"predictions.json",records)
    scores = {k:score_land(v) for k,v in stats.items()}
    write(OUT/"scores.json",dict(rows=scores,n=len(rows),unique=len(groups),plan=checksum(OUT/"plan.json"),
          weights=checksum(OUT/"epoch.pt"),index=checksum(OUT/"predictions.json")))
    status("complete",len(rows),len(rows),scores=checksum(OUT/"scores.json"),rows=scores)


def smoke(rows):
    chosen = []
    features = {}
    for i,r in enumerate(rows):
        path = visual.artifact(r).with_suffix(".json")
        if path.exists():
            info = parse(path)
            require(info["plan"]==CACHE and info["key"]==key(r),"Wrong training cache")
            features[key(r)] = info["sha"]
            chosen.append(i)
        if len(chosen)==BATCH:
            break
    require(len(chosen)==BATCH,"Need training fixtures")
    models,opts = initialize()
    ds = Pairs(rows,features,chosen)
    batch = next(iter(DataLoader(ds,batch_size=BATCH,num_workers=2)))
    losses = update(models,opts,batch,1)
    vision,vae = visual.encoder(),base.encoder()
    x,z,q,_ = batch
    require(np.array_equal(visual.encode(vision,x[:1]),q[0].numpy()),"Visual feature drift")
    for m in models.values():
        m.eval()
    outputs = predict(models,x[:1],vae,vision)
    require(set(outputs)==set(ARMS) and all(p.shape==(512,512) and p.max()<=10 for p in outputs.values()),
            "Missing training predictions")
    print("Training fixture",len(chosen),losses,flush=True)


def main(task):
    torch.set_num_threads(visual.THREADS)
    require(not torch.cuda.is_available() and task in ("prepare","run","smoke"), "CPU-only fusion study")
    OUT.mkdir(exist_ok=True,parents=True)
    visual.guard()
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = training("land")
        root,val = validation("land",rows)
        cfg = plan()
        if task=="smoke":
            smoke(rows)
            return
        manifest = OUT/"plan.json"
        if task=="prepare" and not manifest.exists():
            write(manifest,cfg)
        require(parse(manifest)==cfg, "Changed fusion plan")
        if task=="prepare":
            print("Ready",cfg["params"],checksum(manifest),flush=True)
            return
        status_file = OUT/"status.json"
        if status_file.exists() and parse(status_file)["stage"]=="complete":
            require(parse(status_file)["scores"]==checksum(OUT/"scores.json"), "Changed report")
            return
        models = train(rows,cfg)
        evaluate(models,root,val)


if __name__=="__main__":
    main(sys.argv[1])
