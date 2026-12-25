"""Matched high-resolution RGB maps with fixed Qwen and FLUX VAE features, isolated CPU study."""
from collections import Counter, defaultdict
import copy
import fcntl
from itertools import combinations
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from qwen_rs.diagnostics import edge_counts
from scripts import land_fusion as fusion, land_detail as detail, map_aligned as base
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DATA, DIGEST, SAT_SHA, training, validation, key, target, save_png, write
from scripts.map_specialist import score_land
from scripts.night import checksum, parse, require

OUT = ROOT/"land-pyramid-v2"
ARMS = ("fine","edge","focal")
BATCH,EPOCHS,SEED,STEPS = fusion.BATCH,fusion.EPOCHS,fusion.SEED,fusion.STEPS
PARENT_PLAN = "e168afb59198cb9df9c4ab3b7c05ede42d2348c38a460e878704d882c7419a22"
PARENT_AUDIT = "cdd489fecf2799a25599d9de4bab012345d8ced4a0acfdbf83425a5e2cb22493"
FOCAL = .3


class Pyramid(fusion.Fusion):
    """The identical joint projection, with the existing context pyramid and stride-two output."""
    def __init__(self):
        super().__init__("joint")
        self.core = detail.LandDecoder()
        self.core.low[0] = detail.conv(112,48,1)


def objective(logits,h,arm):
    require(arm in ARMS,"Unknown loss")
    loss = detail.objective(logits,h,arm!="fine")
    if arm=="focal":
        # Give more weight to confident mistakes only where all four labels agree.
        one = h==1
        logp = logits.log_softmax(1)
        # Avoid the separate threaded exp kernel on this CPU image.
        p = logits.softmax(1)
        focal = -((1-p).square()*logp*one).sum()/one.sum().clamp_min(1)
        loss = loss+FOCAL*focal
    return loss


def guard():
    fusion.visual.guard()
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    audit = parse(ROOT/"land-fusion-audit.json")
    require(checksum(ROOT/"land-fusion-audit.json")==PARENT_AUDIT and
            checksum(fusion.OUT/"plan.json")==PARENT_PLAN and parse(fusion.OUT/"plan.json")==fusion.plan()
            and audit["weights"]==checksum(fusion.OUT/"epoch.pt") and
            audit["scores"]==checksum(fusion.OUT/"scores.json"),"Changed comparison")
    fusion.index(training('land'))
    return dict(train=DIGEST,val=SAT_SHA,reference=PARENT_AUDIT,arms=list(ARMS),seed=SEED,
                epochs=EPOCHS,batch=BATCH,steps=STEPS,threads=fusion.visual.THREADS,torch=str(torch.__version__),
                params=sum(p.numel() for p in Pyramid().parameters()),stride=2,edge=detail.WEIGHT,
                focal=FOCAL,gamma=2,update_threads=1,qwen=checksum(fusion.visual.OUT/"index.json"),
                vae=checksum(base.OUT/"index.json"),code={path:checksum(Path(path)) for path in (
                    "scripts/land_pyramid.py","scripts/land_fusion.py","scripts/land_detail.py",
                    "scripts/cpu_adam.py","scripts/land_detail_audit.py","scripts/aligned_audit.py",
                    "scripts/map_data.py","scripts/map_specialist.py","scripts/extension_scores.py",
                    "qwen_rs/diagnostics.py")})


def status(stage,n,total,**extra):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                  train=DIGEST,val=SAT_SHA,**extra))
    print(stage,n,total,flush=True)


def initialize():
    torch.manual_seed(SEED)
    initial = Pyramid().to(memory_format=torch.channels_last)
    nets = {k:copy.deepcopy(initial) for k in ARMS}
    opts = {k:torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01) for k,m in nets.items()}
    return nets,opts


def update(nets,opts,batch,step):
    x,z,q,y = batch
    h = detail.histogram(y)
    q = q.float().contiguous(memory_format=torch.channels_last)
    z = z.float()
    losses = {}
    for k,net in nets.items():
        opt = opts[k]
        opt.param_groups[0]["lr"] = .001*min(1.,step/150)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
        opt.zero_grad(set_to_none=True)
        loss = objective(net(x,z,q),h,k)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses[k] = float(loss.detach())
    return losses


def train(rows,cfg):
    path = OUT/"epoch.pt"
    marker = OUT/"inference.json"
    nets,opts = initialize()
    index = fusion.index(rows)
    first = 0
    if marker.exists():
        require(parse(marker)==dict(weights=checksum(path),plan=checksum(OUT/"plan.json")),"Frozen weights changed")
    if path.exists():
        state = torch.load(path,map_location="cpu",weights_only=True)
        first = state["epoch"]
        require(state["plan"]==cfg and 1<=first<=EPOCHS and (not marker.exists() or first==EPOCHS),
                "Wrong checkpoint")
        for k in ARMS:
            nets[k].load_state_dict(state["models"][k],strict=True)
            opts[k].load_state_dict(state["opts"][k])
    with serial_adam():
        for ep in range(first,EPOCHS):
            order = np.random.default_rng(SEED+ep).permutation(len(rows))
            ds = fusion.Pairs(rows,index,order)
            batches = DataLoader(ds,batch_size=BATCH,num_workers=3,prefetch_factor=2)
            require(len(batches)*EPOCHS==STEPS,"Wrong schedule")
            for i,batch in enumerate(batches):
                guard()
                step = ep*len(batches)+i+1
                losses = update(nets,opts,batch,step)
                if step==1 or step%50==0 or i+1==len(batches):
                    status("train",step,STEPS,loss=losses)
            tmp = OUT/"epoch.tmp"
            torch.save(dict(plan=cfg,epoch=ep+1,models={k:m.state_dict() for k,m in nets.items()},
                       opts={k:o.state_dict() for k,o in opts.items()}),tmp)
            tmp.replace(path)
    if not marker.exists():
        write(marker,dict(weights=checksum(path),plan=checksum(OUT/"plan.json")))
    return nets


@torch.inference_mode()
def predict(nets,x,vae,vision):
    z = base.encode(vae,x).half().float()
    q = torch.from_numpy(fusion.visual.encode(vision,x))[None].float().contiguous(memory_format=torch.channels_last)
    result = {}
    for k,net in nets.items():
        logits = net(x,z,q)
        require(logits.shape==(1,11,256,256) and torch.isfinite(logits).all(),"Invalid logits")
        result[k] = F.interpolate(logits,(512,512),mode="bilinear",align_corners=False)[0].argmax(0).byte().numpy()
    return result


def evaluate(nets,root,rows):
    items = defaultdict(list)
    for r in rows:
        items[key(r)].append(r)
    require(len(rows)==1000 and len(items)==500 and all(r["split"]=="val" for r in rows),
            "Invalid validation data")
    for k,m in nets.items():
        m.eval()
        (OUT/k).mkdir(exist_ok=True)
    frozen = checksum(OUT/"inference.json")
    records = {}
    stats = {k:defaultdict(Counter) for k in ARMS}
    vae = vision = None
    for i,(tile,rs) in enumerate(items.items(),1):
        guard()
        a,b = rs
        require(a["mask"]==b["mask"] and a["group"]==b["group"] and a["foreground"]!=b["foreground"],
                "Wrong pair of instructions")
        marker = OUT/f"{tile}.json"
        if not marker.exists():
            if vae is None:
                vae,vision = base.encoder(),fusion.visual.encoder()
            maps = predict(nets,base.images(root,[a]),vae,vision)
            for k,m in maps.items():
                save_png(OUT/k/f"{tile}.png",m)
            write(marker,dict(config=frozen,sha={k:checksum(OUT/k/f"{tile}.png") for k in ARMS}))
        meta = parse(marker)
        require(meta["config"]==frozen,"Different inference weights")
        output = {}
        for k in ARMS:
            path = OUT/k/f"{tile}.png"
            records[k+tile] = checksum(path)
            require(meta["sha"][k]==records[k+tile],"Wrong grid digest")
            with Image.open(path) as im:
                code = torch.from_numpy(np.array(im))
            require(code.shape==(512,512) and code.dtype==torch.uint8 and code.max()<=10,"Invalid map")
            output[k] = code
        y = torch.from_numpy(target(root,a))
        valid = y!=255
        for r in rs:
            label = r["foreground"]
            g = y==label
            for k,m in output.items():
                p = m==label
                stats[k][label].update(edge_counts(p,g,valid))
                stats[k][label].update(n=1,empty=int(not g.any()),tp=int((p&g).sum()),
                    fp=int((p&~g&valid).sum()),fn=int((~p&g).sum()))
        if i==1 or i%20==0:
            status("validation",i,len(items))
    require(len(records)==1500,"Missing maps")
    write(OUT/"predictions.json",records)
    results = {k:score_land(v) for k,v in stats.items()}
    write(OUT/"scores.json",dict(rows=results,n=len(rows),unique=len(items),plan=checksum(OUT/"plan.json"),
          weights=checksum(OUT/"epoch.pt"),index=checksum(OUT/"predictions.json")))
    status("complete",len(rows),len(rows),scores=checksum(OUT/"scores.json"),rows=results)


def audit(root,rows):
    torch.set_num_threads(2)
    read,prior = checked(fusion,fusion.Fusion,fusion.STEPS,PARENT_PLAN)
    new,arms = checked(sys.modules[__name__],lambda _:Pyramid(),STEPS,checksum(OUT/"plan.json"))
    controls = dict(joint=prior["joint"],**arms)
    def all_maps(tile):
        guard()
        return dict(joint=read(tile)["joint"],**new(tile))
    summary = compare_maps(OUT,root,rows,controls,all_maps,list(combinations(["tiles",*controls],2)))
    summary["reference"] = PARENT_AUDIT
    gallery(rows,new,ARMS,summary,OUT/"private-gallery.json")
    write(OUT/"audit.json",summary)
    print("Verified",checksum(OUT/"audit.json"),flush=True)


def smoke(rows):
    ids = np.random.default_rng(SEED).permutation(len(rows))[:10*BATCH]
    batches = DataLoader(fusion.Pairs(rows,fusion.index(rows),ids),batch_size=BATCH,num_workers=3,prefetch_factor=2)
    nets,opts = initialize()
    with serial_adam():
        for step,batch in enumerate(batches,1):
            print("Training fixture",step,update(nets,opts,batch,step),flush=True)
    for m in nets.values():
        m.eval()
    x,z,q,_ = batch
    vision,vae = fusion.visual.encoder(),base.encoder()
    require(np.array_equal(fusion.visual.encode(vision,x[:1]),q[0].numpy()),"Feature drift")
    predictions = predict(nets,x[:1],vae,vision)
    require(set(predictions)==set(ARMS),"Missing smoke predictions")
    print("Passed training-only smoke",flush=True)


def main(task):
    torch.set_num_threads(fusion.visual.THREADS)
    require(__debug__ and not torch.cuda.is_available() and task in ("prepare","smoke","run"),"CPU only")
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        rows = training("land")
        base_root,val = validation("land",rows)
        cfg = plan()
        path = OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Plan drift")
        print("Plan",checksum(path),cfg["params"],flush=True)
        if task=="smoke":
            smoke(rows)
        if task=="run":
            final = OUT/"audit.json"
            if final.exists():
                require(parse(final)["scores"]==checksum(OUT/"scores.json"),"Changed results")
                return
            if not (OUT/"status.json").exists() or parse(OUT/"status.json")["stage"]!="complete":
                evaluate(train(rows,cfg),base_root,val)
            audit(base_root,val)


if __name__=="__main__":
    main(sys.argv[1])
