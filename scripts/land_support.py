"""Train a matched 2 x 2 study starting from a single, immutable edge decoder."""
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
from torch.utils.data import DataLoader

from qwen_rs.diagnostics import edge_counts
from scripts import land_fusion as fusion, land_detail as detail, map_aligned as base
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, training, validation, key, target, save_png, write
from scripts.map_specialist import score_land
from scripts.night import checksum, parse, require

from scripts import land_pyramid as parent, pyramid_predict as source

OUT = ROOT/"land-support-v2"
ARMS = ("resume","absent","sparse","both")
BATCH,EPOCHS,SEED = parent.BATCH,4,parent.SEED+parent.EPOCHS
STEPS = math.ceil(9100/BATCH)*EPOCHS
LR,REJECT,LOCAL,MIN_PIXELS = .0002,.4,.4,16


def auxiliary(logits,h):
    """Presence is measured on each training tile before any interpolation.

    Each entry in h is a count divided by four, even on incomplete 2x2 cells.
    The predicted area therefore also uses the fraction of valid pixels.
    """
    p = logits.softmax(1)[:,1:]
    valid = h.sum(1,keepdim=True)
    g = h[:,1:]
    area = g.sum((2,3))
    absent = (area==0)[:,:,None,None]
    bad = (p*absent).sum(1,keepdim=True)
    # The CPU image can crash inside large multi-threaded elementwise log kernels.
    # Use the same scalar objective and restore the convolution thread budget.
    workers = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        penalty = (1-bad).clamp_min(1e-6).log()
    finally:
        torch.set_num_threads(workers)
    rejection = -(valid*penalty).sum()/valid.sum().clamp_min(.25)
    present = 4*area>=MIN_PIXELS
    overlap = (p*g).sum((2,3))
    dice = 1-(2*overlap+1)/((p*valid).sum((2,3))+area+1)
    local = (dice*present).sum()/present.sum().clamp_min(1)
    return rejection,local


def objective(logits,h,arm):
    require(arm in ARMS,"Unknown loss")
    loss = detail.objective(logits,h,True)
    if arm!="resume":
        rejection,local = auxiliary(logits,h)
        if arm in ("absent","both"):
            loss = loss+REJECT*rejection
        if arm in ("sparse","both"):
            loss = loss+LOCAL*local
    return loss


def guard():
    parent.guard()
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    require(checksum(parent.OUT/"audit.json")==source.AUDIT and
            parse(parent.OUT/"audit.json")["weights"]==source.WEIGHTS,"Changed source")
    config = parent.plan()
    require(config==parse(parent.OUT/"plan.json"),"Changed parent plan")
    source.load_model()
    code = {path:checksum(Path(path)) for path in ("scripts/land_support.py","scripts/pyramid_predict.py")}
    return dict(config,arms=list(ARMS),reference=source.AUDIT,source=source.WEIGHTS,
                epochs=EPOCHS,steps=STEPS,seed=SEED,lr=LR,warmup=100,init="edge",focal=0.,
                reject=REJECT,local=LOCAL,min_pixels=MIN_PIXELS,log_threads=1,
                code={**config["code"],**code})


def status(stage,n,total,**extra):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                  train=DIGEST,val=SAT_SHA,**extra))
    print(stage,n,total,flush=True)


def initialize():
    torch.manual_seed(SEED)
    initial = source.load_model().train().requires_grad_(True)
    nets = {k:copy.deepcopy(initial) for k in ARMS}
    opts = {k:torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=.01) for k,m in nets.items()}
    return nets,opts


def update(nets,opts,batch,step):
    x,z,q,y = batch
    h = detail.histogram(y)
    q = q.float().contiguous(memory_format=torch.channels_last)
    z = z.float()
    losses = {}
    for k,net in nets.items():
        opt = opts[k]
        opt.param_groups[0]["lr"] = LR*min(1.,step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
        opt.zero_grad(set_to_none=True)
        loss = objective(net(x,z,q),h,k)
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
            maps = parent.predict(nets,base.images(root,[a]),vae,vision)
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
    require(len(records)==len(ARMS)*500,"Missing maps")
    write(OUT/"predictions.json",records)
    results = {k:score_land(v) for k,v in stats.items()}
    write(OUT/"scores.json",dict(rows=results,n=len(rows),unique=len(items),plan=checksum(OUT/"plan.json"),
          weights=checksum(OUT/"epoch.pt"),index=checksum(OUT/"predictions.json")))
    status("complete",len(rows),len(rows),scores=checksum(OUT/"scores.json"),rows=results)


def audit(root,rows):
    torch.set_num_threads(2)
    read,prior = checked(parent,lambda _:parent.Pyramid(),parent.STEPS,source.PLAN)
    new,arms = checked(sys.modules[__name__],lambda _:parent.Pyramid(),STEPS,checksum(OUT/"plan.json"))
    controls = dict(edge=prior["edge"],**arms)
    def all_maps(tile):
        guard()
        return dict(edge=read(tile)["edge"],**new(tile))
    summary = compare_maps(OUT,root,rows,controls,all_maps,list(combinations(["tiles",*controls],2)))
    summary["reference"] = source.AUDIT
    require(summary["rows"]["edge"]==parse(parent.OUT/"audit.json")["rows"]["edge"],"Changed benchmark")
    gallery(rows,new,ARMS,summary,OUT/"private-gallery.json")
    write(OUT/"audit.json",summary)
    print("Verified",checksum(OUT/"audit.json"),flush=True)


def smoke(rows):
    ids = np.random.default_rng(SEED).permutation(len(rows))[:4*BATCH]
    batches = DataLoader(fusion.Pairs(rows,fusion.index(rows),ids),batch_size=BATCH,num_workers=3,prefetch_factor=2)
    nets,opts = initialize()
    for net in nets.values():
        require(net.training and all(v.requires_grad for v in net.parameters()),"Decoder is frozen")
    with serial_adam():
        for step,batch in enumerate(batches,1):
            print("Training fixture",step,update(nets,opts,batch,step),flush=True)
    for m in nets.values():
        m.eval()
    x,z,q,_ = batch
    vision,vae = fusion.visual.encoder(),base.encoder()
    require(np.array_equal(fusion.visual.encode(vision,x[:1]),q[0].numpy()),"Feature drift")
    predictions = parent.predict(nets,x[:1],vae,vision)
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
