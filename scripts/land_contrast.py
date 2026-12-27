"""Matched experiments on the class balance of thin-region supervision."""
from contextlib import redirect_stdout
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

from qwen_rs.land_contrast import ARMS, loss
from qwen_rs.land_lines import narrow_regions, objective, THIN_WEIGHT
from scripts import land_lines as ref
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import DIGEST, ROOT, SAT_SHA, key, target, training, validation, write
from scripts.night import checksum, parse, require


OUT = ROOT/"land-contrast"
EPOCHS,STEPS,BATCH,LR = ref.EPOCHS,ref.STEPS,ref.BATCH,ref.LR
PARENT = "f237c4a9419080fd1bb6b3e59bca613d073f990374192f81b9a80dc23e511429"
REFERENCE = "1386dbe440a398a8f275ba98e7fa502cdf5cec469545eff5c77dc8087a622491"
CONTROLS = ("line_native","line_thin")


def guard():
    ref.guard()
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    cfg = ref.plan()
    require(parse(ref.OUT/"plan.json")==cfg and checksum(ref.OUT/"plan.json")==PARENT and
            checksum(ref.OUT/"verified.sha256")=="b3d83d9040cd9eefcf2d2b6009a79531ddf04ea5e5c183049f0b90e36df3771f"
            and checksum(ref.OUT/"audit.json")==REFERENCE,"Unverified line controls")
    files = ("scripts/land_contrast.py","qwen_rs/land_contrast.py","scripts/run_land_contrast.sh",
             "scripts/aligned_audit.py","scripts/land_detail_audit.py")
    return dict(cfg,arms=list(ARMS),design=["batch class mass","adjacent log odds"],
                controls=list(CONTROLS),primary="line_pair - line_native",parent=PARENT,reference=REFERENCE,
                loss="mass-normalized CE or CE plus narrow edge contrast",
                code={**cfg["code"],**{k:checksum(Path(k)) for k in files}})


def status(stage,n,total,**extra):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                 train=DIGEST,val=SAT_SHA,**extra))
    print(stage,n,total,flush=True)


def build(arm):
    require(arm in ARMS,"Invalid model")
    return ref.build("line_native")


def initialize():
    # Preserve architecture, random state and optimizer construction from the matched study.
    models,opts = ref.initialize()
    return tuple({k:items[old] for k,old in zip(ARMS,CONTROLS,strict=True)} for items in (models,opts))


def update(base,nets,opts,batch,fields,step,smoke):
    x,z,q,ys,s = batch
    require(torch.equal(ys[:,0]==255,ys[:,2]==255),"Unmatched region")
    with torch.no_grad():
        q,s = (v.float().contiguous(memory_format=torch.channels_last) for v in (q,s))
        frozen = ref.windows(base(x,z.float(),q,s),fields)
        rgb = ref.windows(x,fields)
        tiles = ref.windows(ys[:,2],fields)
        regions = [ref.windows(t,fields,True) for t in narrow_regions(tiles)]
        y = ref.windows(tiles,fields,True)
    losses = {}
    for k,net in nets.items():
        opt = opts[k]
        opt.param_groups[0]["lr"] = LR*min(1.,step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
        opt.zero_grad(set_to_none=True)
        logits = net(frozen,rgb)
        if step==1:
            require(torch.equal(logits,torch.nn.functional.interpolate(
                frozen,scale_factor=2,mode="bilinear",align_corners=False)),"Unexpected init")
        scores = ref.windows(logits,fields,True)
        obj = loss(k,scores,y,regions)
        if smoke:
            base_loss = objective(scores.detach(),y)
            if regions[0].any():
                require(abs(float(obj.detach()-base_loss))>1e-7,"Inactive auxiliary signal")
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses[k] = float(obj.detach())
    # Count class contributions to the original line loss before the static class weights.
    valid = y!=255
    n = int(valid.sum())
    hist = lambda mask: torch.bincount(y[mask].long(),minlength=11).numpy()
    counts = hist(valid)
    extra = sum(.5*THIN_WEIGHT*n*hist(r)/max(int(r.sum()),1) for r in regions)
    return losses,np.stack([counts,extra])


def check_pilot(state,base,batch,nets):
    x,z,q,_,s = batch
    sample = x[:1],z[:1].float(),q[:1].float(),s[:1].float()
    require(not base.training and all(p.grad is None for p in base.parameters()),"Trainable parent")
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"state.pt"
        torch.save(state,path)
        fresh,opts = initialize()
        require(ref.prior.load_state(path,fresh,opts,state["plan"],state["cache"])==(1,2),"Bad restore")
        for k,m in nets.items():
            require(not m.average and m.project[1].weight.grad.abs().sum()>0 and
                    m.head[1].weight.detach().abs().sum()>0,"Inactive detail correction")
            torch.testing.assert_close(fresh[k].state_dict(),m.state_dict(),atol=0,rtol=0)
            m.eval()
            fresh[k].eval()
        a,b = [ref.decode(base,ms,*sample) for ms in (nets,fresh)]
        require(all(np.array_equal(a[k],b[k]) for k in ARMS),"Changed forecast after restore")
    print("Checked training-only gradients, controls and restore",flush=True)


def train(rows,cfg,smoke):
    index = parse(ref.reg.scan.OUT/"private-index.json")
    binding = ref.dense.sealed(rows)[1]
    require(set(map(key,rows))==set(index) and len(rows)==len(index)==9100 and
            all(r["split"]=="train" for r in rows) and sum(r["accepted"] for r in index.values())==3177
            and binding==parse(ref.dense.OUT/"audit.json")["cache"],"Changed training features")
    nets,opts = initialize()
    base = ref.centered.load_model()
    path,marker = OUT/"epoch.pt",OUT/"inference.json"
    first = 0
    history = np.zeros((2,11),np.float64)
    if marker.exists():
        require(not smoke and parse(marker)==dict(weights=checksum(path),plan=checksum(OUT/"plan.json")),
                "Changing frozen weights")
    if path.exists():
        first,done = ref.prior.load_state(path,nets,opts,cfg,binding)
        history[:] = torch.load(path,map_location="cpu",weights_only=True)["mass"]
        require(not smoke and 1<=first<=EPOCHS and done==first*(STEPS//EPOCHS)
                and (first==EPOCHS or not marker.exists()),"Wrong step")
    with serial_adam():
        for ep in range(first,EPOCHS):
            order = np.random.default_rng(ref.reg.SEED+ep).permutation(len(rows))
            if smoke:
                order = np.array(sorted(order,key=lambda i:not index[key(rows[i])]["accepted"])[:2*BATCH])
            data = ref.reg.Inputs(rows,order,index,cfg["center"])
            loader = DataLoader(data,batch_size=BATCH,num_workers=0 if smoke else 3)
            require(len(loader)==(2 if smoke else STEPS//EPOCHS),"Different budget")
            for i,batch in enumerate(loader):
                guard()
                step = ep*len(loader)+i+1
                fields = (order[i*BATCH:(i+1)*BATCH]+ep)%4
                val,hist = update(base,nets,opts,batch,fields,step,smoke)
                history += hist
                if not smoke and (step==1 or step%50==0 or i+1==len(loader)):
                    status("train",step,STEPS,loss=val)
            state = dict(plan=cfg,cache=binding,epoch=ep+1,steps=step,mass=history.tolist(),
                         models={k:m.state_dict() for k,m in nets.items()},
                         opts={k:o.state_dict() for k,o in opts.items()})
            if smoke:
                check_pilot(state,base,batch,nets)
                return
            tmp = path.with_suffix(".tmp")
            torch.save(state,tmp)
            tmp.replace(path)
    if not marker.exists():
        write(marker,dict(plan=checksum(OUT/"plan.json"),weights=checksum(path)))
    return nets


def audit(root,rows,dest):
    torch.set_num_threads(2)
    state = torch.load(OUT/"epoch.pt",map_location="cpu",weights_only=True)
    previous = parse(ref.OUT/"audit.json")
    require(state["cache"]==previous["cache"]==ref.dense.sealed(training("land"))[1],"Feature drift")
    old,controls = checked(ref,ref.build,STEPS,PARENT)
    read,scores = checked(sys.modules[__name__],build,STEPS,checksum(OUT/"plan.json"))
    arms = (*CONTROLS,*ARMS)
    bands = {k:np.zeros((3,11,11),np.int64) for k in arms}
    images = {key(r):r for r in rows}

    def maps(tile):
        guard()
        original = old(tile)
        frozen = {**{k:original[k] for k in CONTROLS},**read(tile)}
        y = target(root,images[tile])
        valid = y!=255
        group = ref.locations.areas(y)[valid]*121+y[valid].astype(np.int64)*11
        for k,m in frozen.items():
            bands[k] += np.bincount(group+m[valid],minlength=363).reshape(3,11,11)
        return frozen

    report = compare_maps(OUT,root,rows,{**{k:controls[k] for k in CONTROLS},**scores},maps,
                          list(combinations(("tiles",*arms),2)))
    zones = {k:{z:m[i].tolist() for i,z in enumerate(ref.locations.ZONES)} for k,m in bands.items()}
    require(all(m.sum(0).tolist()==report["rows"][k]["matrix"] for k,m in bands.items())
            and all(previous["rows"][k]==report["rows"][k] and previous["zones"][k]==zones[k]
                    for k in CONTROLS),"Changing original grid")
    report.update(reference=REFERENCE,cache=state["cache"],plan=checksum(OUT/"plan.json"),zones=zones,
                  training_mass=state["mass"])
    gallery(rows,read,ARMS,report,dest/"private-gallery.json")
    report["gallery"] = checksum(dest/"private-gallery.json")
    write(dest/"audit.json",report)


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("prepare","run","check"),"CPU only")
    torch.set_num_threads(ref.dense.cache.THREADS)
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        rows = training("land")
        cfg,path = plan(),OUT/"plan.json"
        if action=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Changed plan")
        marker = dict(plan=checksum(path),n=2*BATCH)
        print("Plan",marker["plan"],flush=True)
        if action=="prepare" and not (OUT/"smoke.json").exists():
            train(rows,cfg,True)
            write(OUT/"smoke.json",marker)
        require(parse(OUT/"smoke.json")==marker,"Missing pilot")
        if action=="prepare":
            return
        root,val = validation("land",rows)
        require(set(map(key,rows)).isdisjoint(map(key,val)), "Tile overlap")
        if action=="run" and not (OUT/"audit.json").exists():
            if not (OUT/"status.json").exists() or parse(OUT/"status.json")["stage"]!="complete":
                nets = train(rows,cfg,False)
                ref.land_trial.evaluate(nets,root,val,OUT,ref.Forecast(nets,root),guard,status)
            audit(root,val,OUT)
        if action=="check":
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                audit(root,val,Path(tmp))
                for name in ("private-gallery.json","audit.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name),"Changed results")
            print("Replayed",checksum(OUT/"audit.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
