"""Matched soft-IoU supervision and negative distance weighting on the native boundary decoder."""
from collections import defaultdict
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

from qwen_rs.land_contrast import loss as previous_loss
from qwen_rs.land_overlap import ARMS, RADIUS, SCALE, loss, neighborhood, supervision
from qwen_rs.land_lines import narrow_regions
from scripts import land_lines as ref, land_contrast as prior, land_error_distance as distances
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import DIGEST, ROOT, SAT_SHA, LABELS, key, target, training, validation, write
from scripts.night import checksum, parse, require


OUT = ROOT/"land-overlap"
EPOCHS,STEPS,BATCH,LR = ref.EPOCHS,ref.STEPS,ref.BATCH,ref.LR
PARENT = distances.PRIOR
REFERENCE = "83f47f44adf11b4a12e74d8c632a0147b3214c915bdc7ee53ae04c001d466275"
DISTANCE = "817c4a7d60666cbd9715fe47d3ff098f0131ec3de6eaf8718f519b9550c6807a"
CONTROL = "line_pair"


def guard():
    prior.guard()
    require(not (OUT/"stop").exists(), "Paused")


def plan():
    cfg = prior.plan()
    require(parse(prior.OUT/"plan.json")==cfg and checksum(prior.OUT/"plan.json")==PARENT and
            checksum(prior.OUT/"verified.sha256")=="f5da427e9a288615ce1828cb4bf89298e31901795d1f8f95e5820c43ba816eff"
            and checksum(prior.OUT/"audit.json")==REFERENCE, "Unverified edge control")
    files = ("scripts/land_overlap.py", "qwen_rs/land_overlap.py", "scripts/run_land_overlap.sh",
             "scripts/land_error_distance.py")
    return dict(cfg, arms=list(ARMS), design=["uniform negatives", "double distant, renormalize by class"],
                controls=[CONTROL], primary="iou_far - iou_flat", parent=PARENT, reference=REFERENCE,
                loss="line_pair plus soft IoU on classes 1..7 present in batch", overlap_scale=SCALE,
                distance=RADIUS, diagnostic=DISTANCE,
                code={**cfg["code"], **{k:checksum(Path(k)) for k in files}})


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
    models,opts = prior.initialize()
    return tuple({k:items[old] for k,old in zip(ARMS,prior.ARMS,strict=True)} for items in (models,opts))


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
        near = ref.windows(neighborhood(tiles),fields,True)
        masks = supervision(y,near)
        pos,negative,adjusted = masks
        n = negative.sum((0,2,3))
        require(torch.allclose(n.float(),adjusted.sum((0,2,3)),rtol=1e-5,atol=1e-3),
                "Negative weights changed total mass")
        by_class = torch.stack((pos.sum((0,2,3)), n, (negative & ~near).sum((0,2,3))))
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
        obj = loss(k,scores,y,regions,masks)
        if smoke and pos.any():
            previous = previous_loss(CONTROL,scores.detach(),y,regions)
            require(float(obj.detach()) > float(previous),"Inactive auxiliary loss")
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses[k] = float(obj.detach())
    return losses,by_class.numpy()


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
    require(not torch.equal(nets[ARMS[0]].head[1].weight,nets[ARMS[1]].head[1].weight),
            "Distance weighting inactive")
    print("Checked gradients, matched controls, and reload on training data",flush=True)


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
    history = np.zeros((3,7),np.int64)
    if marker.exists():
        require(not smoke and parse(marker)==dict(weights=checksum(path),plan=checksum(OUT/"plan.json")),
                "Changing frozen weights")
    if path.exists():
        first,done = ref.prior.load_state(path,nets,opts,cfg,binding)
        history[:] = torch.load(path,map_location="cpu",weights_only=True)["pixels"]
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
            state = dict(plan=cfg,cache=binding,epoch=ep+1,steps=step,pixels=history.tolist(),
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
    previous = parse(prior.OUT/"audit.json")
    require(state["cache"]==previous["cache"]==ref.dense.sealed(training("land"))[1], "Feature drift")
    hist = np.asarray(state["pixels"])
    require(hist.shape==(3,7) and (hist>0).all() and (hist[2]<hist[1]).all() and
            np.ptp(hist[0]+hist[1])==0 and hist[0,0]+hist[1,0]<=9100*512*512, "Wrong training support")
    require(checksum(distances.OUT/"audit.json")==DISTANCE, "Changed distance reference")
    baseline = parse(distances.OUT/"audit.json")["rows"][CONTROL]["classes"]
    old,controls = checked(prior,prior.build,STEPS,PARENT)
    read,scores = checked(sys.modules[__name__],build,STEPS,checksum(OUT/"plan.json"))
    arms = (CONTROL,*ARMS)
    counts = {k:np.zeros((11,9),np.int64) for k in arms}
    paired = defaultdict(list)
    for r in rows:
        paired[key(r)].append(r)

    def maps(tile):
        guard()
        frozen = {CONTROL:old(tile)[CONTROL],**read(tile)}
        y = target(root,paired[tile][0])
        for item in paired[tile]:
            j = item["foreground"]
            g = y==j
            near = distances.proximity(g)
            for k,pred in frozen.items():
                counts[k][j] += distances.measure(g,(pred==j)&(y!=255),near)
        return frozen

    report = compare_maps(OUT,root,rows,{CONTROL:controls[CONTROL],**scores},maps,
                          list(combinations(("tiles",*arms),2)))
    require(previous["rows"][CONTROL]==report["rows"][CONTROL] and len(report["effects"])==6,
            "Changed edge control")
    errors = {}
    for k in arms:
        errors[k] = {}
        for j,name in enumerate(LABELS[1:],1):
            c = report["rows"][k]["counts"][name]
            a = distances.summary(counts[k][j])
            require(c["n"]==100 and c["empty"]==20 and c["tp"]==a["tp"] and
                    c["fp"]==sum(a["fp"]) and c["empty_fp"]==a["fp"][3] and c["fn"]==sum(a["fn"])
                    and (k!=CONTROL or a==baseline[name]), "Unmatched distance accounting")
            errors[k][name] = dict(fp=a["fp"],fn=a["fn"])
    report.update(reference=REFERENCE,cache=state["cache"],plan=checksum(OUT/"plan.json"),errors=errors,
                  training_pixels=hist.tolist(),diagnostic=DISTANCE,bins=list(distances.BINS))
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
