"""Can a sharper or SAM-conditioned map guide prevent FLUX.2 VAE palette mixing?"""
from collections import Counter
from contextlib import redirect_stdout
import copy
import fcntl
from io import StringIO
from itertools import combinations
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from qwen_rs import code_loss
from qwen_rs.palette_guidance import GUIDES, condition
from scripts import centered_land_predict as center, code_predict, land_code_loss as base
from scripts import land_latent as origin, land_registration as reg, land_trial
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, save_png, target, validation, write
from scripts.night import checksum, parse, require


OUT = ROOT / "palette-guidance-v3"
REFERENCE = "bf75b1d9072157df5028d2b82008309b6c3621cec7b8a2a26089696766ce723b"
CENTER = "405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee"
CONTROL = "code_boundary"
ARMS = tuple(k for k in GUIDES if k != CONTROL)
PAIRS = tuple(combinations(GUIDES,2)) + tuple(("to_center",k) for k in GUIDES)
BATCH, EPOCHS, STEPS, SEED = base.BATCH, base.EPOCHS, base.STEPS, base.SEED


def guard():
    base.guard()
    reg.guard()
    require(not (OUT/"stop").exists(), "Paused")


def build(name):
    require(name in ARMS, "Unknown map head")
    return origin.build().offset


def plan():
    cfg = base.plan()
    sam = reg.plan()
    require(parse(base.OUT/"plan.json")==cfg and checksum(base.OUT/"plan.json")==code_predict.PLAN and
            checksum(base.OUT/"audit.json")==REFERENCE and checksum(base.OUT/"epoch.pt")==code_predict.WEIGHTS and
            parse(reg.OUT/"plan.json")==sam and checksum(reg.OUT/"plan.json")==center.PLAN and
            checksum(reg.OUT/"audit.json")==CENTER and checksum(reg.OUT/"epoch.pt")==center.WEIGHTS,
            "Changed control or SAM guide")
    code = {p:checksum(Path(p)) for p in ("scripts/palette_guidance.py","scripts/run_palette_guidance.sh",
            "qwen_rs/palette_guidance.py","scripts/centered_land_predict.py","scripts/code_predict.py",
            "scripts/land_detail_audit.py","scripts/aligned_audit.py")}
    return dict(train=DIGEST,val=SAT_SHA,init=cfg["init"],reference=REFERENCE,registration=CENTER,
                parent=code_predict.PLAN,center=center.PLAN,arms=list(ARMS),pairs=list(map(list,PAIRS)),
                guides={k:list(v) for k,v in GUIDES.items()},epochs=EPOCHS,batch=BATCH,steps=STEPS,
                seed=SEED,params=cfg["params"],lr=base.HEAD_LR,boundary_weight=code_loss.BOUNDARY_WEIGHT,
                code={**cfg["code"],**sam["code"],**code},torch=str(torch.__version__),threads=cfg["threads"])


def status(stage,n,total,**kw):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                  train=DIGEST,val=SAT_SHA,**kw))
    print(stage,n,total,flush=True)


class Inputs(origin.Inputs):
    def __init__(self,rows,index,order,labels,features):
        super().__init__(rows,index,order,labels)
        self.sam_features = features

    def __getitem__(self,j):
        row = self.rows[int(self.ids[j])]
        return (*super().__getitem__(j),center.dense.cache.load(row,self.sam_features[key(row)]))


@torch.no_grad()
def signals(net,sam,x,z,q,s):
    local = F.pixel_unshuffle(F.avg_pool2d(x,2),4)
    vision = F.interpolate(net.backbone.project(q),(64,64),mode="bilinear",align_corners=False)
    fused = torch.cat((local,z/3,vision),1).contiguous(memory_format=torch.channels_last)
    guides = dict(original=net.backbone.core(fused),centered=sam(x,z,q,s))
    return guides,net.anchors,z,vision


def heads_and_opts(net):
    heads = {k:copy.deepcopy(net.offset).train().requires_grad_(True) for k in ARMS}
    return heads,{k:torch.optim.AdamW(m.parameters(),lr=base.HEAD_LR,weight_decay=.01) for k,m in heads.items()}


def restore(path,cfg,binding,heads,opts):
    state = torch.load(path,map_location="cpu",weights_only=True)
    ep = state["epoch"]
    require(state["plan"]==cfg and state["cache"]==binding and 1<=ep<=EPOCHS and
            set(state["models"])==set(state["opts"])==set(ARMS), "Unexpected checkpoint")
    for k,head in heads.items():
        head.load_state_dict(state["models"][k],strict=True)
        opts[k].load_state_dict(state["opts"][k])
        steps = [float(t["step"]) for t in opts[k].state.values()]
        require(steps==[state["steps"]]*len(list(head.parameters())) and
                all(torch.isfinite(p).all() for p in head.state_dict().values()), "Invalid trained state")
    return ep,state["steps"]


def train(net,sam,rows,cfg,pilot=False):
    require(len(rows)==9100 and all(r["split"]=="train" for r in rows), "Training data only")
    torch.manual_seed(SEED)
    index = origin.fusion.index(rows)
    labels = parse(origin.cache.OUT/"index.json")
    features,seal = center.dense.sealed(rows)
    binding = dict(labels=origin.binding(),sam=seal)
    require(seal==parse(center.dense.OUT/"audit.json")["cache"], "Different SAM inputs")
    heads,opts = heads_and_opts(net)
    path = OUT/"epoch.pt"
    first = 0
    if not pilot and path.exists():
        first,n = restore(path,cfg,binding,heads,opts)
        require(n==first*(STEPS//EPOCHS), "Wrong saved step")
    with serial_adam():
        for ep in range(first,EPOCHS):
            order = np.random.default_rng(SEED+ep).permutation(len(rows))
            ds = Inputs(rows,index,order[:2*BATCH] if pilot else order,labels,features)
            batches = DataLoader(ds,batch_size=BATCH,num_workers=0 if pilot else 3)
            require(len(batches)==(2 if pilot else STEPS//EPOCHS), "Unexpected training steps")
            for i,(x,z,q,y,goal,s) in enumerate(batches):
                guard()
                step = ep*len(batches)+i+1
                z = z.float()
                q = q.float().contiguous(memory_format=torch.channels_last)
                s = s.float().contiguous(memory_format=torch.channels_last)
                args = signals(net,sam,x,z,q,s)
                if pilot:
                    torch.testing.assert_close(condition(CONTROL,*args),base.features(net,x,z,q),rtol=0,atol=0)
                masks = code_loss.supervision(origin.parent.detail.histogram(y))
                scale = min(1.,step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
                losses = {}
                for k,head in heads.items():
                    anchor,patch = condition(k,*args)
                    loss = code_loss.objective(CONTROL,None,anchor+head(patch),goal.float(),masks)
                    losses[k] = base.optimize(head,opts[k],loss,base.HEAD_LR*scale)
                if pilot:
                    require(len(set(losses.values()))==len(ARMS), "No effect on training")
                elif step==1 or step%50==0 or i+1==len(batches):
                    status("train",step,STEPS,loss=losses)
            state = dict(plan=cfg,epoch=ep+1,steps=step,cache=binding,
                         models={k:m.state_dict() for k,m in heads.items()},
                         opts={k:o.state_dict() for k,o in opts.items()})
            if pilot:
                with TemporaryDirectory() as temp:
                    p = Path(temp)/"pilot.pt"
                    torch.save(state,p)
                    fresh,optim = heads_and_opts(net)
                    require(restore(p,cfg,binding,fresh,optim)==(1,2), "Reload failed")
                    require(all(not v.requires_grad and v.grad is None for m in (net,sam) for v in m.parameters()),
                            "Frozen network changed")
                    for k,m in fresh.items():
                        torch.testing.assert_close(m.state_dict(),heads[k].state_dict(),rtol=0,atol=0)
                    codec = origin.vae.encoder()
                    maps,raw = render(net,sam,fresh,codec,x[:1],z[:1],q[:1],s[:1])
                    require(set(maps)==set(ARMS) and all(np.array_equal(maps[k],origin.cache.colors(raw[k])[0])
                            for k in ARMS), "Bad map decoding")
                    print("Verified frozen guides, matched inputs, two updates, reload and RGB readback",flush=True)
                return
            tmp = path.with_suffix(".tmp")
            torch.save(state,tmp)
            tmp.replace(path)
    write(OUT/"inference.json",dict(plan=checksum(OUT/"plan.json"),weights=checksum(path)))


@torch.inference_mode()
def render(net,sam,heads,codec,x,z,q,s):
    args = signals(net,sam,x,z,q,s)
    raw = {}
    for k,head in heads.items():
        anchor,patch = condition(k,*args)
        raw[k] = origin.cache.decode(codec,anchor+head.eval()(patch))
    return {k:origin.cache.colors(v)[0] for k,v in raw.items()},raw


class Forecast(center.dense.Forecast):
    def __init__(self,net,sam,heads,root):
        super().__init__(heads,root)
        self.net,self.sam = net,sam
        (OUT/"rgb").mkdir(exist_ok=True)

    @torch.inference_mode()
    def __call__(self,images):
        features = self.features(images)
        maps,raw = render(self.net,self.sam,self.nets,self.models[1],*features)
        tile = key(dict(images=images))
        hashes = {}
        for k,a in raw.items():
            p = OUT/"rgb"/(tile+"-"+k+".png")
            save_png(p,a)
            hashes[k] = checksum(p)
        write(OUT/"rgb"/(tile+".json"),dict(config=checksum(OUT/"inference.json"),hashes=hashes))
        return maps


def audit(root,rows,dest):
    torch.set_num_threads(2)
    read,scores = checked(sys.modules[__name__],build,STEPS,checksum(OUT/"plan.json"))
    prior,refs = checked(base,base.build,STEPS,code_predict.PLAN)
    original,controls = checked(reg,reg.build,STEPS,center.PLAN)
    binding = dict(labels=origin.binding(),sam=center.dense.sealed(origin.cache.checked_rows())[1])
    require(torch.load(OUT/"epoch.pt",map_location="cpu",weights_only=True)["cache"]==binding,
            "Changed input features")
    ids = {key(r):r for r in rows}
    marker = checksum(OUT/"inference.json")
    edits = {k:Counter() for k in ARMS}
    records = {}

    def collect(tile):
        guard()
        maps = read(tile)
        baseline = maps[CONTROL] = prior(tile)[CONTROL]
        maps["to_center"] = original(tile)["to_center"]
        path = OUT/"rgb"/(tile+".json")
        records[tile] = checksum(path)
        meta = parse(path)
        require(meta["config"]==marker, "Changed prediction")
        y = target(root,ids[tile])
        valid = y!=255
        hist = origin.parent.detail.histogram(torch.from_numpy(y)[None])
        edge = origin.parent.detail.band(hist)
        band = F.interpolate(edge.float(),scale_factor=2,mode="nearest")[0,0].bool().numpy() & valid
        for k,stats in edits.items():
            f = OUT/"rgb"/(tile+"-"+k+".png")
            require(checksum(f)==meta["hashes"][k], "Changed RGB")
            with Image.open(f) as im:
                pred,near = origin.cache.colors(np.array(im))
            require(np.array_equal(pred,maps[k]), "Color assignments changed")
            diff = valid & (pred!=baseline)
            stats.update(valid=int(valid.sum()),near=int((near&valid).sum()),changed=int(diff.sum()),
                         corrected=int((diff&(pred==y)).sum()),damaged=int((diff&(baseline==y)).sum()),
                         wrong=int((valid&(pred!=y)).sum()),band=int(band.sum()),
                         band_wrong=int((band&(pred!=y)).sum()),band_before=int((band&(baseline!=y)).sum()))
        return maps

    runs = {CONTROL:refs[CONTROL],"to_center":controls["to_center"],**scores}
    report = compare_maps(OUT,root,rows,runs,collect,PAIRS)
    ref = parse(base.OUT/"audit.json")
    require(report["rows"][CONTROL]==ref["rows"][CONTROL] and
            report["rows"]["to_center"]==parse(reg.OUT/"audit.json")["rows"]["to_center"] and
            len(report["effects"])==len(PAIRS) and len(records)==500,"Changed validation")
    for k,t in edits.items():
        m = np.array(report["rows"][k]["matrix"])
        require(t["valid"]==m.sum() and t["wrong"]==m.sum()-np.trace(m) and
                t["wrong"]==ref["edits"][CONTROL]["wrong"]+t["damaged"]-t["corrected"] and
                t["band_before"]==ref["edits"][CONTROL]["band_wrong"], "Map totals disagree")
    gallery(rows,read,ARMS,report,dest/"private-gallery.json")
    write(dest/"rgb-index.json",records)
    report.update(plan=checksum(OUT/"plan.json"),cache=binding,reference=REFERENCE,registration=CENTER,
                  edits=edits,colors=checksum(dest/"rgb-index.json"),gallery=checksum(dest/"private-gallery.json"))
    write(dest/"audit.json",report)


def main(task):
    torch.set_num_threads(origin.cache.THREADS)
    require(__debug__ and not torch.cuda.is_available() and task in ("prepare","train","evaluate","score","check"),
            "Use CPU container with an explicit stage")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        rows = origin.cache.checked_rows()
        cfg,path = plan(),OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg, "Changed training plan")
        print("Plan",checksum(path),cfg["params"],flush=True)
        net = origin.frozen(parse(origin.OUT/"plan.json"))
        sam = center.load_model()
        fixture = dict(plan=checksum(path),n=2*BATCH)
        if task=="prepare" and not (OUT/"smoke.json").exists():
            train(net,sam,rows,cfg,pilot=True)
            write(OUT/"smoke.json",fixture)
        require(parse(OUT/"smoke.json")==fixture, "Missing pilot")
        if task=="prepare":
            return
        if task=="train" and not (OUT/"inference.json").exists():
            train(net,sam,rows,cfg)
        heads,opts = heads_and_opts(net)
        binding = dict(labels=origin.binding(),sam=center.dense.sealed(rows)[1])
        require(parse(OUT/"inference.json")==dict(weights=checksum(OUT/"epoch.pt"),plan=checksum(path)) and
                restore(OUT/"epoch.pt",cfg,binding,heads,opts)==(EPOCHS,STEPS), "Incomplete training")
        if task=="train":
            return
        root,val = validation("land",rows)
        if task=="evaluate":
            if not (OUT/"status.json").exists() or parse(OUT/"status.json")["stage"]!="complete":
                land_trial.evaluate(heads,root,val,OUT,Forecast(net,sam,heads,root),guard,status)
        elif task=="score" and not (OUT/"audit.json").exists():
            audit(root,val,OUT)
        elif task=="check":
            with TemporaryDirectory() as temp,redirect_stdout(StringIO()):
                audit(root,val,Path(temp))
                for f in ("private-gallery.json","rgb-index.json","audit.json"):
                    require(checksum(Path(temp)/f)==checksum(OUT/f), "Replay differs")
            print("Replayed",checksum(OUT/"audit.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
