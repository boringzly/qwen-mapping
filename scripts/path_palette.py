"""Generate map labels from RGB with a frozen multiscale guide and two palette priors."""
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

from qwen_rs.path_palette import ARMS, conditions
from scripts import map_registration as prior, path_land_predict as source, land_context
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, save_png, target, validation, write
from scripts.night import checksum, parse, require

OUT = ROOT/"path-palette"
PARENT = "7b0858a0a4280ffbb439015b7fa84eedbd6a8b1099170553a7c07333c5f146da"
REFERENCE = "b312ff749f45892cfaad1d1c2d749355cd4fe3ae3997e0057772f02b8f6baacc"
SEAL = "26662b547ddc19557d45c546682f7350352b42d6f404e15158d20cbdb5efd330"
CONTROL = "map_center"
BATCH, EPOCHS, STEPS, SEED = prior.BATCH, prior.EPOCHS, prior.STEPS, prior.SEED
origin, codec, guide = prior.origin, prior.codec, prior.guide
PAIRS = tuple(combinations(("tiles", source.ARM, CONTROL, *ARMS), 2))


def guard():
    prior.guard()
    source.study.guard()
    require(not (OUT/"stop").exists(), "Paused")


def build(arm):
    require(arm in ARMS, "Invalid arm")
    return prior.build(CONTROL)


def plan():
    guard()
    for mod, stamp, report, seal in ((prior, PARENT, REFERENCE, SEAL),
                                     (source.study, source.PLAN, source.AUDIT, source.SEAL)):
        require(checksum(mod.OUT/"plan.json")==stamp and parse(mod.OUT/"plan.json")==mod.plan()
                and checksum(mod.OUT/"audit.json")==report and checksum(mod.OUT/"verified.sha256")==seal,
                "Different frozen experiment")
    base = parse(prior.OUT/"plan.json")
    other = parse(source.OUT/"plan.json")
    require(other["index"]==base["offsets"] and other["center"]==base["median"]
            and (other["train"],other["val"])==(base["train"],base["val"])==(DIGEST,SAT_SHA),
            "Different training alignment or split")
    files = ("qwen_rs/path_palette.py","scripts/path_palette.py","scripts/run_path_palette.sh",
             "scripts/path_land_predict.py","scripts/land_context.py")
    return dict(train=DIGEST, val=SAT_SHA, reference=REFERENCE, parent=PARENT, guide=source.AUDIT,
                weights=source.WEIGHTS, arms=list(ARMS), pairs=list(map(list, PAIRS)), params=base["params"],
                primary="path_hard - path_soft", source=source.ARM, control=CONTROL, temperature=.5,
                seed=SEED, epochs=EPOCHS, batch=BATCH, steps=STEPS, lr=base["lr"], init=base["init"],
                median=base["median"], offsets=base["offsets"], boundary_weight=base["boundary_weight"],
                code={**other["code"], **base["code"], **{p:checksum(Path(p)) for p in files}})


def status(stage,n,total,**extra):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                  train=DIGEST,val=SAT_SHA,**extra))
    print(stage,n,total,flush=True)


def initialize(net):
    heads = {k:copy.deepcopy(net.offset).train().requires_grad_(True) for k in ARMS}
    return heads, {k:torch.optim.AdamW(m.parameters(),lr=guide.base.HEAD_LR,weight_decay=.01)
                   for k,m in heads.items()}


@torch.no_grad()
def features(net,land,x,z,q,s):
    z = z.float()
    q,s = (t.float().contiguous(memory_format=torch.channels_last) for t in (q,s))
    logits = land(x,z,q,s)
    vision = F.interpolate(net.backbone.project(q),(64,64),mode="bilinear",align_corners=False)
    args = conditions(logits,net.anchors,z,vision)
    return logits,args


@torch.inference_mode()
def render(heads,vae,args):
    return {k:codec.decode(vae,args[k][0]+head.eval()(args[k][1])) for k,head in heads.items()}


def train(rows,cfg,link,net,land,pilot):
    torch.manual_seed(SEED)
    shifts = prior.selected(rows)
    index = parse(prior.CACHE/"index.json")
    require(set(index)==set(shifts) and len(index)==3177, "Incomplete aligned supervision")
    heads,opts = initialize(net)
    path,marker = OUT/"epoch.pt",OUT/"inference.json"
    first = 0
    if marker.exists():
        require(not pilot and parse(marker)==dict(weights=checksum(path),plan=checksum(OUT/"plan.json")),
                "Changed freeze")
    if path.exists():
        first,n = land_context.load_state(path,heads,opts,cfg,link)
        require(not pilot and 1<=first<=EPOCHS and n==first*(STEPS//EPOCHS)
                and (not marker.exists() or first==EPOCHS), "Invalid checkpoint")
    with serial_adam():
        for ep in range(first,EPOCHS):
            order = np.random.default_rng(SEED+ep).permutation(len(rows))
            if pilot:
                moved = [i for i,r in enumerate(rows) if key(r) in shifts]
                fixed = [i for i,r in enumerate(rows) if key(r) not in shifts]
                order = [j for pair in zip(moved[:BATCH],fixed[:BATCH],strict=True) for j in pair]
            ds = prior.Inputs(rows,order,shifts,cfg,index)
            loader = DataLoader(ds,batch_size=BATCH,num_workers=0 if pilot else 3)
            require(len(loader)==(2 if pilot else STEPS//EPOCHS), "Wrong budget")
            for i,(x,z,q,y,goal,s) in enumerate(loader):
                guard()
                step = ep*len(loader)+i+1
                _,args = features(net,land,x,z,q,s)
                if pilot:
                    old = prior.features(net,land,x,z,q,s)
                    torch.testing.assert_close(args[ARMS[0]],old,rtol=0,atol=0)
                mask = prior.weights(y)[1]
                target_code = goal[:,1].float()
                scale = min(1.,step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
                losses = {}
                for k,h in heads.items():
                    base,patch = args[k]
                    loss = prior.loss(base+h(patch),target_code,mask)
                    losses[k] = guide.base.optimize(h,opts[k],loss,cfg["lr"]*scale)
                if pilot:
                    require(len(set(losses.values()))==len(ARMS), "No training contrast")
                elif step==1 or step%50==0 or i+1==len(loader):
                    status("train",step,STEPS,loss=losses)
            state = dict(plan=cfg,cache=link,epoch=ep+1,steps=step,models={k:m.state_dict() for k,m in heads.items()},
                         opts={k:o.state_dict() for k,o in opts.items()})
            if pilot:
                with TemporaryDirectory() as tmp:
                    f = Path(tmp)/"pilot.pt"
                    torch.save(state,f)
                    fresh,optim = initialize(net)
                    require(land_context.load_state(f,fresh,optim,cfg,link)==(1,2), "Reload failed")
                    for k,m in fresh.items():
                        torch.testing.assert_close(m.state_dict(),heads[k].state_dict(),atol=0,rtol=0)
                    require(all(not p.requires_grad and p.grad is None for m in (net,land) for p in m.parameters()),
                            "Changed frozen model")
                    a = {k:(b[:1],p[:1]) for k,(b,p) in args.items()}
                    raw = render(fresh,origin.vae.encoder(),a)
                    require(all(codec.colors(v)[0].shape==(512,512) for v in raw.values()), "Invalid RGB")
                    return
            torch.save(state,path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
    if not marker.exists():
        write(marker,dict(weights=checksum(path),plan=checksum(OUT/"plan.json")))


class Forecast(guide.center.dense.Forecast):
    def __init__(self,net,land,heads,root):
        super().__init__(heads,root)
        self.net,self.land = net,land
        self.reference = parse(source.OUT/"predictions.json")
        (OUT/"rgb").mkdir(exist_ok=True)

    @torch.inference_mode()
    def __call__(self,images):
        logits,args = features(self.net,self.land,*self.features(images))
        tile = key(dict(images=images))
        pred = F.interpolate(logits,(512,512),mode="bilinear",align_corners=False)[0].argmax(0).byte().numpy()
        ref = source.OUT/source.ARM/(tile+".png")
        with Image.open(ref) as src:
            require(checksum(ref)==self.reference[source.ARM+tile] and np.array_equal(pred,np.array(src)),
                    "Guide mismatch")
        raw = render(self.nets,self.models[1],args)
        hashes = {}
        for k,a in raw.items():
            f = OUT/"rgb"/(tile+"-"+k+".png")
            save_png(f,a)
            hashes[k] = checksum(f)
        write(OUT/"rgb"/(tile+".json"),dict(config=checksum(OUT/"inference.json"),hashes=hashes,guide=checksum(ref)))
        return {k:codec.colors(a)[0] for k,a in raw.items()}


def audit(root,rows,link,dest):
    torch.set_num_threads(2)
    read,scores = checked(sys.modules[__name__],build,STEPS,checksum(OUT/"plan.json"))
    before,base = checked(prior,prior.build,STEPS,PARENT)
    classifier,seg = checked(source.study,source.study.build,source.study.STEPS,source.PLAN)
    ref = parse(prior.OUT/"audit.json")
    guide_ref = parse(source.OUT/"audit.json")
    images = {key(r):r for r in rows}
    records = {}
    marker = checksum(OUT/"inference.json")
    edits = {k:Counter() for k in ARMS}
    bins = {k:Counter() for k in ARMS}

    def collect(tile):
        guard()
        maps = read(tile)
        reference = maps[CONTROL] = before(tile)[CONTROL]
        maps[source.ARM] = classifier(tile)[source.ARM]
        f = OUT/"rgb"/(tile+".json")
        records[tile] = checksum(f)
        meta = parse(f)
        require(meta["config"]==marker and meta["guide"]==checksum(source.OUT/source.ARM/(tile+".png")),
                "Changed generator")
        y = target(root,images[tile])
        valid = y!=255
        band = (prior.zones.areas(y)==1)&valid
        for k,r in edits.items():
            p = OUT/"rgb"/(tile+"-"+k+".png")
            require(checksum(p)==meta["hashes"][k],"Unsealed RGB")
            with Image.open(p) as im:
                pred,near = codec.colors(np.array(im))
            require(np.array_equal(pred,maps[k]),"Changed palette projection")
            diff = valid & (pred!=reference)
            wrong = valid & (pred!=y)
            r.update(valid=int(valid.sum()),near=int((near&valid).sum()),changed=int(diff.sum()),
                     corrected=int((diff&(pred==y)).sum()),damaged=int((diff&(reference==y)).sum()),
                     wrong=int(wrong.sum()),band=int(band.sum()),band_wrong=int((band&wrong).sum()),
                     band_before=int((band&(reference!=y)).sum()),band_roads=int((band&(y==6)).sum()),
                     band_hits=int((band&(y==6)&(pred==6)).sum()))
            bins[k].update(near_wrong=int((near&wrong).sum()),far_wrong=int((~near&wrong).sum()),
                           band_far=int((band&~near).sum()),band_far_wrong=int((band&~near&wrong).sum()))
        return maps

    runs = {source.ARM:seg[source.ARM],CONTROL:base[CONTROL],**scores}
    report = compare_maps(OUT,root,rows,runs,collect,PAIRS)
    require(report["rows"][CONTROL]==ref["rows"][CONTROL]
            and report["rows"][source.ARM]==guide_ref["rows"][source.ARM]
            and len(report["effects"])==len(PAIRS)==10 and len(records)==500,"Changed reference")
    for k,t in edits.items():
        m = np.array(report["rows"][k]["matrix"])
        require(t["valid"]==m.sum() and t["wrong"]==m.sum()-np.trace(m)
                and t["wrong"]==ref["edits"][CONTROL]["wrong"]+t["damaged"]-t["corrected"]
                and t["wrong"]==bins[k]["near_wrong"]+bins[k]["far_wrong"]
                and t["band_before"]==ref["edits"][CONTROL]["band_wrong"] and t["band_roads"]==1205076,
                "Map totals disagree")
    gallery(rows,read,ARMS,report,dest/"private-gallery.json")
    write(dest/"rgb-index.json",records)
    report.update(plan=checksum(OUT/"plan.json"),cache=link,reference=REFERENCE,guide=source.AUDIT,
                  offsets=prior.reg.OFFSET_INDEX,edits=edits,bins=bins,colors=checksum(dest/"rgb-index.json"),
                  gallery=checksum(dest/"private-gallery.json"))
    write(dest/"audit.json",report)


def main(task):
    torch.set_num_threads(codec.THREADS)
    require(__debug__ and not torch.cuda.is_available() and task in ("prepare","train","evaluate","score","check"),
            "CPU only")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg,path = plan(),OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Changed plan")
        print("Plan",checksum(path),cfg["params"],flush=True)
        rows = codec.checked_rows()
        link = prior.binding(rows)
        require(link==parse(prior.OUT/"audit.json")["cache"], "Changed training cache")
        smoke = dict(plan=checksum(path),n=2*BATCH)
        net = origin.frozen(parse(origin.OUT/"plan.json"))
        land = source.load_model()
        if task=="prepare" and not (OUT/"smoke.json").exists():
            train(rows,cfg,link,net,land,True)
            write(OUT/"smoke.json",smoke)
        require(parse(OUT/"smoke.json")==smoke,"Missing pilot")
        if task=="prepare":
            print("Verified soft guidance, palette contrast, paired updates, reload and RGB",flush=True)
            return
        if task=="train":
            train(rows,cfg,link,net,land,False)
        heads,opts = initialize(net)
        require(parse(OUT/"inference.json")==dict(weights=checksum(OUT/"epoch.pt"),plan=checksum(path))
                and land_context.load_state(OUT/"epoch.pt",heads,opts,cfg,link)==(EPOCHS,STEPS),"Unfinished training")
        if task=="train":
            return
        root,val = validation("land",rows)
        require(set(map(key,rows)).isdisjoint(map(key,val)), "Training overlap")
        if task=="evaluate":
            if not (OUT/"status.json").exists() or parse(OUT/"status.json")["stage"]!="complete":
                guide.land_trial.evaluate(heads,root,val,OUT,Forecast(net,land,heads,root),guard,status)
        elif task=="score" and not (OUT/"audit.json").exists():
            audit(root,val,link,OUT)
        elif task=="check":
            with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
                audit(root,val,link,Path(tmp))
                for name in ("private-gallery.json","rgb-index.json","audit.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name),"Changed replay")
            print("Verified",checksum(OUT/"audit.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
