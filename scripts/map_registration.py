"""Do the class-map generator and the SAM guide benefit from matching target geometry?"""
from collections import Counter
from contextlib import redirect_stdout
import copy
import fcntl
import hashlib
from io import StringIO
from itertools import combinations
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from qwen_rs.map_registration import ARMS, THIN_FACTOR, targets, weights, loss
from scripts import palette_guidance as guide, land_zone_audit as zones
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, key, write, save_png, validation, target
from scripts.night import checksum, parse, require

OUT = ROOT/"map-registration"
CACHE = OUT/"targets"
PARENT = "2436990acb2246d0c75f8644361494319f69f08fe3fd3ef1897d1adb5ccb964b"
CONTROL = "center_sharp"
BASE = "to_center"
PAIRS = tuple(combinations((BASE,CONTROL,*ARMS),2))
BATCH,SEED,EPOCHS,STEPS = guide.BATCH,guide.SEED,guide.EPOCHS,guide.STEPS
SIZE = 3177
reg,origin = guide.reg,guide.origin
codec = origin.cache


def guard():
    guide.guard()
    require(not (OUT/"stop").exists(), "Paused")


def plan():
    guard()
    cfg = guide.plan()
    require(parse(guide.OUT/"plan.json")==cfg and checksum(guide.OUT/"plan.json")==PARENT and
            checksum(guide.OUT/"audit.json")==zones.PALETTE and
            parse(guide.OUT/"audit.json")["weights"]==checksum(guide.OUT/"epoch.pt"),"Changed guide")
    files = ("qwen_rs/map_registration.py","scripts/map_registration.py","scripts/run_map_registration.sh",
             "qwen_rs/land_lines.py","scripts/land_zone_audit.py","qwen_rs/land_offsets.py")
    return dict(cfg,arms=list(ARMS),pairs=list(map(list,PAIRS)),guides={CONTROL:list(guide.GUIDES[CONTROL])},
                offset_plan=reg.OFFSET_PLAN,offsets=reg.OFFSET_INDEX,median=reg.plan()["center"],
                primary="map_center - map_area",reference=zones.PALETTE,parent=PARENT,n_encoded=SIZE,
                thin_factor=THIN_FACTOR,code={**cfg["code"],**{f:checksum(Path(f)) for f in files}})


def status(stage,n,total,**extra):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                 train=guide.DIGEST,val=guide.SAT_SHA,**extra))
    print(stage,n,total,flush=True)


def selected(rows):
    items = parse(reg.scan.OUT/"private-index.json")
    require(len(items)==len(rows)==9100 and all(r["split"]=="train" for r in rows) and
            set(items)==set(map(key,rows)),"Training population changed")
    result = {key(r):items[key(r)] for r in rows if items[key(r)]["accepted"]}
    require(len(result)==SIZE,"Offset selection changed")
    return result


def digest(y):
    return hashlib.sha256(y.tobytes()).hexdigest()


def encode(rows,cfg,action):
    """Re-encode both matched control and corrected labels for accepted training tiles only."""
    shifts = selected(rows)
    pilot = action=="prepare"
    create = action in ("prepare","encode")
    net = None
    index = {}
    CACHE.mkdir(exist_ok=True)
    final = CACHE/"index.json"
    stamp = checksum(OUT/"plan.json")
    for r in rows:
        tile = key(r)
        if tile not in shifts:
            continue
        guard()
        y,h = codec.label(r)
        pair = targets(y,shifts[tile],cfg["median"])
        require(np.array_equal(pair,reg.labels(y,shifts[tile],cfg["median"])[[0,2]]),"Support drift")
        f = CACHE/(tile+".npy")
        meta = f.with_suffix(".json")
        if not meta.exists():
            require(create and not final.exists(),"Missing sealed targets")
            if net is None:
                net = origin.vae.encoder()
            codec.store(f,codec.encode(net,pair))
            write(meta,dict(plan=stamp,tile=tile,original=h,targets=digest(pair),sha=checksum(f)))
        info = parse(meta)
        require(info==dict(plan=stamp,tile=tile,original=h,targets=digest(pair),sha=checksum(f)),
                "Mismatched target")
        z = codec.check_codes(f,2)
        if pilot and not index:
            if net is None:
                net = origin.vae.encoder()
            for i in range(2):
                decoded = codec.colors(codec.decode(net,torch.from_numpy(z[i:i+1])))[0]
                valid = pair[i]!=255
                require(valid.any() and (decoded[valid]==pair[i][valid]).mean()>.9,"Bad label round trip")
        index[tile] = info
        if pilot and len(index)==2*BATCH:
            return index
        if action=="encode" and not final.exists() and (len(index)%25==0 or len(index) in (1,SIZE)):
            status("encode",len(index),SIZE)
    require(len(index)==SIZE,"Incomplete map cache")
    if create and not final.exists():
        write(final,index)
    require(parse(final)==index,"Changed targets")
    return index


class Inputs(guide.Inputs):
    def __init__(self,rows,order,shifts,cfg,index):
        super().__init__(rows,origin.fusion.index(rows),order,parse(codec.OUT/"index.json"),
                         guide.center.dense.sealed(rows)[0])
        self.shifts,self.center,self.index = shifts,cfg["median"],index

    def __getitem__(self,j):
        x,z,q,y,goal,s = super().__getitem__(j)
        tile = key(self.rows[int(self.ids[j])])
        if tile not in self.shifts:
            return x,z,q,np.stack((y,y)),np.stack((goal,goal)),s
        pair = targets(y,self.shifts[tile],self.center)
        record = self.index[tile]
        f = CACHE/(tile+".npy")
        require(record["original"]==digest(y) and record["targets"]==digest(pair) and record["sha"]==checksum(f),
                "Training label drift")
        return x,z,q,pair,codec.check_codes(f,2),s


def build(name):
    require(name in ARMS,"Wrong map head")
    return guide.build(CONTROL)


def initialize(net):
    heads = {k:copy.deepcopy(net.offset).train().requires_grad_(True) for k in ARMS}
    return heads,{k:torch.optim.AdamW(m.parameters(),lr=guide.base.HEAD_LR,weight_decay=.01) for k,m in heads.items()}


def binding(rows):
    sam = guide.center.dense.sealed(rows)[1]
    require(sam==parse(guide.OUT/"audit.json")["cache"]["sam"],"Changed SAM features")
    return dict(labels=origin.binding(),sam=sam,aligned=checksum(CACHE/"index.json"))


def restore(path,cfg,link,heads,opts):
    state = torch.load(path,weights_only=True,map_location="cpu")
    ep,step = state["epoch"],state["steps"]
    require(state["plan"]==cfg and state["cache"]==link and set(state["models"])==set(state["opts"])==set(ARMS)
            and 1<=ep<=EPOCHS,"Changed training source")
    for k,m in heads.items():
        m.load_state_dict(state["models"][k],strict=True)
        opts[k].load_state_dict(state["opts"][k])
        require([float(v["step"]) for v in opts[k].state.values()]==[step]*len(list(m.parameters())) and
                all(torch.isfinite(p).all() for p in m.state_dict().values()),"Invalid training state")
    return ep,step


@torch.no_grad()
def features(net,sam,x,z,q,s):
    return guide.condition(CONTROL,*guide.signals(net,sam,x,z.float(),q.float().contiguous(
            memory_format=torch.channels_last),s.float().contiguous(memory_format=torch.channels_last)))


@torch.inference_mode()
def render(heads,vae,args):
    anchor,patch = args
    return {k:codec.decode(vae,anchor+head.eval()(patch)) for k,head in heads.items()}


def train(rows,cfg,net,sam,index,pilot=False):
    shifts = selected(rows)
    torch.manual_seed(SEED)
    heads,opts = initialize(net)
    link = {"pilot":True} if pilot else binding(rows)
    path = OUT/"epoch.pt"
    first = 0
    if not pilot and path.exists():
        first,done = restore(path,cfg,link,heads,opts)
        require(done==first*(STEPS//EPOCHS),"Wrong checkpoint")
    with serial_adam():
        for ep in range(first,EPOCHS):
            order = np.random.default_rng(SEED+ep).permutation(len(rows))
            if pilot:
                a = [i for i,r in enumerate(rows) if key(r) in index]
                b = [i for i,r in enumerate(rows) if key(r) not in shifts]
                order = a[:BATCH-1]+b[:1]+a[BATCH:2*BATCH-1]+b[1:2]
            data = Inputs(rows,order,shifts,cfg,index)
            batches = DataLoader(data,batch_size=BATCH,num_workers=0 if pilot else 3)
            require(len(batches)==(2 if pilot else STEPS//EPOCHS),"Wrong budget")
            for i,(x,z,q,y,goals,s) in enumerate(batches):
                guard()
                step = ep*len(batches)+i+1
                anchor,patch = features(net,sam,x,z,q,s)
                regions = weights(y)
                goals = goals.float()
                scale = min(1.,step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
                losses = {}
                for j,k in enumerate(ARMS):
                    value = loss(anchor+heads[k](patch),goals[:,min(j,1)],regions[j])
                    losses[k] = guide.base.optimize(heads[k],opts[k],value,guide.base.HEAD_LR*scale)
                if pilot:
                    require(len(set(losses.values()))==3,"Ineffective training contrast")
                elif step==1 or step%50==0 or i+1==len(batches):
                    status("train",step,STEPS,loss=losses)
            state = dict(plan=cfg,cache=link,epoch=ep+1,steps=step,models={k:m.state_dict() for k,m in heads.items()},
                         opts={k:o.state_dict() for k,o in opts.items()})
            if pilot:
                with TemporaryDirectory() as tmp:
                    f = Path(tmp)/"pilot.pt"
                    torch.save(state,f)
                    fresh,optim = initialize(net)
                    require(restore(f,cfg,link,fresh,optim)==(1,2),"Reload failed")
                    for k,m in fresh.items():
                        torch.testing.assert_close(m.state_dict(),heads[k].state_dict(),atol=0,rtol=0)
                    require(all(not p.requires_grad and p.grad is None for m in (net,sam) for p in m.parameters()),
                            "Unfrozen model")
                    raw = render(fresh,origin.vae.encoder(),(anchor[:1],patch[:1]))
                    require(all(codec.colors(t)[0].shape==(512,512) for t in raw.values()),"Wrong RGB")
                    return
            torch.save(state,path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
    write(OUT/"inference.json",dict(plan=checksum(OUT/"plan.json"),weights=checksum(path)))


class Forecast(guide.center.dense.Forecast):
    def __init__(self,net,sam,heads,root):
        super().__init__(heads,root)
        self.net,self.sam = net,sam
        (OUT/"rgb").mkdir(exist_ok=True)

    @torch.inference_mode()
    def __call__(self,images):
        args = features(self.net,self.sam,*self.features(images))
        raw = render(self.nets,self.models[1],args)
        tile = key(dict(images=images))
        hashes = {}
        for k,a in raw.items():
            f = OUT/"rgb"/(tile+"-"+k+".png")
            save_png(f,a)
            hashes[k] = checksum(f)
        write(OUT/"rgb"/(tile+".json"),dict(config=checksum(OUT/"inference.json"),hashes=hashes))
        return {k:codec.colors(a)[0] for k,a in raw.items()}


def audit(root,rows,link,dest):
    torch.set_num_threads(2)
    read,scores = checked(sys.modules[__name__],build,STEPS,checksum(OUT/"plan.json"))
    before,base = checked(guide,guide.build,STEPS,PARENT)
    classifier,seg = checked(reg,reg.build,STEPS,guide.center.PLAN)
    ref = parse(guide.OUT/"audit.json")
    images = {key(r):r for r in rows}
    records = {}
    marker = checksum(OUT/"inference.json")
    edits = {k:Counter() for k in ARMS}

    def collect(tile):
        guard()
        maps = read(tile)
        reference = maps[CONTROL] = before(tile)[CONTROL]
        maps[BASE] = classifier(tile)[BASE]
        f = OUT/"rgb"/(tile+".json")
        records[tile] = checksum(f)
        meta = parse(f)
        require(meta["config"]==marker,"Mismatched raw map")
        y = target(root,images[tile])
        valid = y!=255
        band = (zones.areas(y)==1)&valid
        for k,r in edits.items():
            p = OUT/"rgb"/(tile+"-"+k+".png")
            require(checksum(p)==meta["hashes"][k],"Unsealed RGB")
            with Image.open(p) as im:
                pred,near = codec.colors(np.array(im))
            require(np.array_equal(pred,maps[k]),"Palette projection drift")
            diff = valid & (pred!=reference)
            r.update(valid=int(valid.sum()),near=int((near&valid).sum()),changed=int(diff.sum()),
                     corrected=int((diff&(pred==y)).sum()),damaged=int((diff&(reference==y)).sum()),
                     wrong=int((valid&(pred!=y)).sum()),band=int(band.sum()),
                     band_wrong=int((band&(pred!=y)).sum()),band_before=int((band&(reference!=y)).sum()),
                     band_roads=int((band&(y==6)).sum()),band_hits=int((band&(y==6)&(pred==6)).sum()))
        return maps

    runs = {BASE:seg[BASE],CONTROL:base[CONTROL],**scores}
    report = compare_maps(OUT,root,rows,runs,collect,PAIRS)
    require(all(report["rows"][k]==ref["rows"][k] for k in (BASE,CONTROL)) and
            len(report["effects"])==len(PAIRS) and len(records)==500,"Changed baseline")
    for k,t in edits.items():
        m = np.array(report["rows"][k]["matrix"])
        require(t["valid"]==m.sum() and t["wrong"]==m.sum()-np.trace(m) and
                t["wrong"]==ref["edits"][CONTROL]["wrong"]+t["damaged"]-t["corrected"] and
                t["band_before"]==ref["edits"][CONTROL]["band_wrong"] and t["band_roads"]==1205076,
                "Map totals disagree")
    gallery(rows,read,ARMS,report,dest/"private-gallery.json")
    write(dest/"rgb-index.json",records)
    report.update(plan=checksum(OUT/"plan.json"),cache=link,reference=zones.PALETTE,offsets=reg.OFFSET_INDEX,
                  edits=edits,colors=checksum(dest/"rgb-index.json"),gallery=checksum(dest/"private-gallery.json"))
    write(dest/"audit.json",report)


def main(task):
    torch.set_num_threads(codec.THREADS)
    require(__debug__ and not torch.cuda.is_available() and
            task in ("prepare","encode","train","evaluate","score","check"),"CPU only")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg,path = plan(),OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Changed map registration plan")
        print("Plan",checksum(path),cfg["params"],flush=True)
        rows = codec.checked_rows()
        smoke = dict(plan=checksum(path),n=2*BATCH)
        if task=="prepare":
            if not (OUT/"smoke.json").exists():
                index = encode(rows,cfg,task)
                net = origin.frozen(parse(origin.OUT/"plan.json"))
                train(rows,cfg,net,guide.center.load_model(),index,pilot=True)
                write(OUT/"smoke.json",smoke)
            require(parse(OUT/"smoke.json")==smoke,"Different pilot")
            print("Verified training-only paired targets, updates, reload and RGB",flush=True)
            return
        require(parse(OUT/"smoke.json")==smoke,"Missing pilot")
        if task=="encode":
            encode(rows,cfg,task)
            return
        link = binding(rows)
        if task=="train" and (OUT/"inference.json").exists() and (OUT/"audit.json").exists():
            return
        net = origin.frozen(parse(origin.OUT/"plan.json"))
        sam = guide.center.load_model()
        if task=="train" and not (OUT/"inference.json").exists():
            index = encode(rows,cfg,"verify")
            train(rows,cfg,net,sam,index)
        heads,opts = initialize(net)
        require(parse(OUT/"inference.json")==dict(weights=checksum(OUT/"epoch.pt"),plan=checksum(path)) and
                restore(OUT/"epoch.pt",cfg,link,heads,opts)==(EPOCHS,STEPS),"Unfinished training")
        if task=="train":
            return
        root,val = validation("land",rows)
        if task=="evaluate":
            if not (OUT/"status.json").exists() or parse(OUT/"status.json")["stage"]!="complete":
                guide.land_trial.evaluate(heads,root,val,OUT,Forecast(net,sam,heads,root),guard,status)
        elif task=="score" and not (OUT/"audit.json").exists():
            audit(root,val,link,OUT)
        elif task=="check":
            encode(rows,cfg,"verify")
            with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
                audit(root,val,link,Path(tmp))
                for name in ("private-gallery.json","rgb-index.json","audit.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name),"Changed replay")
            print("Verified",checksum(OUT/"audit.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
