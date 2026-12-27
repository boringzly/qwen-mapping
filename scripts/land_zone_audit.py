"""Post-inference error attribution on the same labelled boundary band as the palette study."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from scripts import land_context as context, palette_guidance as generated, land_support as support
from scripts.land_detail_audit import checked
from scripts.map_data import ROOT, DIGEST, SAT_SHA, training, validation, target, key, write
from scripts.night import checksum, parse, require

OUT = ROOT/"land-zone-audit"
CONTEXT = "b926dc405bfe1be299cac5321c42ea79bd0cfccb5e9d382e226f120921f5716c"
PALETTE = "c399c221d10d9ef0948d5ec5dd272ebc74c0f20f9ed13ac943843c61efd427a4"
ARMS = ("to_center","cell_only","region_pool","region_area","center_sharp")
ZONES = ("interior","band","incomplete")


def areas(y):
    hist = support.detail.histogram(torch.from_numpy(y)[None])
    band = support.detail.band(hist)
    full = -F.max_pool2d(-hist.sum(1,keepdim=True),3,1,1) == 1
    zone = torch.where(full,band.long(),2)
    return F.interpolate(zone.float(),scale_factor=2,mode="nearest")[0,0].numpy().astype(np.int64)


def guard():
    context.guard()
    generated.guard()
    require(not (OUT/"stop").exists(), "Paused")


def plan():
    guard()
    require(checksum(context.OUT/"audit.json")==CONTEXT and checksum(generated.OUT/"audit.json")==PALETTE,
            "Changed input study")
    return dict(train=DIGEST,val=SAT_SHA,context=CONTEXT,palette=PALETTE,arms=list(ARMS),zones=list(ZONES),
                code={f:checksum(Path(f)) for f in ("scripts/land_zone_audit.py","scripts/land_detail.py",
                    "scripts/land_detail_audit.py","scripts/map_data.py")})


def score():
    root,rows = validation("land",training("land"))
    reports = [parse(study.OUT/"audit.json") for study in (context,generated)]
    r,p = reports
    require(r["labels"]==p["labels"] and r["rows"]["to_center"]==p["rows"]["to_center"],
            "Different classification controls")
    readers = [checked(study,study.build,study.STEPS,a["plan"])[0]
               for study,a in zip((context,generated),reports,strict=True)]
    ref,_ = checked(context.reg,context.reg.build,context.STEPS,context.PARENT)
    images = {}
    for row in rows:
        require(images.setdefault(key(row),row)["mask"]==row["mask"],"Different truth for one map")
    require(len(images)==500 and len(rows)==1000 and len({x["group"] for x in rows})==79,
            "Invalid satellite split")
    matrices = {k:np.zeros((3,11,11),np.int64) for k in ARMS}
    changes = {k:np.zeros((3,2),np.int64) for k in ARMS}
    for tile,row in images.items():
        guard()
        original = ref(tile)["to_center"]
        maps = dict(readers[0](tile),to_center=original,center_sharp=readers[1](tile)["center_sharp"])
        require(set(maps)==set(ARMS),"Wrong maps")
        # All predictions are frozen first. Truth is read only for descriptive counts.
        y = target(root,row)
        use = y!=255
        z = areas(y)[use]
        truth = y[use].astype(np.int64)
        before = original[use]==truth
        for k,image in maps.items():
            pred = image[use]
            matrices[k] += np.bincount(z*121+truth*11+pred,minlength=363).reshape(3,11,11)
            now = truth==pred
            changes[k][:,0] += np.bincount(z[now&~before],minlength=3)
            changes[k][:,1] += np.bincount(z[before&~now],minlength=3)
    result = {}
    for k,m in matrices.items():
        a = p if k=="center_sharp" else r
        require(m.sum(0).tolist()==a["rows"][k]["matrix"],"Original confusion matrix differs")
        zones = result[k] = {}
        for i,zone in enumerate(ZONES):
            x = m[i]
            b = matrices["to_center"][i]
            require(np.array_equal(x.sum(1),b.sum(1)) and changes[k][i,0]-changes[k][i,1]==
                    np.trace(x)-np.trace(b), "Wrong regional edits")
            zones[zone] = dict(valid=int(x.sum()),errors=int(x.sum()-np.trace(x)),
                               fixed=int(changes[k][i,0]),hurt=int(changes[k][i,1]),matrix=x.tolist())
    return dict(plan=checksum(OUT/"plan.json"),train=DIGEST,val=SAT_SHA,n=len(images),labels=r["labels"],rows=result)


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("score","check"),"CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan()
        p = OUT/"plan.json"
        if action=="score" and not p.exists():
            write(p,cfg)
        require(parse(p)==cfg,"Different plan")
        report = score()
        path = OUT/"audit.json"
        if action=="score" and not path.exists():
            write(path,report)
        require(parse(path)==report and plan()==cfg,"Replay mismatch")
        if action=="check":
            write(OUT/"checked.json",dict(sha=checksum(path),plan=checksum(p)))
        print(action,checksum(p),checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
