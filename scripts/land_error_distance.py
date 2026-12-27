"""Post-inference distances to the same class, for diagnosis only. Never write masks."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import maximum_filter
import torch

from scripts import land_contrast as contrast, land_lines as lines, map_lines as palette
from scripts.land_detail_audit import checked
from scripts.map_data import DIGEST, SAT_SHA, ROOT, LABELS, key, target, training, validation, write
from scripts.night import checksum, parse, require

OUT = ROOT/"land-error-distance"
PRIOR = "0e9ddbecb4db163e6f2e04c1f169d6878ca1fbffb62b825af2713b680ba6c51e"
BASE = ("to_center","center_sharp","to_center_boundary")
ARMS = (*BASE,*contrast.CONTROLS,*contrast.ARMS)
BINS = ("1-2","3-8",">8","absent")


def guard():
    contrast.guard()
    palette.guard()
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    guard()
    seal = contrast.OUT/"verified.sha256"
    names = ("plan.json","smoke.json","inference.json","scores.json","predictions.json","audit.json",
             "private-gallery.json")
    require(seal.read_text().splitlines()==[checksum(contrast.OUT/name)+"  "+name for name in names]
            and checksum(contrast.OUT/"plan.json")==PRIOR and parse(contrast.OUT/"plan.json")==contrast.plan(),
            "Different or incomplete contrast study")
    require(parse(palette.source.OUT/"plan.json")==palette.source.plan() and
            checksum(palette.source.OUT/"index.json")==palette.INDEX and
            checksum(palette.source.OUT/"audit.json")==palette.PRIOR,"Palette changed")
    files = ("scripts/land_error_distance.py","scripts/land_detail_audit.py","scripts/map_data.py",
             "scripts/land_contrast.py","scripts/land_lines.py","scripts/palette_review.py","scripts/map_lines.py")
    return dict(train=DIGEST,val=SAT_SHA,n=1000,unique=500,groups=79,bins=list(BINS),arms=list(ARMS),
                metric="Chebyshev on valid pixels within each tile",radii=[2,8],palette=palette.PRIOR,
                native=contrast.REFERENCE,contrast=checksum(contrast.OUT/"audit.json"),seal=checksum(seal),
                code={f:checksum(Path(f)) for f in files})


def proximity(a):
    """At the valid endpoints only. No wraparound and no spill between scenes."""
    require(a.ndim==2 and a.dtype==np.bool_ and a.size>0,"Invalid binary mask")
    if not a.any():
        return None
    return tuple(maximum_filter(a,size=2*r+1,mode="constant",cval=0) for r in (2,8))


def bins(errors,near):
    n = int(np.count_nonzero(errors))
    if near is None:
        return [0,0,0,n]
    a,b = (int(np.count_nonzero(errors&m)) for m in near)
    return [a,b-a,n-b,0]


def measure(g,p,near):
    require(p.shape==g.shape and p.dtype==g.dtype==np.bool_,"Mismatched masks")
    fp,fn = p&~g,g&~p
    missed = bins(fn,proximity(p)) if fn.any() else [0]*4
    return np.array([int(np.count_nonzero(g&p)),*bins(fp,near),*missed],np.int64)


def summary(total):
    """Oracle-only accounting. Perfectly repair eligible binary errors; keep all others fixed."""
    t,fp,fn = int(total[0]),total[1:5].tolist(),total[5:].tolist()
    union = t+sum(fp)+sum(fn)
    require(union>0 and min(fp+fn)>=0 and t>=0,"Bad aggregate")
    ious = [(t+sum(fn[:r]))/(union-sum(fp[:r])) for r in range(3)]
    require(0<=ious[0]<=ious[1]<=ious[2]<=1,"Invalid accounting")
    return dict(tp=t,fp=fp,fn=fn,iou=ious[0],oracle2=ious[1],oracle8=ious[2])


def score(cfg):
    tr = training("land")
    root,rows = validation("land",tr)
    grouped = defaultdict(list)
    for r in rows:
        grouped[key(r)].append(r)
    controls = parse(lines.OUT/"audit.json")
    frozen = parse(contrast.OUT/"audit.json")
    codes = parse(palette.source.OUT/"audit.json")
    index = parse(palette.source.OUT/"index.json")
    require(len(grouped)==500 and len(rows)==1000 and set(grouped)==set(index) and
            set(grouped).isdisjoint(map(key,tr)) and len({r["group"] for r in rows})==79 and
            all(m["labels"]==list(LABELS) and m["seven"]==list(LABELS[1:8]) and m["val"]==SAT_SHA
                and m["n"]==1000 and m["unique"]==500 for m in (frozen,codes,controls)),
            "Changed verification panel")
    require(all(frozen["rows"][k]==controls["rows"][k] for k in contrast.CONTROLS)
            and controls["rows"]["to_center"]==codes["rows"]["to_center"],"Unmatched reference")
    old = checked(lines,lines.build,lines.STEPS,contrast.PARENT)[0]
    new = checked(contrast,contrast.build,contrast.STEPS,PRIOR)[0]

    def one(tile):
        guard()
        path = palette.source.OUT/(tile+".npz")
        require(checksum(path)==index[tile],"Changed class maps")
        with np.load(path,allow_pickle=False) as data:
            maps = {k:data[k] for k in BASE}
        original = old(tile)
        maps.update({k:original[k] for k in contrast.CONTROLS})
        maps.update(new(tile))
        require(tuple(maps)==ARMS and all(v.shape==(512,512) and v.dtype==np.uint8
                and v.max()<=10 for v in maps.values()),"Unexpected outputs")
        # All class maps have been read and verified; reference labels enter only the counts.
        a,b = grouped[tile]
        require(a["mask"]==b["mask"] and a["group"]==b["group"]
                and a["foreground"]!=b["foreground"],"Mismatched tile")
        y = target(root,a)
        use = y!=255
        by_class = {}
        for r in (a,b):
            label = r["foreground"]
            g = y==label
            near = proximity(g)
            by_class[label] = (int(near is None),np.stack(
                [measure(g,(p==label)&use,near) for p in maps.values()]))
        return by_class

    n,empty = Counter(),Counter()
    counts = np.zeros((len(ARMS),11,9),np.int64)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,cs in enumerate(pool.map(one,grouped),1):
            for k,(e,result) in cs.items():
                n[k]+=1
                empty[k]+=e
                counts[:,k]+=result
            if i%100==0:
                print("Counted",i,flush=True)
    results = {}
    for i,arm in enumerate(ARMS):
        stored = (codes if arm in BASE else frozen)["rows"][arm]
        per = {}
        for j,name in enumerate(LABELS[1:],1):
            c = stored["counts"][name]
            a = summary(counts[i,j])
            require(n[j]==c["n"]==100 and empty[j]==c["empty"]==20 and c["tp"]==a["tp"]
                    and c["fp"]==sum(a["fp"]) and c["fn"]==sum(a["fn"]) and c["empty_fp"]==a["fp"][3]
                    and abs(stored["classes"][name][0]-a["iou"])<1e-12,"Different mask counts")
            per[name] = a
        macro = {m:sum(per[k][m] for k in LABELS[1:8])/7 for m in ("iou","oracle2","oracle8")}
        require(abs(macro["iou"]-stored["seven"][0])<1e-12,"Wrong aggregate")
        results[arm] = dict(seven=macro,classes=per)
    return dict(plan=checksum(OUT/"plan.json"),labels=list(LABELS),rows=results,**cfg)


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("prepare","score","check"),"CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan()
        path = OUT/"plan.json"
        if action=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Different plan")
        print("Plan",checksum(path),flush=True)
        if action=="prepare":
            return
        report = score(cfg)
        result = OUT/"audit.json"
        if action=="score" and not result.exists():
            write(result,report)
        require(cfg==plan() and report==parse(result),"Replay mismatch")
        if action=="check":
            write(OUT/"checked.json",dict(plan=checksum(path),sha=checksum(result)))
        print(action,checksum(result),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
