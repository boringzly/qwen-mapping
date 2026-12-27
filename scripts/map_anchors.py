"""Compare three RGB and spatial decisions only where the frozen generator made a local edit."""
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import fcntl
from io import StringIO
from multiprocessing import Pool
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from qwen_rs.diagnostics import edge_counts
from qwen_rs.map_anchors import MODES, RADIUS, review
from scripts import path_review as src
from scripts.aligned_audit import compare_maps
from scripts.land_detail_audit import gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, training, validation, target, write
from scripts.map_specialist import score_land
from scripts.night import checksum, parse, require


OUT = ROOT/"map-anchors"
REF = "7a69a1af7f771cc885ee9fa2d080120221a0a2848417c9f2f06556dc4c44c5e5"
SEAL = "c5b3997c45ba3d66836d68d9af35ec609398c9376e05b6218805eba3aa1d1e14"
BASE = "local_hard"
NAMES = (src.BASE,BASE,*MODES)
PAIRS = [(s,t) for s in (src.BASE,BASE) for t in MODES]+[(k,MODES[-1]) for k in MODES[:-1]]


def guard():
    src.guard()
    require(not (OUT/"stop").exists(), "Paused")


def plan():
    guard()
    seal = src.OUT/"verified.sha256"
    require(RADIUS==4 and checksum(seal)==SEAL and checksum(src.OUT/"audit.json")==REF and
            parse(src.OUT/"plan.json")==src.plan(),"Changed local review")
    for line in seal.read_text().splitlines():
        digest,name = line.split()
        require(checksum(src.OUT/name)==digest, "Broken reference")
    files = ("scripts/map_anchors.py","scripts/run_map_anchors.sh","qwen_rs/map_anchors.py",
             "scripts/aligned_audit.py","scripts/map_data.py","scripts/path_review.py")
    return dict(reference=REF,proof=SEAL,train=DIGEST,val=SAT_SHA,n=1000,unique=500,groups=79,
                radius=RADIUS,arms=list(MODES),primary="anchor_path - local_hard",metric="edge",
                pairs=list(map(list,PAIRS)),code={p:checksum(Path(p)) for p in files})


def apply(job):
    t,image,digest = job
    path = src.OUT/(t+".npz")
    require(checksum(path)==digest, "Different reference tile")
    with np.load(path,allow_pickle=False) as d:
        values = {k:d[k] for k in (src.BASE,BASE,src.HARD)}
    rgb = src.images.read_image(image)
    direct,local = values[src.BASE],values[BASE]
    out,eligible = review(rgb,direct,values[src.HARD],local)
    require(all(((m==direct)|(m==local)).all() and int((m!=local).sum())<=eligible for m in out.values()),
            "Unrelated label changed")
    return t,dict(**{src.BASE:direct,BASE:local},**out),eligible,checksum(image)


def predictions(tiles,check):
    index = parse(src.OUT/"index.json")
    require(len(tiles)==500 and set(index)==set(tiles), "Unmatched inputs")
    jobs = [(t,tiles[t],index[t]) for t in sorted(tiles)]
    result = {}
    with Pool(5) as pool:
        for t,maps,n,digest in pool.imap(apply,jobs):
            guard()
            path = OUT/(t+".npz")
            if not check and not path.exists():
                require(not (OUT/"index.json").exists(), "Missing prediction")
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f,**maps)
                tmp.replace(path)
            with np.load(path,allow_pickle=False) as d:
                require(set(d.files)==set(NAMES) and all(np.array_equal(m,d[k]) for k,m in maps.items()),
                        "Different generated map")
            result[t] = dict(sha=checksum(path),image=digest,eligible=n)
            if len(result)%100==0:
                print("Checked",len(result),flush=True)
    path = OUT/"index.json"
    if not check and not path.exists():
        write(path,result)
    require(parse(path)==result,"Different review coverage")
    return result


def score(dest,root,val,index):
    def read(t):
        guard()
        p = OUT/(t+".npz")
        require(checksum(p)==index[t]["sha"], "Prediction changed")
        with np.load(p,allow_pickle=False) as d:
            return {k:d[k] for k in NAMES}

    rows = defaultdict(list)
    for r in val:
        rows[key(r)].append(r)
    counts = {k:defaultdict(Counter) for k in NAMES}
    edits = {k:Counter() for k in MODES}
    for t,pair in rows.items():
        maps = read(t)
        y = target(root,pair[0])
        valid = y!=255
        band = valid & (src.guide.prior.zones.areas(y)==1)
        base = maps[BASE]
        for k,z in maps.items():
            if k in MODES:
                changed = valid & (z!=base)
                good,bad = changed&(z==y),changed&(base==y)
                edits[k].update(changed=int(changed.sum()),corrected=int(good.sum()),damaged=int(bad.sum()),
                    valid=int(valid.sum()),band=int(band.sum()),band_corrected=int((band&good).sum()),
                    band_damaged=int((band&bad).sum()),band_wrong=int((band&(z!=y)).sum()),
                    band_before=int((band&(base!=y)).sum()))
            for r in pair:
                c = r["foreground"]
                p,g = z==c,y==c
                v = counts[k][c]
                v.update(edge_counts(*map(torch.from_numpy,(p,g,valid))))
                v.update(n=1,empty=int(not g.any()),tp=int((p&g).sum()),
                         fp=int((p&~g&valid).sum()),fn=int((~p&g).sum()))
    scores = {k:score_land(v) for k,v in counts.items()}
    stamp = dict(plan=checksum(OUT/"plan.json"),index=checksum(OUT/"index.json"),rows=scores,n=1000,unique=500)
    write(dest/"scores.json",stamp)
    report = compare_maps(src.guide.OUT,root,val,scores,read,PAIRS)
    ref = parse(src.OUT/"audit.json")
    require(all(report["rows"][k]==ref["rows"][k] for k in (BASE,src.BASE)) and
            len(report["effects"])==len(PAIRS)==8,"Different controls")
    for k,e in edits.items():
        gain = np.trace(report["rows"][k]["matrix"])-np.trace(ref["rows"][BASE]["matrix"])
        require(e["valid"]==130963121 and e["band"]==17081964 and gain==e["corrected"]-e["damaged"] and
                e["band_before"]==ref["edits"][BASE]["band_wrong"] and
                e["band_wrong"]==e["band_before"]+e["band_damaged"]-e["band_corrected"],"Invalid edit counts")
    report.update(reference=REF,plan=stamp["plan"],scores=checksum(dest/"scores.json"),index=stamp["index"],
                  eligible=sum(v["eligible"] for v in index.values()),edits=edits)
    gallery(val,read,MODES,report,dest/"private-gallery.json")
    report["gallery"] = checksum(dest/"private-gallery.json")
    write(dest/"audit.json",report)


def main(task):
    torch.set_num_threads(2)
    require(__debug__ and not torch.cuda.is_available() and task in ("prepare","run","check"),"CPU only")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan()
        path = OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Changed analysis plan")
        print("Plan",checksum(path),flush=True)
        train = training("land")
        root,val = validation("land",train)
        tiles = {key(r):root/r["images"][0] for r in val}
        require(len(val)==1000 and len(tiles)==500 and set(tiles).isdisjoint(map(key,train))
                and all(len(r["images"])==1 and tiles[key(r)]==root/r["images"][0] for r in val),
                "Invalid RGB cohort")
        if task=="prepare":
            t = sorted(tiles)[0]
            _,maps,_,_ = apply((t,tiles[t],parse(src.OUT/"index.json")[t]))
            require(all(m.shape==(512,512) for m in maps.values()), "Invalid fixture")
            print("Verified three rules on the same RGB image",flush=True)
            return
        index = predictions(tiles,task=="check")
        if task=="check":
            with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
                score(Path(tmp),root,val,index)
                for name in ("scores.json","audit.json","private-gallery.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name),"Different recomputation")
        elif not (OUT/"audit.json").exists():
            score(OUT,root,val,index)
        guard()
        require(plan()==cfg, "Inputs changed during review")
        print("Verified",checksum(OUT/"audit.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
