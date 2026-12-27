"""Test the same frozen palette and local-support rule on multiscale map generation."""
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
from scripts import path_palette as guide
from scripts import latent_predict as inference, latent_projection as images
from scripts.sam_panel import url
from scripts.aligned_audit import compare_maps
from scripts.land_detail_audit import gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, training, validation, target, write
from scripts.map_specialist import score_land
from scripts.night import checksum, parse, require



OUT = ROOT/"path-review"
REFERENCE = "eed48a3b1502fbc26a59595e665ba7671cdc7e6c9c2fd861ff774ce62bb3798a"
PLAN = "6e8b0176f6a6bcc24004526b6cc2aeba7e2d556b0dc1abb02e178014fa46805a"
SEAL = "d18d6613a80a1a94350db440e44f02b0d4931d4b8d1e82696a8842133c470be4"
BASE = guide.source.ARM
SOFT,HARD = guide.ARMS
DESIGN = ("near_hard","local_hard","local_soft","agree_local")
PAIRS = tuple((ref,k) for k in DESIGN for ref in (BASE,SOFT if k=="local_soft" else HARD)) + (
    ("near_hard","local_hard"), ("local_soft","local_hard"), ("local_hard","agree_local"))


def guard():
    guide.guard()
    require(not (OUT/"stop").exists() and not (ROOT.parent/"transfer-v1"/"stop").exists(),"Paused")


def plan():
    guard()
    require(checksum(guide.OUT/"audit.json")==REFERENCE and checksum(guide.OUT/"plan.json")==PLAN
            and parse(guide.OUT/"plan.json")==guide.plan() and (inference.RADIUS,inference.COLOR_RADIUS)==(4,48)
            and (BASE,SOFT,HARD)==("path_square","path_soft","path_hard"),"Different frozen guides")
    for folder,digest in ((guide.OUT,SEAL),(guide.source.OUT,guide.source.SEAL)):
        path = folder/"verified.sha256"
        require(checksum(path)==digest,"Unrecognized source")
        for line in path.read_text().splitlines():
            sha,name = line.split("  ")
            require(checksum(folder/name)==sha,"Changed predictions")
    files = ("scripts/path_review.py","scripts/run_path_review.sh","scripts/latent_predict.py",
             "scripts/land_detail_audit.py","scripts/aligned_audit.py","scripts/latent_projection.py")
    return dict(reference=REFERENCE,parent=PLAN,guide=guide.source.AUDIT,train=DIGEST,val=SAT_SHA,
                groups=79,unique=500,n=1000,primary="local_hard - path_square",
                radius=4,color_radius=48,arms=list(DESIGN),pairs=list(map(list,PAIRS)),
                code={p:checksum(Path(p)) for p in files})


def select(base,soft,hard,soft_near,hard_near):
    """Use only the two generated images and direct classifier. Never consult annotations."""
    for m in (base,soft,hard):
        require(m.dtype==np.uint8 and m.ndim==2 and m.shape==base.shape and m.size and m.max()<=10,
                "Unexpected class map")
    for flag in (soft_near,hard_near):
        require(flag.dtype==np.bool_ and flag.shape==base.shape,"Unexpected palette mask")
    local = inference.combine(base,hard,hard_near)
    return dict(near_hard=np.where(hard_near,hard,base),local_hard=local,
                local_soft=inference.combine(base,soft,soft_near),
                agree_local=np.where(soft_near & (soft==hard),local,base))


def raw_image(tile,arm,meta):
    path = guide.OUT/"rgb"/(tile+"-"+arm+".png")
    require(checksum(path)==meta["hashes"][arm],"Different generated image")
    return images.read_image(path)


def predict(job):
    tile,source,rgb,binding,hashes = job
    path = guide.source.OUT/BASE/(tile+".png")
    require(checksum(path)==source,"Changed multiscale class map")
    maps = {BASE:images.read_image(path)}
    path = guide.OUT/"rgb"/(tile+".json")
    require(checksum(path)==rgb,"Changed generated RGB index")
    meta = parse(path)
    require(meta["config"]==binding and meta["guide"]==source and set(meta["hashes"])==set(guide.ARMS),
            "Wrong model or classifier")
    near = {}
    for arm in guide.ARMS:
        code,near[arm] = guide.codec.colors(raw_image(tile,arm,meta))
        path = guide.OUT/arm/(tile+".png")
        require(checksum(path)==hashes[arm] and np.array_equal(images.read_image(path),code),
                "Palette conversion mismatch")
        maps[arm] = code
    require(maps[BASE].shape==(512,512),"Unaligned predictions")
    maps.update(select(maps[BASE],maps[SOFT],maps[HARD],near[SOFT],near[HARD]))
    return tile,maps


def parents():
    index = parse(guide.source.OUT/"predictions.json")
    return {key[len(BASE):]:v for key,v in index.items() if key.startswith(BASE)}


def predictions(tiles,check):
    ref = parents()
    raw = parse(guide.OUT/"rgb-index.json")
    inputs = parse(guide.OUT/"predictions.json")
    binding = checksum(guide.OUT/"inference.json")
    require(set(tiles)==set(ref)==set(raw) and len(tiles)==500,"Unmatched maps")
    jobs = [(t,ref[t],raw[t],binding,{k:inputs[k+t] for k in guide.ARMS}) for t in tiles]
    index = {}
    with Pool(5) as workers:
        for tile,maps in workers.imap(predict,jobs):
            guard()
            f = OUT/(tile+".npz")
            if not check and not f.exists():
                require(not (OUT/"index.json").exists(),"Sealed file missing")
                tmp = f.with_suffix(".tmp")
                with tmp.open("wb") as handle:
                    np.savez_compressed(handle,**maps)
                tmp.replace(f)
            with np.load(f,allow_pickle=False) as d:
                require(set(d.files)==set(maps) and all(np.array_equal(d[k],v) for k,v in maps.items()),
                        "Prediction mismatch")
            index[tile] = checksum(f)
            if len(index)%100==0:
                print("Checked",len(index),flush=True)
    path = OUT/"index.json"
    if not check and not path.exists():
        write(path,index)
    require(parse(path)==index and len(index)==500,"Incomplete archive")
    return index


def score(dest,root,val,index):
    def read(tile):
        guard()
        path = OUT/(tile+".npz")
        require(checksum(path)==index[tile],"Different frozen prediction")
        with np.load(path,allow_pickle=False) as d:
            return {k:d[k] for k in d.files}

    cases = defaultdict(list)
    for r in val:
        cases[key(r)].append(r)
    stats = {k:defaultdict(Counter) for k in DESIGN}
    changes = {k:Counter() for k in DESIGN}
    for tile,rows in cases.items():
        a = read(tile)
        y = target(root,rows[0])
        valid = y!=255
        band = valid & (guide.prior.zones.areas(y)==1)
        for name in DESIGN:
            z = a[name]
            changed = valid&(z!=a[BASE])
            changes[name].update(valid=int(valid.sum()),changed=int(changed.sum()),damaged=int((changed&(a[BASE]==y)).sum()),
                                 corrected=int((changed&(z==y)).sum()),band=int(band.sum()),
                                 band_damaged=int((changed&band&(a[BASE]==y)).sum()),
                                 band_corrected=int((changed&band&(z==y)).sum()),
                                 band_wrong=int((band&(z!=y)).sum()),band_before=int((band&(a[BASE]!=y)).sum()))
            for r in rows:
                c = r["foreground"]
                p,g = z==c,y==c
                stats[name][c].update(edge_counts(*map(torch.from_numpy,(p,g,valid))))
                stats[name][c].update(n=1,empty=int(not g.any()),tp=int((p&g).sum()),
                                      fp=int((p&~g&valid).sum()),fn=int((~p&g).sum()))
    results = {k:score_land(v) for k,v in stats.items()}
    baseline = {k:parse(guide.OUT/"audit.json")["rows"][k] for k in (BASE,*guide.ARMS)}
    controls = {k:{f:v[f] for f in ("seven","ten","classes")} for k,v in baseline.items()}
    scores = dict(plan=checksum(OUT/"plan.json"),index=checksum(OUT/"index.json"),rows=results,n=1000,unique=500)
    write(dest/"scores.json",scores)
    report = compare_maps(guide.OUT,root,val,{**controls,**results},read,PAIRS)
    require(all(report["rows"][k]==v for k,v in baseline.items()) and len(report["effects"])==len(PAIRS)==11,
            "Baseline replay mismatch")
    for name in DESIGN:
        def correct(k):
            return int(np.trace(report["rows"][k]["matrix"]))
        e = changes[name]
        require(e["corrected"]-e["damaged"]==correct(name)-correct(BASE),"Inconsistent changes")
        require(e["band"]==17081964 and e["valid"]==130963121 and
                e["band_wrong"]==e["band_before"]+e["band_damaged"]-e["band_corrected"],"Band mismatch")
    report.update(reference=REFERENCE,guide=guide.source.AUDIT,source_scores=report["scores"],
                  scores=checksum(dest/"scores.json"),index=scores["index"],edits=changes,plan=scores["plan"])
    gallery(val,read,tuple(DESIGN),report,dest/"private-gallery.json")
    examples = []
    for j in range(10):
        tile = parse(ROOT/"flux"/f"{j*20}.counts.json")["tile"]
        meta = parse(guide.OUT/"rgb"/(tile+".json"))
        examples.append({k:url(raw_image(tile,k,meta)) for k in guide.ARMS})
    write(dest/"private-raw.json",dict(source=REFERENCE,items=examples))
    report["gallery"] = checksum(dest/"private-gallery.json")
    report["raw"] = checksum(dest/"private-raw.json")
    write(dest/"audit.json",report)


def main(task):
    torch.set_num_threads(2)
    require(__debug__ and not torch.cuda.is_available() and task in ("prepare","run","check"), "Unknown action")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        cfg = plan()
        path = OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Different plan")
        print("Plan",checksum(path),flush=True)
        if task=="prepare":
            idx = parents()
            t = sorted(idx)[0]
            rgb = parse(guide.OUT/"rgb-index.json")
            ids = parse(guide.OUT/"predictions.json")
            _,maps = predict((t,idx[t],rgb[t],checksum(guide.OUT/"inference.json"),
                              {k:ids[k+t] for k in guide.ARMS}))
            require(len(maps)==7 and all(v.shape==(512,512) and v.dtype==np.uint8 for v in maps.values()),
                    "Incomplete preview")
            print("Verified frozen inputs and four applications",flush=True)
            return
        train = training("land")
        root,rows = validation("land",train)
        tiles = sorted(set(map(key,rows)))
        require(len(tiles)==500 and set(tiles).isdisjoint(map(key,train)),"Panel mismatch")
        check = task=="check"
        records = predictions(tiles,check)
        if check:
            with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
                score(Path(tmp),root,rows,records)
                for name in ("scores.json","audit.json","private-gallery.json","private-raw.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name),"Replay mismatch "+name)
        elif not (OUT/"audit.json").exists():
            score(OUT,root,rows,records)
        guard()
        require(plan()==cfg,"Changed sources")
        print("Verified",checksum(OUT/"audit.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
