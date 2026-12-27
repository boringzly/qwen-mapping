"""Apply the original auto color rule to all three frozen generation inputs, without fitting."""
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
from scripts import palette_guidance as guide, sam_code_check as prior
from scripts import latent_predict as inference, latent_projection as images
from scripts.sam_panel import url
from scripts.aligned_audit import compare_maps
from scripts.land_detail_audit import gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, training, validation, target, write
from scripts.map_specialist import score_land
from scripts.night import checksum, parse, require



OUT = ROOT/"palette-review"
REFERENCE = "c399c221d10d9ef0948d5ec5dd272ebc74c0f20f9ed13ac943843c61efd427a4"
CONTROL = "26c3889323e432e06679c77e60c5aac7d6093586aa8c27180c4a3b33d2303cb5"
TRUST = {
    guide.OUT:"c13cbb3ba2b41435185d2dce8fd6f3318351df5685dfbfdf2925b768b4d988e9",
    prior.OUT:"7b9ab83225b5f5025f7340beb382aab27f9de0f3b46728fa4520f9b273452b39",
}
BASE, AUTO = "to_center", "to_center_boundary"
DESIGN = {"guard_"+k:(BASE,k) for k in guide.ARMS}
PAIRS = tuple((ref,k) for k,(_,arm) in DESIGN.items() for ref in (BASE,AUTO,arm)) + (
    ("guard_original_sharp","guard_center_sharp"), ("guard_center_soft","guard_center_sharp"))


def guard():
    prior.guard()
    guide.guard()
    require(not (OUT/"stop").exists() and not (ROOT.parent/"transfer-v1"/"stop").exists(), "Paused")


def plan():
    require(checksum(guide.OUT/"audit.json")==REFERENCE and checksum(prior.OUT/"audit.json")==CONTROL
            and parse(guide.OUT/"plan.json")==guide.plan() and parse(prior.OUT/"plan.json")==prior.plan()
            and (inference.RADIUS,inference.COLOR_RADIUS)==(4,48),
            "Changed inputs or guard")
    for folder,digest in TRUST.items():
        path = folder/"verified.sha256"
        require(checksum(path)==digest,"Unrecognized source")
        for line in path.read_text().splitlines():
            sha,name = line.split("  ")
            require(checksum(folder/name)==sha,"Changed predictions")
    return dict(reference=REFERENCE,control=CONTROL,train=DIGEST,val=SAT_SHA,groups=79,unique=500,n=1000,
                radius=4,color_radius=48,inputs={k.name:v for k,v in TRUST.items()},
                design={k:list(v) for k,v in DESIGN.items()},pairs=list(map(list,PAIRS)),
                code={p:checksum(Path(p)) for p in ("scripts/palette_review.py","scripts/run_palette_review.sh",
                 "scripts/latent_predict.py","scripts/land_detail_audit.py","scripts/aligned_audit.py")})


def raw_image(tile,arm,meta):
    path = guide.OUT/"rgb"/(tile+"-"+arm+".png")
    require(checksum(path)==meta["hashes"][arm], "Different generated image")
    return images.read_image(path)


def predict(job):
    # Only model predictions are available. No instructions, annotations or validity masks.
    tile,source,rgb,binding,hashes = job
    path = prior.OUT/(tile+".npz")
    require(checksum(path)==source, "Changed saved SAM predictions")
    with np.load(path,allow_pickle=False) as control:
        maps = {k:control[k] for k in (BASE,AUTO)}
    path = guide.OUT/"rgb"/(tile+".json")
    require(checksum(path)==rgb,"Changed generated RGB index")
    meta = parse(path)
    require(meta["config"]==binding and set(meta["hashes"])==set(guide.ARMS), "Wrong model")
    for name,(ref,arm) in DESIGN.items():
        code,near = guide.origin.cache.colors(raw_image(tile,arm,meta))
        path = guide.OUT/arm/(tile+".png")
        require(checksum(path)==hashes[arm] and np.array_equal(images.read_image(path),code),
                "Palette conversion mismatch")
        maps[arm] = code
        maps[name] = inference.combine(maps[ref],code,near)
    return tile,maps


def predictions(tiles,check):
    ref = parse(prior.OUT/"index.json")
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
        for name,(ref,_) in DESIGN.items():
            z = a[name]
            changed = valid&(z!=a[ref])
            changes[name].update(valid=int(valid.sum()),changed=int(changed.sum()),damaged=int((changed&(a[ref]==y)).sum()),
                                 corrected=int((changed&(z==y)).sum()))
            for r in rows:
                c = r["foreground"]
                p,g = z==c,y==c
                stats[name][c].update(edge_counts(*map(torch.from_numpy,(p,g,valid))))
                stats[name][c].update(n=1,empty=int(not g.any()),tp=int((p&g).sum()),
                                      fp=int((p&~g&valid).sum()),fn=int((~p&g).sum()))
    results = {k:score_land(v) for k,v in stats.items()}
    baseline = {k:parse(guide.OUT/"audit.json")["rows"][k] for k in (BASE,*guide.ARMS)}
    old = parse(prior.OUT/"audit.json")["rows"]
    require(old[BASE]==baseline[BASE],"Different classifier")
    baseline[AUTO] = old[AUTO]
    controls = {k:{f:v[f] for f in ("seven","ten","classes")} for k,v in baseline.items()}
    scores = dict(plan=checksum(OUT/"plan.json"),index=checksum(OUT/"index.json"),rows=results,n=1000,unique=500)
    write(dest/"scores.json",scores)
    report = compare_maps(guide.OUT,root,val,{**controls,**results},read,PAIRS)
    require(all(report["rows"][k]==v for k,v in baseline.items()) and len(report["effects"])==len(PAIRS)==11,
            "Baseline replay mismatch")
    for name,(base,_) in DESIGN.items():
        def correct(k):
            return int(np.trace(report["rows"][k]["matrix"]))
        e = changes[name]
        require(e["corrected"]-e["damaged"]==correct(name)-correct(base),"Inconsistent changes")
    report.update(reference=REFERENCE,control=CONTROL,source_scores=report["scores"],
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
            idx = parse(prior.OUT/"index.json")
            t = sorted(idx)[0]
            rgb = parse(guide.OUT/"rgb-index.json")
            ids = parse(guide.OUT/"predictions.json")
            _,maps = predict((t,idx[t],rgb[t],checksum(guide.OUT/"inference.json"),
                              {k:ids[k+t] for k in guide.ARMS}))
            require(len(maps)==8 and all(v.shape==(512,512) and v.dtype==np.uint8 for v in maps.values()),
                    "Incomplete preview")
            print("Verified frozen inputs and three applications",flush=True)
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
