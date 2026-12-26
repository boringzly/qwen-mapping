"""Does the frozen FLUX.2 color check also help independently trained Qwen + SAM experts?"""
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
from scripts import land_code_check as prior, land_mixer as mix, land_registration as reg
from scripts.aligned_audit import compare_maps
from scripts.land_detail_audit import gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, training, validation, target, write
from scripts.map_specialist import score_land
from scripts.night import checksum, parse, require


OUT = ROOT/"sam-code-check"
REFERENCE = "646ed380cbbf2a4b6e47959973e9be1285767fb8bd298206b5cd72659e501aa5"
TRUST = {
    reg.OUT:"ed893c7f9ea22fbcadd4d7ff01a8da990872fd7de84db5da71df8adf848a2890",
    mix.OUT:"226eb3261bd2ec34d7019deaf188950e9fc95374f6636b1ea2f950f5ff634cf8",
    prior.OUT:"a0671c5784b2ccbaaf0a32cd6b6290f588001f38d7a762a6d89168b2a20513ee",
}
MODELS = {"to_center":reg.OUT, "mix_local":mix.OUT}
DESIGN = {name+"_"+head:(name,"code_"+head) for name in MODELS for head in ("plain","boundary")}
PAIRS = tuple((name,k) for k,(name,_) in DESIGN.items()) + tuple(
    (base,k+"_boundary") for k in MODELS for base in (k+"_plain","checked_boundary"))


def guard():
    prior.guard()
    mix.guard()
    reg.guard()
    require(not (OUT/"stop").exists(), "Paused")


def plan():
    require(parse(prior.OUT/"plan.json")==prior.plan() and checksum(prior.OUT/"audit.json")==REFERENCE,
            "Different projection study")
    for folder,digest in TRUST.items():
        path = folder/"verified.sha256"
        require(checksum(path)==digest,"Unrecognized source")
        for line in path.read_text().splitlines():
            sha,name = line.split("  ")
            require(checksum(folder/name)==sha,"Changed predictions")
    return dict(reference=REFERENCE,train=DIGEST,val=SAT_SHA,groups=79,unique=500,n=1000,
                radius=4,color_radius=48,inputs={k.name:v for k,v in TRUST.items()},
                design={k:list(v) for k,v in DESIGN.items()},pairs=list(map(list,PAIRS)),
                code={p:checksum(Path(p)) for p in ("scripts/land_code_check.py","scripts/sam_code_check.py",
                                                   "scripts/run_sam_code_check.sh")})


def predict(job):
    # No validation masks or instructions are available to the gate.
    tile,source,rgb,original = job
    path = prior.OUT/(tile+".npz")
    require(checksum(path)==source, "Changed control")
    with np.load(path,allow_pickle=False) as control:
        maps = {"checked_boundary":control["checked_boundary"]}
        path = prior.source.OUT/"rgb"/(tile+".json")
        require(checksum(path)==rgb,"Changed RGB manifest")
        meta = parse(path)
        for name,folder in MODELS.items():
            path = folder/name/(tile+".png")
            require(checksum(path)==original[name],"Changed reference map")
            maps[name] = prior.old.read_image(path)
        for checked,head in prior.HEADS.items():
            code,near = prior.source.origin.cache.colors(prior.raw_image(tile,head,meta))
            apply = prior.inference.combine
            require(np.array_equal(code,control[head]) and
                    np.array_equal(apply(control["semantic"],code,near),control[checked]),"Different code rule")
            for k,(name,arm) in DESIGN.items():
                if arm==head:
                    maps[k] = apply(maps[name],code,near)
    return tile,maps


def predictions(tiles,check):
    ref = parse(prior.OUT/"index.json")
    raw = parse(prior.source.OUT/"rgb-index.json")
    inputs = {k:parse(folder/"predictions.json") for k,folder in MODELS.items()}
    require(set(tiles)==set(ref)==set(raw) and len(tiles)==500,"Unmatched maps")
    jobs = [(t,ref[t],raw[t],{k:v[k+t] for k,v in inputs.items()}) for t in tiles]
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
            changes[name].update(changed=int(changed.sum()),damaged=int((changed&(a[ref]==y)).sum()),
                                 corrected=int((changed&(z==y)).sum()))
            for r in rows:
                c = r["foreground"]
                p,g = z==c,y==c
                stats[name][c].update(edge_counts(*map(torch.from_numpy,(p,g,valid))))
                stats[name][c].update(n=1,empty=int(not g.any()),tp=int((p&g).sum()),
                                      fp=int((p&~g&valid).sum()),fn=int((~p&g).sum()))
    results = {k:score_land(v) for k,v in stats.items()}
    baseline = {k:parse(folder/"audit.json")["rows"][k] for k,folder in MODELS.items()}
    baseline["checked_boundary"] = parse(prior.OUT/"audit.json")["rows"]["checked_boundary"]
    controls = {k:{f:v[f] for f in ("seven","ten","classes")} for k,v in baseline.items()}
    scores = dict(plan=checksum(OUT/"plan.json"),index=checksum(OUT/"index.json"),rows=results,n=1000,unique=500)
    write(dest/"scores.json",scores)
    report = compare_maps(prior.source.OUT,root,val,{**controls,**results},read,PAIRS)
    require(all(report["rows"][k]==v for k,v in baseline.items()) and len(report["effects"])==8,
            "Baseline replay mismatch")
    for name,(base,_) in DESIGN.items():
        def correct(k):
            return int(np.trace(report["rows"][k]["matrix"]))
        e = changes[name]
        require(e["corrected"]-e["damaged"]==correct(name)-correct(base),"Inconsistent changes")
    report.update(reference=REFERENCE,scores=checksum(dest/"scores.json"),index=scores["index"],
                  edits=changes,plan=scores["plan"],sam_weights={k:parse(folder/"audit.json")["weights"]
                                                               for k,folder in MODELS.items()})
    gallery(val,read,tuple(DESIGN),report,dest/"private-gallery.json")
    report["gallery"] = checksum(dest/"private-gallery.json")
    write(dest/"audit.json",report)


def main(task):
    torch.set_num_threads(2)
    require(__debug__ and task in ("prepare","run","check"), "Unknown action")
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
                for name in ("scores.json","audit.json","private-gallery.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name),"Replay mismatch "+name)
        elif not (OUT/"audit.json").exists():
            score(OUT,root,rows,records)
        guard()
        require(plan()==cfg,"Changed sources")
        print("Verified",checksum(OUT/"audit.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
