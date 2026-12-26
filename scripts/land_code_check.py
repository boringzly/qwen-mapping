"""Replay the existing inference guard on two matched, frozen FLUX.2 map heads."""
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import fcntl
from io import StringIO
from multiprocessing import Pool
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from qwen_rs.diagnostics import edge_counts
from scripts import land_code_loss as source, latent_predict as inference, latent_projection as old
from scripts.aligned_audit import compare_maps
from scripts.land_detail_audit import gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, training, validation, target, write
from scripts.map_specialist import score_land
from scripts.night import checksum, parse, require
from scripts.sam_panel import url


OUT = ROOT / "land-code-check"
TRIAL = "bf75b1d9072157df5028d2b82008309b6c3621cec7b8a2a26089696766ce723b"
PROJECTION = "65c6bb29b2be250df3ceec9a4c8c25405cafb58ce478dc7474f6bd5af8a5448e"
TRUST = {
    source.OUT:"f299342d23a284b13c4c3edc868f331595dd5987be3369c9d1992346e026a495",
    old.OUT:"0c2bbbb83450fb123dd74854abe74707994530db50dfd5907a590bf09b201c3f",
    old.BASE:"a94ea358fd190b46150467cc0add2a7f2f093d0614fc24547b6c1a1a6291586e",
}
HEADS = {"checked_plain":"code_plain", "checked_boundary":"code_boundary"}
PAIRS = tuple((k,name) for name,raw in HEADS.items() for k in ("semantic","strict",raw)) + (
    ("checked_plain","checked_boundary"),)


def guard():
    source.guard()
    old.guard()
    require(not (OUT/"stop").exists() and shutil.disk_usage(ROOT).free > 300*1024**3, "Paused or low disk")


def plan():
    for root,digest in TRUST.items():
        path = root/"verified.sha256"
        require(checksum(path)==digest, "Unrecognized archive")
        for line in path.read_text().splitlines():
            sha,name = line.split("  ")
            require(checksum(root/name)==sha, "Changed input")
    require(checksum(source.OUT/"audit.json")==TRIAL and checksum(old.OUT/"audit.json")==PROJECTION and
            parse(source.OUT/"plan.json")==source.plan() and parse(old.OUT/"plan.json")==old.plan() and
            (inference.RADIUS,inference.COLOR_RADIUS)==(4,48), "Different source or rule")
    code = {p:checksum(Path(p)) for p in ("scripts/land_code_check.py","scripts/run_land_code_check.sh",
            "scripts/latent_predict.py","scripts/latent_projection.py","scripts/map_flux.py",
            "scripts/aligned_audit.py","scripts/extension_scores.py","scripts/land_detail_audit.py",
            "qwen_rs/latent_projection.py","qwen_rs/diagnostics.py")}
    return dict(source=TRIAL,projection=PROJECTION,train=DIGEST,val=SAT_SHA,n=1000,groups=79,unique=500,
                heads=HEADS,pairs=list(map(list,PAIRS)),code=code,radius=4,color_radius=48)


def raw_image(tile,k,meta):
    path = source.OUT/"rgb"/(tile+"-"+k+".png")
    require(checksum(path)==meta["hashes"][k], "Changed RGB")
    return old.read_image(path)


def predict(job):
    # Only saved predictions, never prompts, labels or valid-area masks.
    tile,ref_hash,rgb_hash,binding,hashes = job
    path = old.OUT/(tile+".npz")
    require(checksum(path)==ref_hash,"Different saved control")
    with np.load(path,allow_pickle=False) as d:
        maps = {k:d[k] for k in ("semantic","strict")}
    path = source.OUT/"rgb"/(tile+".json")
    require(checksum(path)==rgb_hash, "Changed color index")
    meta = parse(path)
    require(meta["config"]==binding and set(meta["hashes"])==set(source.ARMS), "Wrong head")
    for name,k in HEADS.items():
        code,near = source.origin.cache.colors(raw_image(tile,k,meta))
        path = source.OUT/k/(tile+".png")
        require(checksum(path)==hashes[k] and np.array_equal(old.read_image(path),code), "Changed palette")
        maps[k] = code
        maps[name] = inference.combine(maps["semantic"],code,near)
    return tile,maps


def predictions(tiles,check):
    frozen = checksum(source.OUT/"inference.json")
    index = parse(source.OUT/"predictions.json")
    raw = parse(source.OUT/"rgb-index.json")
    ref = parse(old.OUT/"index.json")
    require(set(tiles)==set(raw)==set(ref) and len(index)==2000,"Wrong panel")
    jobs = [(t,ref[t],raw[t],frozen,{k:index[k+t] for k in HEADS.values()}) for t in tiles]
    records = {}
    with Pool(6) as pool:
        for tile,maps in pool.imap(predict,jobs):
            guard()
            path = OUT/(tile+".npz")
            if not check and not path.exists():
                require(not (OUT/"index.json").exists(),"Missing sealed prediction")
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f,**maps)
                tmp.replace(path)
            with np.load(path,allow_pickle=False) as data:
                require(set(data.files)==set(maps) and all(np.array_equal(v,data[k]) for k,v in maps.items()),
                        "Different paired prediction")
            records[tile] = checksum(path)
            if len(records)%100==0:
                print("Checked predictions",len(records),flush=True)
    path = OUT/"index.json"
    if not check and not path.exists():
        write(path,records)
    require(len(records)==500 and parse(path)==records,"Incomplete prediction set")
    return records


def score(dest,root,rows,records):
    def read(tile):
        guard()
        path = OUT/(tile+".npz")
        require(checksum(path)==records[tile],"Changed outcome")
        with np.load(path,allow_pickle=False) as d:
            return {k:d[k] for k in d.files}

    items = defaultdict(list)
    counts = {k:defaultdict(Counter) for k in HEADS}
    edits = {k:Counter() for k in HEADS}
    for row in rows:
        items[key(row)].append(row)
    for tile,rs in items.items():
        maps = read(tile)
        y = target(root,rs[0])
        v = y!=255
        for k,c in counts.items():
            mask,base = maps[k],maps["semantic"]
            changed = v & (mask!=base)
            edits[k].update(valid=int(v.sum()),changed=int(changed.sum()),corrected=int((changed&(mask==y)).sum()),
                            damaged=int((changed&(base==y)).sum()))
            for r in rs:
                label = r["foreground"]
                p,g = mask==label,y==label
                c[label].update(edge_counts(*map(torch.from_numpy,(p,g,v))))
                c[label].update(n=1,empty=int(not g.any()),tp=int((p&g).sum()),
                                fp=int((p&~g&v).sum()),fn=int((~p&g).sum()))
    results = {k:score_land(c) for k,c in counts.items()}
    digest = checksum(OUT/"index.json")
    write(dest/"scores.json",dict(plan=checksum(OUT/"plan.json"),index=digest,n=1000,unique=500,rows=results))
    prior = parse(source.OUT/"audit.json")["rows"]
    projection = parse(old.OUT/"audit.json")["rows"]
    controls = {k:prior[k] for k in ("semantic",*HEADS.values())}
    controls["strict"] = projection["strict"]
    require(prior["semantic"]==projection["semantic"], "Different classifier")
    summary = {k:{f:v[f] for f in ("seven","ten","classes")} for k,v in controls.items()}
    report = compare_maps(source.OUT,root,rows,{**summary,**results},read,PAIRS)
    require(all(report["rows"][k]==v for k,v in controls.items()) and
            len(report["effects"])==len(PAIRS), "Reference replay failed")
    def errors(k):
        matrix = np.array(report["rows"][k]["matrix"])
        return int(matrix.sum()-np.trace(matrix))
    for name,e in edits.items():
        require(e["damaged"]-e["corrected"]==errors(name)-errors("semantic"), "Edit totals differ")
    report.update(source=TRIAL,projection=PROJECTION,source_scores=report["scores"],edits=edits,index=digest,
                  scores=checksum(dest/"scores.json"),plan=checksum(OUT/"plan.json"))
    gallery(rows,read,tuple(HEADS),report,dest/"private-gallery.json")
    examples = []
    for j in range(10):
        tile = parse(ROOT/"flux"/f"{j*20}.counts.json")["tile"]
        meta = parse(source.OUT/"rgb"/(tile+".json"))
        examples.append({k:url(raw_image(tile,k,meta)) for k in source.ARMS})
    write(dest/"private-raw.json",dict(source=TRIAL,items=examples))
    report.update(gallery=checksum(dest/"private-gallery.json"),raw=checksum(dest/"private-raw.json"))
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
                for name in ("scores.json","audit.json","private-raw.json","private-gallery.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name),"Replay mismatch "+name)
        elif not (OUT/"audit.json").exists():
            score(OUT,root,rows,records)
        guard()
        require(plan()==cfg,"Changed sources")
        print("Verified",checksum(OUT/"audit.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
