"""Frozen temporal-independent land-map postprocessing; only predictions are used by preserve()."""
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import fcntl
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from qwen_rs.diagnostics import edge_counts
from qwen_rs.map_lines import RADIUS, preserve, supports
from scripts import palette_review as source, land_zone_audit as zones
from scripts.aligned_audit import compare_maps
from scripts.land_detail_audit import gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, training, validation, target, write
from scripts.map_specialist import score_land
from scripts.night import checksum, parse, require


OUT = ROOT/"map-lines"
PRIOR = "1716a29b10359e71033985c6708eb50d19eda536187ef1d31d23b77ee8cffea8"
INDEX = "78d0d47fd7b83511429cfc95d3ead164baaffd8081e5f4844b08d9277fa31c75"
ZONE = "50d3c5065a06ebc97bce9421d479c4a142568e3650e7d976b9677feef6a3acd7"
BASE = "to_center"
CONTROLS = (BASE,"center_sharp","guard_center_sharp","to_center_boundary")
DESIGN = {"trace_raw":("center_sharp",True), "trace_auto":("to_center_boundary",True),
          "trace_guard":("guard_center_sharp",True), "thin_guard":("guard_center_sharp",False)}
PAIRS = tuple((ref,k) for k,(base,_) in DESIGN.items() for ref in (base,BASE)) + (
    ("thin_guard","trace_guard"), ("trace_auto","trace_guard"))


def guard():
    source.guard()
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    guard()
    stamp = source.OUT/"verified.sha256"
    require(checksum(stamp)=="7c4b438a3eb8477e47565627f149ecec9327cda007acdcbf39050741be4c60ba" and
            parse(source.OUT/"plan.json")==source.plan() and checksum(source.OUT/"audit.json")==PRIOR and
            checksum(source.OUT/"index.json")==INDEX and checksum(zones.OUT/"audit.json")==ZONE and
            parse(zones.OUT/"checked.json")["sha"]==ZONE,"Different frozen reference")
    for line in stamp.read_text().splitlines():
        h,f = line.split("  ")
        require(checksum(source.OUT/f)==h,"Changed palette inputs")
    files = ("scripts/map_lines.py","qwen_rs/map_lines.py","scripts/run_map_lines.sh",
             "scripts/palette_review.py","scripts/land_zone_audit.py","scripts/aligned_audit.py",
             "scripts/land_detail_audit.py","scripts/land_detail.py")
    return dict(train=DIGEST,val=SAT_SHA,n=1000,unique=500,groups=79,prior=PRIOR,index=INDEX,zones=ZONE,
                radius=RADIUS,primary="trace_guard - guard_center_sharp",controls=list(CONTROLS),
                design={k:list(v) for k,v in DESIGN.items()},pairs=list(map(list,PAIRS)),
                code={f:checksum(Path(f)) for f in files})


def predicted(tile,h):
    path = source.OUT/(tile+".npz")
    require(checksum(path)==h,"Changed prediction")
    with np.load(path,allow_pickle=False) as entries:
        maps = {k:entries[k] for k in CONTROLS}
    semantic = maps[BASE]
    require(semantic.shape==(512,512),"Different size")
    narrow,linked = supports(semantic)
    for name,(ref,strict) in DESIGN.items():
        maps[name] = preserve(semantic,maps[ref],linked if strict else narrow)
    return maps


def seal(check):
    source_index = parse(source.OUT/"index.json")
    require(len(source_index)==500,"Unmatched source")
    path = OUT/"index.json"
    index = {}
    for tile,h in source_index.items():
        guard()
        maps = predicted(tile,h)
        p = OUT/(tile+".npz")
        if not check and not p.exists():
            require(not path.exists(),"Missing sealed result")
            tmp = p.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f,**maps)
            tmp.replace(p)
        with np.load(p,allow_pickle=False) as archive:
            require(set(archive.files)==set(maps) and all(np.array_equal(x,archive[k]) for k,x in maps.items()),
                    "Changed output")
        index[tile] = checksum(p)
        if len(index)%100==0:
            print("Sealed",len(index),flush=True)
    if not check and not path.exists():
        write(path,index)
    require(parse(path)==index,"Wrong index")
    return index


def score(root,rows,index,dest):
    def read(tile):
        guard()
        p = OUT/(tile+".npz")
        require(checksum(p)==index[tile],"Mask changed")
        with np.load(p,allow_pickle=False) as data:
            return {k:data[k] for k in data.files}

    grouped = defaultdict(list)
    for r in rows:
        grouped[key(r)].append(r)
    require(len(rows)==1000 and set(grouped)==set(index) and
            len({r["group"] for r in rows})==79,"Wrong cohort")
    stats = {k:defaultdict(Counter) for k in DESIGN}
    edits = {k:Counter() for k in DESIGN}
    band = {k:Counter() for k in (*CONTROLS,*DESIGN)}
    for tile,queries in grouped.items():
        maps = read(tile)
        y = target(root,queries[0])
        valid = y!=255
        boundary = (zones.areas(y)==1)&valid
        for k,p in maps.items():
            road = boundary&(p==6)
            band[k].update(n=int(boundary.sum()),wrong=int(((p!=y)&boundary).sum()),
                           roads=int(((y==6)&boundary).sum()),tp=int((road&(y==6)).sum()),
                           fp=int((road&(y!=6)).sum()))
        for k,(ref,_) in DESIGN.items():
            pred = maps[k]
            diff = (pred!=maps[ref])&valid
            edits[k].update(changed=int(diff.sum()),fixed=int((diff&(pred==y)).sum()),
                            hurt=int((diff&(maps[ref]==y)).sum()),near=int((diff&boundary).sum()))
            for row in queries:
                c = row["foreground"]
                mask,gt = pred==c,y==c
                tally = stats[k][c]
                tally.update(edge_counts(*map(torch.from_numpy,(mask,gt,valid))))
                tally.update(n=1,empty=int(not gt.any()),tp=int((mask & gt).sum()),
                             fp=int((mask&~gt&valid).sum()),fn=int((~mask & gt).sum()))
    values = {k:score_land(v) for k,v in stats.items()}
    original = parse(source.OUT/"audit.json")["rows"]
    frozen = {k:{f:original[k][f] for f in ("seven","ten","classes")} for k in CONTROLS}
    report = compare_maps(source.guide.OUT,root,rows,{**frozen,**values},read,PAIRS)
    require(all(report["rows"][k]==original[k] for k in CONTROLS),"Control drift")
    diag = parse(zones.OUT/"audit.json")["rows"]
    for k in (BASE,"center_sharp"):
        z = diag[k]["band"]
        require(band[k]["tp"]==z["matrix"][6][6] and band[k]["wrong"]==z["errors"] and
                band[k]["roads"]==sum(z["matrix"][6]),"Changed edge reference")
    for k,(ref,_) in DESIGN.items():
        correct = lambda m:int(np.trace(report["rows"][m]["matrix"]))
        require(edits[k]["fixed"]-edits[k]["hurt"]==correct(k)-correct(ref),"Changed edit totals")
    cfg = checksum(OUT/"plan.json")
    write(dest/"scores.json",dict(rows=values,plan=cfg,index=checksum(OUT/"index.json"),n=1000,unique=500))
    report.update(reference=PRIOR,zones=ZONE,plan=cfg,index=checksum(OUT/"index.json"),band=band,
                  edits=edits,scores=checksum(dest/"scores.json"))
    gallery(rows,read,tuple(DESIGN),report,dest/"private-gallery.json")
    report["gallery"] = checksum(dest/"private-gallery.json")
    write(dest/"audit.json",report)


def main(task):
    require(__debug__ and not torch.cuda.is_available() and task in ("prepare","run","check"),"CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan()
        path = OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Different plan")
        print("Plan",checksum(path),flush=True)
        if task=="prepare":
            tile,h = next(iter(parse(source.OUT/"index.json").items()))
            require(len(predicted(tile,h))==8,"Missing outputs")
            return
        index = seal(task=="check")
        train = training("land")
        root,rows = validation("land",train)
        require(set(index).isdisjoint(map(key,train)),"Train overlap")
        if task=="check":
            with TemporaryDirectory() as t,redirect_stdout(StringIO()):
                score(root,rows,index,Path(t))
                for name in ("scores.json","audit.json","private-gallery.json"):
                    require(checksum(Path(t)/name)==checksum(OUT/name),"Different replay")
        elif not (OUT/"audit.json").exists():
            score(root,rows,index,OUT)
        require(plan()==cfg,"Changed plan")
        print(task,checksum(OUT/"audit.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
