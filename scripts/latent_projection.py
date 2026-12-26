"""Test local color constraints on previously frozen maps, without rerunning the generator."""
from collections import Counter,defaultdict
from contextlib import redirect_stdout
import fcntl
from io import StringIO
from multiprocessing import Pool
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from qwen_rs.diagnostics import edge_counts
from qwen_rs import latent_projection as rule
from scripts import land_latent as source
from scripts.aligned_audit import compare_maps
from scripts.land_detail_audit import gallery
from scripts.map_data import ROOT,DIGEST,SAT_SHA,PALETTE,key,training,validation,write,target
from scripts.map_specialist import score_land
from scripts.night import checksum,parse,require
from scripts.sam_panel import url


OUT=ROOT/"latent-projection"
BASE=source.OUT
REFERENCE="0582a6f2a7badc8dd74f6c5cbd5810a64cf0d0fac3aedb5a5d0e84e19a09f01d"
MODEL="0d6871b028c90e2c468cd3a66cb15d9d5848eb9caa83280ca46b8d9b42538dcc"
OLD=("semantic","generated","rotated")
PAIRS=tuple((k,arm) for k in ("semantic","generated") for arm in rule.ARMS[:3])+(
    ("supported","projected"),("supported","strict"),("rotated_strict","strict"),("rotated","generated"))


def guard():
    source.guard()
    require(not (OUT/"stop").exists(),"Review paused")


def plan():
    require(checksum(BASE/"plan.json")==REFERENCE and checksum(BASE/"inference.json")==MODEL and
            parse(BASE/"inference.json")==dict(plan=REFERENCE,weights=checksum(BASE/"epoch.pt")),
            "Changed generator")
    code={p:checksum(Path(p)) for p in ("qwen_rs/latent_projection.py","scripts/latent_projection.py",
        "scripts/aligned_audit.py","scripts/land_detail_audit.py","scripts/map_data.py","qwen_rs/diagnostics.py")}
    return dict(source=REFERENCE,frozen=MODEL,train=DIGEST,val=SAT_SHA,radius=rule.RADIUS,
                distance=rule.COLOR_RADIUS,arms=list(rule.ARMS),pairs=list(map(list,PAIRS)),code=code)


def parent():
    files=("plan.json","inference.json","predictions.json","rgb-index.json","scores.json",
           "audit.json","private-gallery.json")
    require((BASE/"verified.sha256").read_text().splitlines()==
            [checksum(BASE/f)+"  "+f for f in files],"Parent not fully verified")
    report=parse(BASE/"audit.json")
    scores=parse(BASE/"scores.json")
    require(report["train"]==DIGEST and report["val"]==SAT_SHA and report["plan"]==REFERENCE and
            report["reference"]==source.REFERENCE and report["scores"]==checksum(BASE/"scores.json") and
            report["colors"]==checksum(BASE/"rgb-index.json") and scores["index"]==checksum(BASE/"predictions.json")
            and report["weights"]==scores["weights"]==checksum(BASE/"epoch.pt") and
            report["gallery"]==checksum(BASE/"private-gallery.json") and report["n"]==1000 and
            report["unique"]==500 and report["groups"]==79,"Different generation cohort")
    return report


def read_image(path):
    with Image.open(path) as f:
        return np.array(f)


def project(job):
    # Deliberately no reference masks, sample metadata or instructions.
    tile,masks,raw_record=job
    guard()
    desc=BASE/"rgb"/(tile+".json")
    require(checksum(desc)==raw_record and parse(desc)["config"]==MODEL,"Changed RGB index")
    colors={}
    for k,digest in parse(desc)["hashes"].items():
        path=BASE/"rgb"/(tile+"-"+k+".png")
        require(digest==checksum(path),"Generated pixels changed")
        colors[k]=read_image(path)
    maps={}
    for k in OLD:
        path=BASE/k/(tile+".png")
        require(checksum(path)==masks[k],"Changed decoder result")
        maps[k]=read_image(path)
    new,g,r,support,near=rule.restrict(maps["semantic"],colors["generated"],colors["rotated"],PALETTE)
    require(np.array_equal(g,maps["generated"]) and np.array_equal(r,maps["rotated"]),"Palette mismatch")
    return tile,{**maps,**new,"support":support,"near":near}


def predictions(tiles,check):
    index=parse(BASE/"predictions.json")
    raw=parse(BASE/"rgb-index.json")
    require(set(tiles)==set(raw) and len(index)==2000,"Wrong prediction set")
    jobs=[(tile,{k:index[k+tile] for k in OLD},raw[tile]) for tile in tiles]
    records={}
    with Pool(6) as pool:
        for i,(tile,arrays) in enumerate(pool.imap(project,jobs),1):
            guard()
            path=OUT/(tile+".npz")
            if not check and not path.exists():
                require(not (OUT/"index.json").exists(),"Sealed archive is incomplete")
                tmp=path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f,**arrays)
                tmp.replace(path)
            with np.load(path,allow_pickle=False) as saved:
                require(set(saved.files)==set(arrays) and all(np.array_equal(v,saved[k]) for k,v in arrays.items()),
                        "Changed projection")
            records[tile]=checksum(path)
            if i%100==0:
                print("Maps",i,flush=True)
    if not check and not (OUT/"index.json").exists():
        write(OUT/"index.json",records)
    require(parse(OUT/"index.json")==records,"Changed projection archive")
    return records


def score(dest,root,rows,records,prior):
    stats={k:defaultdict(Counter) for k in rule.ARMS}
    changes=defaultdict(Counter)
    items=defaultdict(list)
    for r in rows:
        items[key(r)].append(r)
    def load(tile):
        guard()
        p=OUT/(tile+".npz")
        require(checksum(p)==records[tile],"Changed output")
        with np.load(p,allow_pickle=False) as data:
            return {k:data[k] for k in data.files}
    def read(tile):
        d=load(tile)
        return {k:d[k] for k in (*OLD,*rule.ARMS)}
    def edits(name,mask,p,base,y):
        changes[name].update(changed=int(mask.sum()),corrected=int((mask&(p==y)).sum()),
                             damaged=int((mask&(base==y)).sum()))
    for tile,rs in items.items():
        data=load(tile)
        y=target(root,rs[0])
        valid=y!=255
        base=data["semantic"]
        g=data["generated"]
        for k,active in (("local",data["support"]),("absent",~data["support"])):
            for name,ok in (("near",data["near"]),("far",~data["near"])):
                edits(k+"_"+name,valid&(base!=g)&active&ok,g,base,y)
        for k in rule.ARMS:
            m=data[k]
            edits(k,valid&(m!=base),m,base,y)
            for row in rs:
                c=row["foreground"]
                a,b=m==c,y==c
                edges=edge_counts(*map(torch.from_numpy,(a,b,valid)))
                stats[k][c].update(edges)
                stats[k][c].update(n=1,empty=int(not b.any()),tp=int((a&b).sum()),
                                   fp=int((a&~b&valid).sum()),fn=int((~a&b).sum()))
    for field in ("changed","corrected","damaged"):
        require(sum(changes[k][field] for k in ("local_near","local_far","absent_near","absent_far"))
                ==prior["edits"]["generated"][field],"Generated edits mismatch")
    new={k:score_land(v) for k,v in stats.items()}
    digest=checksum(OUT/"index.json")
    write(dest/"scores.json",dict(rows=new,index=digest,n=1000,unique=500,plan=checksum(OUT/"plan.json")))
    original=parse(BASE/"scores.json")["rows"]
    controls={**{k:original[k] for k in OLD},**new}
    report=compare_maps(BASE,root,rows,controls,read,PAIRS)
    require(all(report["rows"][k]==prior["rows"][k] for k in OLD),"Changed reference scores")
    report.update(parent_scores=prior["scores"],scores=checksum(dest/"scores.json"),edits=changes,index=digest,
                  plan=checksum(OUT/"plan.json"),reference=checksum(BASE/"audit.json"))
    gallery(rows,read,rule.ARMS,report,dest/"private-gallery.json")
    previews=[]
    for i in range(10):
        tile=parse(ROOT/"flux"/f"{i*20}.counts.json")["tile"]
        previews.append({k:url(read_image(BASE/"rgb"/(tile+"-"+k+".png"))) for k in source.ARMS[1:]})
    write(dest/"private-raw.json",dict(source=prior["gallery"],items=previews))
    report.update(gallery=checksum(dest/"private-gallery.json"),raw=checksum(dest/"private-raw.json"))
    write(dest/"audit.json",report)


def main(task):
    torch.set_num_threads(2)
    require(__debug__ and task in ("prepare","run","check"),"Unknown operation")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        path=OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,plan())
        require(parse(path)==plan(),"Changed projection plan")
        print("Plan",checksum(path),flush=True)
        if task=="prepare":
            return
        prior=parent()
        rows=training("land")
        root,val=validation("land",rows)
        tiles=sorted(set(map(key,val)))
        require(len(tiles)==500 and set(tiles).isdisjoint(map(key,rows)),"Overlapping tiles")
        check=task=="check"
        records=predictions(tiles,check)
        if not check and not (OUT/"audit.json").exists():
            score(OUT,root,val,records,prior)
        if check:
            with TemporaryDirectory() as folder,redirect_stdout(StringIO()):
                score(Path(folder),root,val,records,prior)
                for name in ("scores.json","private-raw.json","private-gallery.json","audit.json"):
                    require(checksum(Path(folder)/name)==checksum(OUT/name),"Replay failed for "+name)
            require(parent()==prior,"Changed source")
            print("Replayed",checksum(OUT/"audit.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
