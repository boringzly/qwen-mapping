"""Construct only training substitutions. Previously released validation data remain unchanged."""
from collections import Counter
from pathlib import Path
import json
import random
import shutil

import numpy as np
from PIL import Image
from qwen_rs.data import datasets, Instructions
from scripts.extension_data import digest
from scripts.extension_manifest import replace, link
from scripts.night import atomic, parse, read, require, checksum
from scripts.weekend import ABC, POOL, TRAIN, audit
from scripts.land_experiment import VAL

PARCEL=POOL/"lines"
SOURCE=Path("/source")
BASE=ABC/"B"


def prepare(name,rows,units,seed=42):
    root=POOL/name
    root.mkdir(exist_ok=True,parents=True)
    for p in BASE.iterdir():
        if p.is_dir() or p.name==VAL:
            link(root/p.name,p)
    if name=="wide":
        link(root/"more",POOL/"more")
    if name=="parcel":
        link(root/"lines",PARCEL)
    require(len(rows)==len({r["id"] for r in rows}),"Duplicate request IDs")
    file=root/TRAIN
    payload="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows)
    if file.exists():
        require(file.read_text()==payload, "Do not overwrite changed manifest")
    else:
        atomic(file,payload)
    train,_,_=datasets(root,768,True)
    pairs=train.pair_queries(seed,4)
    require(len(train)==units,"Pairing changed "+name+" "+str(len(train)))
    for r in rows:
        for p in r["images"]+([r["mask"]] if "mask" in r else []):
            require((root/p).is_file(),"Missing asset")
    record=dict(train=checksum(file),pairs=pairs,units=units)
    atomic(root/"verified.json",json.dumps(record))
    print(name,record,flush=True)


def parcel_rows():
    source=parse(Path("runs/parcel-pilot-v1/candidate.json"))
    checks=parse(SOURCE/"metadata/checksums.json")
    require(source["manifest"]==checksum(SOURCE/"manifest.csv"),"Parcel index changed")
    available=[r for r in source["tiles"] if r["split"]=="train" and r["valid"]>=512**2//2]
    val=[r for r in source["tiles"] if r["split"]=="val"]
    rng=random.Random(42)
    chosen=rng.sample([r for r in available if r["boundary"]],405)+[r for r in available if not r["boundary"]]
    require(len(chosen)==420 and len(val)==118 and min(r["col"] for r in chosen)-max(r["col"] for r in val)>=2,
            "Missing holdout buffer")
    rng.shuffle(chosen)
    PARCEL.mkdir(parents=True,exist_ok=True)
    for split,items in (("val",val),("train",chosen)):
        rows=[]
        for i,t in enumerate(items):
            key=f"parcel-{split}-{i}"
            for sub,suffix in (("images","rgb"),("labels","target")):
                rel=sub+"/"+t["key"]+".tif"
                dest=PARCEL/(key+"-"+suffix+".tif")
                if not dest.exists():
                    shutil.copyfile(SOURCE/rel,dest)
                require(checksum(dest)==checks[rel]["sha256"],"Changed boundary file")
                with Image.open(dest) as im:
                    require(im.size==(512,512) and im.mode==("RGB" if sub=="images" else "L"),"Invalid parcel raster")
                    if sub=="images":
                        require(digest(np.asarray(im).transpose(2,0,1))==t["digest"],"RGB decode changed")
            prefix="lines/" if split=="train" else ""
            prompt=("勾出田块之间的界线","提取耕地地块边界","标出每块农田的边界线")[i%3]
            rows.append(dict(id=key,source_id=key,group=f"parcel-{split}-block-{t['row']//5}",task="segment",
                             split=split,dataset="parcel-boundary",category="parcel-line",size=[512,512],foreground=1,
                             class_ids=[0,1],ignore_index=255,images=[prefix+key+"-rgb.tif"],mask=prefix+key+"-target.tif",
                             instruction=prompt if split=="train" else "请勾出图中的耕地地块边界线。"))
        if split=="val":
            atomic(PARCEL/VAL,"".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
        else:
            return rows


def main():
    a=audit()
    for n in ("B","C"):
        require(checksum(ABC/n/TRAIN)==a["train"][n],"Original manifests changed")
    b,c=[list(read(ABC/n/TRAIN)) for n in ("B","C")]
    rng=random.Random(42)
    sat=parse(ABC/"sat.json")["train"]
    air=[i for i in range(2800) if b[9000+2*i]!=c[9000+2*i]]
    low=b.copy()
    for both,budget in ((True,90),(False,50)):
        for i in rng.sample([i for i in air if sat[str(i)]["both"]==both],budget):
            pos=9000+2*i
            low[pos:pos+2]=c[pos:pos+2]
    require(sum(r["images"][0].startswith("air/") for r in low)==280,"Wrong aerial fraction")
    prepare("low",low,11068)
    held=Instructions(POOL/"low","train",768,True)
    require(held.pair_queries(77,4)==3532 and len(held)==11068,"Second seed pairing changed")
    prepare("repeat",b+[dict(r,id=r["id"]+"-visit2",pair_visit=1) for r in b],22136)
    extra=parse(POOL/"more/windows.json")
    require(set(extra)==set(sat),"Different second pass slots")
    second=b.copy()
    for key,t in extra.items():
        i=9000+int(key)*2
        second[i:i+2]=replace(b[i:i+2],t)
    require(len({r["images"][0] for r in (b[9000:]+second[9000:])})==4900,"Different satellite budget")
    require(all(x["instruction"]==y["instruction"] for x,y in zip(b[9000:],second[9000:])), "Prompt drift")
    prepare("wide",b+[dict(r,id=r["id"]+"-visit2",pair_visit=1) for r in second],22136)
    lines=parcel_rows()
    selected=dict(zip(rng.sample(sorted(map(int,sat)),420),lines))
    ref,study=b[:9000],b[:9000]
    for i in range(2800):
        pair=b[9000+2*i:9002+2*i]
        if i in selected:
            ref.append(dict(pair[0],dataset="parcel-reference"))
            study.append(selected[i])
        else:
            ref.extend(pair)
            study.extend(pair)
    for n,rows in (("parcel_ref",ref),("parcel",study)):
        require(len(rows)==14180,"Wrong single-image curriculum")
        prepare(n,rows,11068)
    print("Parcel validation",checksum(PARCEL/VAL),flush=True)


if __name__=="__main__":
    main()
