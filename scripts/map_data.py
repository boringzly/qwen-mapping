"""Frozen data and taxonomy for class-map research. No generator sees a validation mask."""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image

from qwen_rs.landcover import LABELS
from scripts.night import EVAL, atomic, require, checksum, read, check_val
from scripts.scale_data import DATA, TRAIN
from scripts.scale import DIGEST
from scripts.extension_experiment import DATA as EXT

ROOT = Path("runs/maps-v1")
SAT = EXT/"satellite"
SAT_SHA = "f455395b6e430baeab576db476e8801ba4c9a4a92106e262c0c065ce73544f72"
VAL = "instructions_val.jsonl"
CD, CD_SHA, N = EVAL["change"]
PALETTE = np.array([[0,0,0],[255,255,0],[0,100,0],[0,0,255],[128,255,0],[255,0,0],
                    [255,255,255],[0,255,255],[255,0,255],[160,80,0],[128,128,128]],np.uint8)


def key(row):
    return hashlib.sha256(json.dumps(row["images"],ensure_ascii=False).encode()).hexdigest()


def training(task):
    require(task in ("land","change") and checksum(DATA/TRAIN)==DIGEST,"Unverified training input")
    rows={}
    for r in read(DATA/TRAIN):
        if r["dataset"]!=("land-cover-v2" if task=="land" else "cd"):
            continue
        require(r["split"]=="train" and r["task"]==("segment" if task=="land" else "change"),"Invalid split")
        k=key(r)
        if k in rows:
            require(task=="land" and rows[k]["mask"]==r["mask"] and rows[k]["group"]==r["group"],"Tile conflict")
        else:
            rows[k]=r
    require(len(rows)==(9100 if task=="land" else 13200),"Unexpected training size")
    return [rows[k] for k in sorted(rows)]


def validation(task,train):
    base,digest,total=(SAT,SAT_SHA,1000) if task=="land" else (CD,CD_SHA,22248)
    check_val(base,digest)
    rows=list(read(base/VAL))
    require(len(rows)==total and all(r["split"]=="val" for r in rows),"Invalid validation input")
    require(not ({r["group"] for r in rows}&{r["group"] for r in train}),"Train/val group overlap")
    if task=="land":
        require(len({key(r) for r in rows})==500 and len({r["group"] for r in rows})==79
                and all(r["query"]==LABELS[r["foreground"]] for r in rows),"Unexpected satellite panel")
    return base,rows


def rgb(root,r):
    return [np.array(Image.open(root/p).convert("RGB")) for p in r["images"]]


def target(root,r):
    mask=np.array(Image.open(root/r["mask"]))
    require(mask.shape==tuple(r["size"][::-1]) and mask.dtype==np.uint8,"Different label grid")
    if r["task"]=="change":
        require(r["foreground"]==255 and ((mask==0)|(mask==255)).all(),"Invalid change mask")
        return (mask==255).astype(np.uint8)
    require(((mask<len(LABELS))|(mask==255)).all(),"Invalid land mask")
    return mask


def paint(mask):
    return PALETTE[np.where(mask==255,0,mask)]


def save_png(path,a):
    tmp=path.with_suffix(".part")
    Image.fromarray(a).save(tmp,format="PNG")
    tmp.replace(path)


def write(path,data):
    atomic(path,json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True))


if __name__=="__main__":
    for task in ("land","change"):
        tr=training(task)
        base,va=validation(task,tr)
        print(task,len(tr),len(va),np.unique(target(DATA,tr[0])),np.unique(target(base,va[0])))
