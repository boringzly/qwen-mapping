"""Frozen SAM 3.1 visual features on the training split. No box, text or label input."""
import fcntl
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import interpolate

from scripts.map_data import ROOT, DATA, SAT_SHA, DIGEST, key, rgb, training, validation, write
from scripts.night import checksum, parse, require
from scripts.sam31 import Sam31, SOURCE, WEIGHT

OUT = ROOT/"sam-land-cache"
THREADS,PARTS = 8,3
SHAPE = (512,64,64)


def guard():
    require(not torch.cuda.is_available() and shutil.disk_usage(ROOT).free>330*1024**3 and
            not any((d/"stop").exists() for d in (ROOT,OUT)),"Paused, low disk or wrong device")


def spec():
    return dict(train=DIGEST,val=SAT_SHA,weight=WEIGHT,source=SOURCE,n=9100,parts=PARTS,
                threads=THREADS,torch=str(torch.__version__),shape=list(SHAPE),storage="fp16",
                inputs="RGB",features=["vision_features","interactive.vision_features"],
                mapping="72x72 to 64x64 bilinear align_corners=False",
                code={s:checksum(Path(s)) for s in ("scripts/sam_land_cache.py","scripts/sam31.py",
                                                    "scripts/map_data.py")})


@torch.inference_mode()
def encode(sam,image):
    require(image.dtype==np.uint8 and image.shape==(512,512,3) and torch.get_num_threads()==THREADS,
            "Expected native 512 RGB")
    with torch.autocast("cpu",dtype=torch.bfloat16):
        out = sam.proc.set_image(Image.fromarray(image))["backbone_out"]
    pair = [out["vision_features"],out["interactive"]["vision_features"]]
    require(all(t.shape==(1,256,72,72) and t.dtype==torch.bfloat16 for t in pair),"Unexpected SAM features")
    z = interpolate(torch.cat(pair,dim=1).float(),(64,64),mode="bilinear",align_corners=False)
    z = z[0].half().contiguous()
    require(tuple(z.shape)==SHAPE and torch.isfinite(z).all() and not torch.equal(z[:256],z[256:]),
            "Invalid features")
    return z.numpy()


def artifact(row):
    require(row["split"]=="train" and row["task"]=="segment" and row["dataset"]=="land-cover-v2"
            and row["size"]==[512,512] and len(row["images"])==1,"Only 512 training tiles are cacheable")
    return OUT/(key(row)+".npy")


def load(row,record):
    path = artifact(row)
    require(checksum(path)==record["sha"] and checksum(DATA/row["images"][0])==record["rgb"],
            "Changed training image or feature tensor")
    z = np.load(path,allow_pickle=False)
    require(z.dtype==np.float16 and z.shape==SHAPE and np.isfinite(z).all(),"Invalid cached grid")
    return z


def worker(rows,part,plan):
    require(part in range(PARTS),"Wrong worker")
    net = None
    done = OUT/f"worker{part}.json"
    if done.exists():
        return
    items = rows[part::PARTS]
    index = {}
    for row in items:
        guard()
        path = artifact(row)
        info = path.with_suffix(".json")
        if not info.exists():
            if net is None:
                net = Sam31()
            image = checksum(DATA/row["images"][0])
            z = encode(net,rgb(DATA,row)[0])
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f,z,allow_pickle=False)
            tmp.replace(path)
            write(info,dict(key=path.stem,plan=plan,sha=checksum(path),rgb=image))
        record = parse(info)
        require(record["plan"]==plan and record["key"]==path.stem,"Mismatched training entry")
        load(row,record)
        index[path.stem] = record
        write(OUT/f"progress{part}.json",dict(n=len(index),total=len(items),plan=plan))
        if len(index)==1 or len(index)%25==0 or len(index)==len(items):
            print("Checked",part,len(index),len(items),flush=True)
    write(done,index)


def publish(rows,plan):
    index = {}
    for i in range(PARTS):
        shard = parse(OUT/f"worker{i}.json")
        require(set(shard)=={key(r) for r in rows[i::PARTS]},"Incomplete training shard")
        index.update(shard)
    require(len(index)==len(rows)==9100,"Incomplete training set")
    for row in rows:
        guard()
        p = artifact(row)
        info = index[p.stem]
        require(info==parse(p.with_suffix(".json")) and info["key"]==p.stem and info["plan"]==plan,
                "Artifact metadata changed")
        load(row,info)
    write(OUT/"index.json",index)
    write(OUT/"checked.json",dict(plan=plan,n=len(index),index=checksum(OUT/"index.json")))
    print("Verified",checksum(OUT/"checked.json"),flush=True)


def main(task):
    torch.set_num_threads(THREADS)
    guard()
    require(task in ("prepare","publish",*map(str,range(PARTS))),"Unexpected task")
    OUT.mkdir(exist_ok=True)
    with (OUT/(task+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = training("land")
        _,val = validation("land",rows)
        require(not {key(r) for r in rows}.intersection(key(r) for r in val),"Train/val overlap")
        for row in rows:
            artifact(row)
        path = OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,spec())
        require(parse(path)==spec(),"Changed cache protocol")
        plan = checksum(path)
        if task=="prepare":
            print("Prepared",len(rows),plan,flush=True)
        elif task=="publish":
            publish(rows,plan)
        else:
            worker(rows,int(task),plan)


if __name__=="__main__":
    main(sys.argv[1])
