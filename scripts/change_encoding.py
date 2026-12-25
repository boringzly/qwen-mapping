"""Frozen image encoder cache for matched change specialists. Training images only."""
from collections import Counter
import fcntl
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from scripts import map_aligned as aligned
from scripts.map_data import CD_SHA, DATA, DIGEST, ROOT, key, rgb, training, validation, write
from scripts.night import checksum, parse, require

OUT = ROOT/"cd-encoding"
PARTS = 3
THREADS = 8


def guard():
    require(not (ROOT/"stop").exists() and not (OUT/"stop").exists(), "Paused")
    require(shutil.disk_usage(OUT).free > 120*1024**3, "Insufficient disk")


def protocol():
    return dict(train=DIGEST,validation=CD_SHA,parts=PARTS,threads=THREADS,vae=aligned.DIGESTS[aligned.VAE],
                revision=aligned.REVISION,n=13200,code={k:checksum(Path(k)) for k in
                ("scripts/change_encoding.py","scripts/map_data.py","scripts/map_aligned.py","scripts/map_flux.py")})


@torch.inference_mode()
def encode(net,frames):
    require(len(frames)==2 and all(f.shape==frames[0].shape and f.dtype==np.uint8 for f in frames),
            "Expected two matched RGB arrays")
    h,w,c = frames[0].shape
    require(h==w and h in (512,1024) and c==3, "Unexpected native resolution")
    x = torch.from_numpy(np.stack(frames)).permute(0,3,1,2).float()/127.5-1
    z = net.encode(x.bfloat16()).latent_dist.mode().half()
    require(z.shape==(2,32,h//8,w//8) and torch.isfinite(z).all(), "Invalid feature geometry")
    return z.contiguous().numpy()


def artifact(row):
    require(row["split"]=="train" and row["dataset"]=="cd" and row["task"]=="change",
            "Training cache cannot read validation data")
    return OUT/(key(row)+".npy")


def load(row,digest):
    path = artifact(row)
    require(checksum(path)==digest, "Changed change features")
    data = np.load(path,allow_pickle=False)
    w,h = row["size"]
    require(data.shape==(2,32,h//8,w//8) and data.dtype==np.float16 and np.isfinite(data).all(),
            "Invalid training grid")
    return data


def worker(rows,part):
    require(part in range(PARTS), "Unknown worker")
    marker = OUT/f"worker{part}.json"
    with (OUT/f"worker{part}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if marker.exists():
            return
        net = None
        index = {}
        for row in rows[part::PARTS]:
            guard()
            path = artifact(row)
            meta = path.with_suffix(".json")
            if not meta.is_file():
                if net is None:
                    net = aligned.encoder()
                array = encode(net,rgb(DATA,row))
                tmp = path.with_suffix(".part")
                with tmp.open("wb") as stream:
                    np.save(stream,array,allow_pickle=False)
                tmp.replace(path)
                write(meta,dict(plan=checksum(OUT/"plan.json"),sha=checksum(path)))
            info = parse(meta)
            require(info["plan"]==checksum(OUT/"plan.json"), "Changed cache configuration")
            load(row,info["sha"])
            index[path.stem] = info["sha"]
            if len(index)==1 or len(index)%50==0:
                print("Checked",part,len(index),flush=True)
        write(marker,index)


def main(task):
    torch.set_num_threads(THREADS)
    require(not torch.cuda.is_available(), "CPU-only encoding")
    OUT.mkdir(parents=True,exist_ok=True)
    guard()
    rows = training("change")
    _,val = validation("change",rows)
    require(Counter(tuple(r["size"]) for r in rows)=={(512,512):7692,(1024,1024):5508}
            and not {key(r) for r in rows}.intersection(key(r) for r in val), "Epoch or split drift")
    plan = OUT/"plan.json"
    if task=="prepare" and not plan.exists():
        write(plan,protocol())
    require(parse(plan)==protocol(), "Different encoding protocol")
    if task=="prepare":
        print("Ready",len(rows),checksum(plan),flush=True)
    elif task=="publish":
        index = {}
        for part in range(PARTS):
            shard = parse(OUT/f"worker{part}.json")
            require(set(shard)=={key(r) for r in rows[part::PARTS]}, "Incomplete worker")
            index.update(shard)
        require(len(index)==len(rows), "Missing features")
        for row in rows:
            path = artifact(row)
            require(parse(path.with_suffix(".json"))==dict(plan=checksum(plan),sha=index[path.stem]) and
                    checksum(path)==index[path.stem],"Changed pair")
        write(OUT/"index.json",index)
        write(OUT/"checked.json",dict(plan=checksum(plan),n=len(index),sha=checksum(OUT/"index.json")))
        print("Verified",len(index),flush=True)
    else:
        worker(rows,int(task))


if __name__=="__main__":
    main(sys.argv[1])
