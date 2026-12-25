"""Private training-only Qwen3-VL-4B vision feature cache, before token merging."""
import fcntl
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

import pixels
from scripts import map_aligned as aligned
from scripts.map_data import ROOT, DATA, DIGEST, SAT_SHA, key, training, validation, write
from scripts.night import checksum, parse, require


MODEL = Path("/models/Qwen3-VL-4B-Instruct")
FILES = {
    "config.json":"edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d",
    "preprocessor_config.json":"27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "model-00001-of-00002.safetensors":"30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9",
    "model-00002-of-00002.safetensors":"046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6",
}
OUT = ROOT/"qwen-land-cache"
PARTS,THREADS = 4,8


def guard():
    require(not any((d/"stop").exists() for d in (ROOT,OUT,ROOT/"land-fusion")), "Paused")
    require(shutil.disk_usage(OUT).free>150*1024**3, "Low disk")


def spec():
    return dict(model=MODEL.name,files=FILES,train=DIGEST,val=SAT_SHA,n=9100,parts=PARTS,
                threads=THREADS,layers=[12,24],size=512,dtype="bf16",storage="fp16",
                code={p:checksum(Path(p)) for p in ("pixels.py","scripts/qwen_land_cache.py",
                    "scripts/map_data.py","scripts/map_aligned.py")})


def encoder():
    require(all(checksum(MODEL/k)==h for k,h in FILES.items()), "Qwen base weights changed")
    visual = pixels.load_visual(MODEL).bfloat16()
    require(len(visual.blocks)==24 and sum(p.numel() for p in visual.parameters())==415347712 and
            not visual.training and all(not t.requires_grad for t in visual.parameters()), "Unexpected tower")
    return visual


@torch.inference_mode()
def encode(net,x):
    require(x.shape==(1,3,512,512) and x.dtype==torch.float32 and (x.abs()<=1).all(), "Expected native RGB")
    z = pixels.features(net,x[:,None]).half().contiguous()
    require(z.shape==(1,2048,32,32) and torch.isfinite(z).all(), "Invalid vision features")
    return z[0].numpy()


def artifact(r):
    require(r["split"]=="train" and r["task"]=="segment" and r["dataset"]=="land-cover-v2"
            and r["size"]==[512,512] and len(r["images"])==1, "Unexpected training tile")
    return OUT/(key(r)+".npy")


def load(r,sha):
    path = artifact(r)
    require(checksum(path)==sha, "Changed image features")
    z = np.load(path,allow_pickle=False)
    require(z.shape==(2048,32,32) and z.dtype==np.float16 and np.isfinite(z).all(), "Invalid cache format")
    return z


def worker(rows,part,digest):
    require(part in range(PARTS), "Unexpected shard")
    marker = OUT/f"worker{part}.json"
    if marker.exists():
        return
    index = {}
    net = None
    for r in rows[part::PARTS]:
        guard()
        path = artifact(r)
        meta = path.with_suffix(".json")
        if not meta.exists():
            if net is None:
                net = encoder()
            z = encode(net,aligned.images(DATA,[r]))
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                np.save(f,z,allow_pickle=False)
            tmp.replace(path)
            write(meta,dict(plan=digest,sha=checksum(path),key=path.stem))
        info = parse(meta)
        require(info["plan"]==digest and info["key"]==path.stem, "Wrong feature metadata")
        load(r,info["sha"])
        index[path.stem] = info["sha"]
        if len(index)==1 or len(index)%50==0:
            print("checked",part,len(index),flush=True)
    write(marker,index)


def publish(rows,digest):
    index = {}
    for j in range(PARTS):
        shard = parse(OUT/f"worker{j}.json")
        require(set(shard)=={key(r) for r in rows[j::PARTS]}, "Incomplete training feature shard")
        index.update(shard)
    require(len(index)==len(rows)==9100, "Unmatched features")
    for r in rows:
        p = artifact(r)
        require(parse(p.with_suffix(".json"))==dict(plan=digest,sha=index[p.stem],key=p.stem)
                and checksum(p)==index[p.stem], "Changed cache entry")
    write(OUT/"index.json",index)
    write(OUT/"checked.json",dict(n=len(index),plan=digest,index=checksum(OUT/"index.json")))
    print("Verified",len(index),flush=True)


def main(task):
    torch.set_num_threads(THREADS)
    require(not torch.cuda.is_available(), "CPU only")
    OUT.mkdir(exist_ok=True,parents=True)
    guard()
    require(task in ("prepare","publish",*map(str,range(PARTS))), "Unknown task")
    with (OUT/f"{task}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = training("land")
        _,val = validation("land",rows)
        require(not {key(r) for r in rows}.intersection(key(r) for r in val), "Train/val tile collision")
        for r in rows:
            artifact(r)
        plan = OUT/"plan.json"
        if task=="prepare" and not plan.exists():
            write(plan,spec())
        require(parse(plan)==spec(), "Changed feature plan")
        digest = checksum(plan)
        if task=="prepare":
            print("Prepared",len(rows),digest,flush=True)
        elif task=="publish":
            publish(rows,digest)
        else:
            worker(rows,int(task),digest)


if __name__=="__main__":
    main(sys.argv[1])
