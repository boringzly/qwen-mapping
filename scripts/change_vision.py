"""Training-only native 16 px grids from the frozen Qwen3-VL tower for paired change models."""
from collections import Counter
import fcntl
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

import pixels
from scripts import qwen_land_cache as visual
from scripts.map_data import ROOT, DATA, DIGEST, CD_SHA, key, training, validation, rgb, write
from scripts.night import checksum, parse, require

OUT = ROOT/"cd-vision"
PARTS,THREADS = 3,8
SIZES = {512:7692,1024:5508}


def guard():
    require(not torch.cuda.is_available() and not any((d/"stop").exists() for d in (ROOT,OUT)),
            "Paused or wrong device")
    require(shutil.disk_usage(OUT).free>330*1024**3, "Preserve disk for active runs")


def spec():
    return dict(train=DIGEST,val=CD_SHA,model=visual.MODEL.name,weights=visual.FILES,layers=[12,24],
                grid=16,channels=2048,sizes={str(k):v for k,v in SIZES.items()},frames=2,parts=PARTS,
                threads=THREADS,storage="fp16",compute="bf16",torch=str(torch.__version__),
                code={p:checksum(Path(p)) for p in ("scripts/change_vision.py","pixels.py",
                      "scripts/qwen_land_cache.py","scripts/map_data.py")})


def artifact(r):
    w,h = r["size"]
    require(w==h and w in SIZES and len(r["images"])==2 and r["split"]=="train"
            and r["task"]=="change" and r["dataset"]=="cd","Unexpected training pair")
    return OUT/(key(r)+".npy")


def check(data,n):
    require(n in SIZES and data.shape==(2,2048,n//16,n//16) and data.dtype==np.float16
            and np.isfinite(data).all(), "Wrong temporal feature tensor")
    return data


@torch.inference_mode()
def encode(net,frames):
    require(len(frames)==2 and all(x.dtype==np.uint8 and x.shape==frames[0].shape for x in frames),
            "Expected two RGB dates")
    h,w,c = frames[0].shape
    require(h==w and h in SIZES and c==3, "Expected native resolution")
    # Dates are independent and kept in input order. Never mix adjacent temporal patches.
    out = []
    for image in frames:
        x = torch.from_numpy(image).permute(2,0,1)[None].float()/127.5-1
        z = pixels.features(net,x[:,None])
        require(z.shape==(1,2048,h//16,w//16),"Unexpected token grid")
        out.append(z[0].half().numpy())
    return check(np.stack(out),h)


def load(row,sha):
    path = artifact(row)
    require(checksum(path)==sha,"Changed feature map")
    return check(np.load(path,allow_pickle=False),row["size"][0])


def worker(part,rows,plan):
    marker = OUT/f"worker{part}.json"
    if marker.exists():
        return
    net = None
    index = {}
    for row in rows[part::PARTS]:
        guard()
        path = artifact(row)
        meta = path.with_suffix(".json")
        if not meta.exists():
            if net is None:
                net = visual.encoder()
            a = encode(net,rgb(DATA,row))
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                np.save(f,a,allow_pickle=False)
            tmp.replace(path)
            write(meta,dict(plan=plan,key=path.stem,sha=checksum(path)))
        rec = parse(meta)
        require(rec["plan"]==plan and rec["key"]==path.stem, "Wrong cache source")
        load(row,rec["sha"])
        index[path.stem] = rec["sha"]
        if len(index)==1 or len(index)%25==0:
            write(OUT/f"worker{part}.status.json",dict(plan=plan,n=len(index),total=len(rows)//PARTS))
            print("Checked",part,len(index),flush=True)
    write(marker,index)


def publish(rows,plan):
    index = {}
    for i in range(PARTS):
        shard = parse(OUT/f"worker{i}.json")
        require(set(shard)=={key(r) for r in rows[i::PARTS]}, "Wrong date pair in shard")
        index.update(shard)
    require(len(index)==len(rows)==13200, "Incomplete vision cache")
    for r in rows:
        guard()
        p = artifact(r)
        require(parse(p.with_suffix(".json"))==dict(plan=plan,key=p.stem,sha=index[p.stem])
                and checksum(p)==index[p.stem], "Changed pair")
    write(OUT/"index.json",index)
    write(OUT/"checked.json",dict(n=len(index),plan=plan,sha=checksum(OUT/"index.json")))
    print("Verified",len(index),flush=True)


def main(task):
    torch.set_num_threads(THREADS)
    require(task in ("prepare","publish",*map(str,range(PARTS))), "Unknown shard")
    OUT.mkdir(exist_ok=True,parents=True)
    guard()
    with (OUT/f"{task}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = training("change")
        _,val = validation("change",rows)
        require(Counter(r["size"][0] for r in rows)==SIZES and
                not {key(r) for r in rows}.intersection(key(r) for r in val) and
                len({artifact(r) for r in rows})==13200, "Train/validation overlap or split change")
        p = OUT/"plan.json"
        if task=="prepare" and not p.exists():
            expected = 2*2048*2*sum(v*(k//16)**2 for k,v in SIZES.items())
            require(shutil.disk_usage(OUT).free>expected+330*1024**3,"Insufficient budget")
            write(p,spec())
        require(parse(p)==spec(),"Different cached model")
        if task=="prepare":
            print("Ready",len(rows),checksum(p),flush=True)
        elif task=="publish":
            publish(rows,checksum(p))
        else:
            worker(int(task),rows,checksum(p))


if __name__=="__main__":
    main(sys.argv[1])
