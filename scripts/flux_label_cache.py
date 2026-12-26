"""Encode registered training maps with the frozen FLUX.2 VAE. No validation masks."""
import fcntl
import hashlib
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from scripts import map_aligned as vae
from scripts.map_data import DATA, DIGEST, PALETTE, ROOT, SAT_SHA, key, paint, target, training, validation, write
from scripts.map_flux import colors
from scripts.night import checksum, parse, require


OUT = ROOT/"label-latents"
THREADS = 8
SIZE = 9100


def guard():
    require(__debug__ and not torch.cuda.is_available() and shutil.disk_usage(ROOT).free>300*1024**3 and
            not any((d/"stop").exists() for d in (ROOT,OUT,ROOT/"land-latent")), "CPU only, paused or low disk")


def plan():
    files = ("scripts/flux_label_cache.py","scripts/map_aligned.py","scripts/map_data.py","scripts/map_flux.py")
    return dict(train=DIGEST,held=SAT_SHA,n=SIZE,shape=[32,64,64],dtype="float16",palette=PALETTE.tolist(),
                revision=vae.REVISION,weights=vae.DIGESTS[vae.VAE],threads=THREADS,batch=2,
                code={p:checksum(Path(p)) for p in files})


def checked_rows():
    rows = training("land")
    _,val = validation("land",rows)
    require(len(rows)==SIZE and all(r["split"]=="train" and r["dataset"]=="land-cover-v2" and
            r["task"]=="segment" and r["size"]==[512,512] for r in rows), "Training split only")
    require(not {key(r) for r in rows}.intersection(key(r) for r in val),"Duplicate image")
    return rows


def label(row):
    require(row["split"]=="train" and row["dataset"]=="land-cover-v2" and row["task"]=="segment",
            "Cannot encode a held-out mask")
    y = target(DATA,row)
    return y,hashlib.sha256(y.tobytes()).hexdigest()


@torch.inference_mode()
def encode(net,ys):
    x = torch.from_numpy(np.stack([paint(y) for y in ys])).permute(0,3,1,2).float()/127.5-1
    z = vae.encode(net,x).half().numpy()
    require(np.isfinite(z).all(),"Invalid FLUX label code")
    return z


@torch.inference_mode()
def decode(net,z):
    require(z.shape==(1,32,64,64) and torch.isfinite(z).all(),"Invalid predicted latent")
    y = net.decode(z.bfloat16()).sample[0].float().permute(1,2,0)
    require(y.shape==(512,512,3) and torch.isfinite(y).all(),"Invalid VAE reconstruction")
    return ((y+1)*127.5).round().clamp(0,255).byte().numpy()


def store(path,x):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.save(stream,x,allow_pickle=False)
    tmp.replace(path)


def check_codes(path,n):
    z = np.load(path,allow_pickle=False)
    require(z.dtype==np.float16 and z.shape==(n,32,64,64) and np.isfinite(z).all(),"Label grid changed")
    return z


def pilot(rows,digest):
    net = vae.encoder()
    prototypes = []
    for c in range(len(PALETTE)):
        guard()
        z = encode(net,[np.full((512,512),c,np.uint8)])[0]
        p = z[:,16:48,16:48].astype(np.float32).mean((1,2))
        prototypes.append(p)
        field = torch.from_numpy(p)[None,:,None,None].expand(1,32,64,64).contiguous()
        hard,near = colors(decode(net,field))
        require(((hard==c)&near).mean()>.99,"Palette anchor mismatch")
    path = OUT/"palette.npy"
    store(path,np.stack(prototypes))
    ys = [label(r)[0] for r in rows[:2]]
    z = encode(net,ys)
    for y,t in zip(ys,z,strict=True):
        hard,_ = colors(decode(net,torch.from_numpy(t[None])))
        valid = y!=255
        require(valid.any() and (hard[valid]==y[valid]).mean()>.9,"Training codec failed")
    write(OUT/"pilot.json",dict(plan=digest,palette=checksum(path),train=2,anchors=len(PALETTE)))
    print("Training labels and palette verified",checksum(OUT/"pilot.json"),flush=True)


def palette(digest):
    path = OUT/"palette.npy"
    require(parse(OUT/"pilot.json")==dict(plan=digest,palette=checksum(path),train=2,anchors=11),
            "Changed codebook or pilot")
    table = np.load(path,allow_pickle=False)
    require(table.dtype==np.float32 and table.shape==(11,32) and np.isfinite(table).all(),"Bad codebook")
    return torch.from_numpy(table)


def cache(rows,digest,new):
    folder = OUT/"labels"
    if new:
        folder.mkdir(exist_ok=True)
    final = OUT/"index.json"
    net = None
    index = {}
    for i in range(0,SIZE,2):
        guard()
        batch = rows[i:i+2]
        ys,hashes = zip(*(label(r) for r in batch),strict=True)
        path = folder/f"{i}.npy"
        meta = path.with_suffix(".json")
        if not meta.exists():
            require(new and not final.exists(),"Missing sealed training block")
            if net is None:
                net = vae.encoder()
            store(path,encode(net,ys))
            write(meta,dict(plan=digest,keys=[key(r) for r in batch],labels=list(hashes),sha=checksum(path)))
        info = parse(meta)
        require(info==dict(plan=digest,keys=[key(r) for r in batch],labels=list(hashes),sha=checksum(path)),
                "Wrong training labels")
        check_codes(path,2)
        index[str(i)] = info
        if new and not final.exists() and (i==0 or (i+2)%20==0):
            write(OUT/"progress.json",dict(plan=digest,n=i+2,total=SIZE))
            if i==0 or (i+2)%100==0:
                print("Encoded training maps",i+2,SIZE,flush=True)
    if new and not final.exists():
        write(final,index)
    require(len(index)==4550 and parse(final)==index,"Changed target index")
    report = dict(n=SIZE,plan=digest,index=checksum(final),pilot=checksum(OUT/"pilot.json"))
    mark = OUT/"checked.json"
    if new and not mark.exists():
        write(mark,report)
    require(parse(mark)==report,"Changed label archive")
    print("Verified labels",checksum(mark),flush=True)


def main(task):
    torch.set_num_threads(THREADS)
    require(task in ("prepare","encode","check"),"Invalid stage")
    guard()
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = checked_rows()
        path = OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,plan())
        require(parse(path)==plan(),"Changed target protocol")
        digest = checksum(path)
        print("Plan",digest,flush=True)
        if task=="prepare" and not (OUT/"pilot.json").exists():
            pilot(rows,digest)
        palette(digest)
        if task!="prepare":
            cache(rows,digest,task=="encode")


if __name__=="__main__":
    main(sys.argv[1])
