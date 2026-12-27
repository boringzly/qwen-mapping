"""Restore the 30-way labels of the exact training crops and prove parent-mask identity."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
from pathlib import Path
import shutil
import sys

import numpy as np
import rasterio
from rasterio.windows import Window

from qwen_rs.landcover import remap
from scripts.map_data import DATA, DIGEST, EXT, ROOT, key, rgb, target, training, write
from scripts.night import checksum, parse, require

OUT = ROOT/"land-children"
OLD = Path("/data/seg-scenes-v1")
NEW = EXT.parent/"satellite"
FILES = {
    "areas":(Path("/data/land-v2/land.json"),"78dc274b90519233a4e91cce79527a0e96688c8e98d821e59c0c7e86ddc2c081"),
    "sat":(EXT/"sat.json","5a3404dd1aaeca7210f0a1b9db287a504d994d3fccf64e2b590a1f90c53a0dd2"),
    "more":(DATA/"more/windows.json","08b33bc7550c1d95ad902db9106f34ceb03a49384b69e3f3a9fe5a26d46c2df1"),
    "third":(DATA/"third/windows.json","ba380d1d40667e8809e07cdb1f0bc5480087da8f43eb73d8b017b9cc4e92bea3"),
    "fourth":(DATA/"fourth/windows.json","396a93461d9e27e0fff2ada155daced87ab0b1ce1bb3d0847c2c6a50b6ae1d14")}
SPLIT = "922c85ccf8cb6041e0d5cb6c87042627a09641f3ba1c964022da5a33afac89cf"
N = 9100


def guard():
    require(not any((p/"stop").exists() for p in (OUT,ROOT,ROOT.parent/"transfer-v1"))
            and shutil.disk_usage(ROOT).free>300*1024**3,"Paused or low space")


def plan():
    guard()
    require(all(checksum(p)==sha for p,sha in FILES.values()) and
            checksum(EXT.parent/"satellite.split.json")==SPLIT,"Changed training source")
    code = ("scripts/land_children.py","scripts/run_land_children.sh","scripts/map_data.py","qwen_rs/landcover.py")
    return dict(train=DIGEST,sources={k:sha for k,(_,sha) in FILES.items()},split=SPLIT,n=N,
                mapping=remap(np.arange(31,dtype=np.uint8)).tolist(),ignore=255,
                code={p:checksum(Path(p)) for p in code})


def jobs():
    rows = training("land")
    split = parse(EXT.parent/"satellite.split.json")["records"]
    lookup = {}
    for source,(path,_) in FILES.items():
        data = parse(path)
        if source=="areas":
            tiles = (t for pair in data["train"] for t in pair)
        else:
            tiles = (data["train"] if source=="sat" else data).values()
        for t in tiles:
            require(t["split"]=="train","Not a training crop")
            if source=="areas":
                img = t["image"].replace("tiles/","areas/")
                lab = t["mask"].replace("tiles/","areas/")
                group = "scenes-"+t["group"]
                sha,label = t["sha256"],t["label_sha256"]
            else:
                meta = split[t["scene"]]
                require(meta["split"]=="train" and "sat-"+meta["group"]==t["group"],"Unmatched training group")
                img,lab,group,sha,label = (t[k] for k in ("image","mask","group","sha","label"))
            require(img not in lookup and Path(img).parts[0]==source,"Repeated asset")
            lookup[img] = (lab,group,sha,label,t["scene"],t["x"],t["y"])
    order,positions,batches = Counter(),set(),defaultdict(list)
    for row in rows:
        img, = row["images"]
        source = Path(img).parts[0]
        lab,group,sha,label,scene,x,y = lookup[img]
        require(row["split"]=="train" and row["group"]==group and row["mask"]==lab
                and row["size"]==[512,512] and min(x,y)>=0,"Invalid binding")
        src = OLD if source=="areas" else NEW
        order[source] += 1
        positions.add((src,scene,x,y))
        batches[src,scene].append((row,sha,label,x,y))
    require(len(positions)==len(rows)==N and len({r["group"] for r in rows})==414
            and order=={k:(700 if k=="areas" else 2100) for k in FILES},"Incomplete or reused training grid")
    return [(src,scene,data) for (src,scene),data in sorted(batches.items())]


def validate(fine,coarse):
    require(fine.shape==coarse.shape==(512,512) and fine.dtype==coarse.dtype==np.uint8 and
            np.array_equal(remap(fine),coarse),"Fine labels disagree with the frozen training mask")


def load(row,index):
    require(row["split"]=="train" and row["dataset"]=="land-cover-v2","Training only")
    k = key(row)
    file = OUT/(k+".npy")
    require(checksum(file)==index[k],"Changed child mask")
    y = np.load(file,allow_pickle=False)
    require(y.shape==(512,512) and y.dtype==np.uint8,"Invalid child labels")
    return y


def extract(job):
    (src,scene,batch),action = job
    guard()
    meta = parse(src/"index"/(scene+".json"))
    path = src/"labels"/(scene+".tif")
    require(meta["scene"]==scene and checksum(path)==meta["label_hash"],"Changed aligned label")
    grid = meta["image"]
    results = []
    with rasterio.Env(GDAL_CACHEMAX=32000000,GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"),rasterio.open(path) as f:
        require(f.dtypes==("uint8",) and (f.width,f.height)==(grid["width"],grid["height"]) and
                f.crs.to_string()==grid["crs"] and np.allclose(list(f.transform)[:6],grid["transform"],
                atol=1e-12,rtol=0),"Different label grid")
        for row,sha,label,x,y in batch:
            require(row["split"]=="train" and x+512<=f.width and y+512<=f.height,"Wrong window")
            image, = rgb(DATA,row)
            coarse = target(DATA,row)
            require(hashlib.sha256(image.tobytes()).hexdigest()==sha and
                    hashlib.sha256(coarse.tobytes()).hexdigest()==label,"Training bytes changed")
            fine = f.read(1,window=Window(x,y,512,512))
            fine[(image==0).all(axis=2)] = 255
            validate(fine,coarse)
            k = key(row)
            file = OUT/(k+".npy")
            if action=="build" and not file.exists():
                tmp = file.with_suffix(".tmp")
                with tmp.open("wb") as dst:
                    np.save(dst,fine,allow_pickle=False)
                tmp.replace(file)
            require(np.array_equal(np.load(file,allow_pickle=False),fine),"Stored crop differs")
            counts = np.bincount(fine.ravel(),minlength=256)
            results.append((k,checksum(file),row["group"],np.r_[counts[:31],counts[255]]))
    return results


def replay(action):
    batches = jobs()
    if action=="pilot":
        for kind in (OLD,NEW):
            job = next(j for j in batches if j[0]==kind)
            extract(((job[0],job[1],job[2][:2]),"build"))
        print("Verified old and new training windows")
        return
    index = {}
    stats = defaultdict(lambda:np.zeros(32,np.int64))
    support = np.zeros(32,np.int64)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,items in enumerate(pool.map(extract,((j,action) for j in batches)),1):
            for k,sha,group,counts in items:
                require(k not in index and counts.sum()==512*512,"Window mismatch")
                index[k] = sha
                stats[group] += counts
                support += counts>0
            if i%50==0 or i==len(batches):
                print(action,i,len(batches),len(index),flush=True)
    require(len(index)==N and len(stats)==414,"Missing source data")
    f = OUT/"private-index.json"
    if action=="build" and not f.exists():
        write(f,index)
    require(parse(f)==index,"Different fine-label bytes")
    hist = np.stack(list(stats.values()))
    report = dict(plan=checksum(OUT/"plan.json"),train=DIGEST,index=checksum(f),n=N,
                  groups=len(hist),scenes=len(batches),pixels=hist.sum(0).tolist(),tiles=support.tolist(),
                  coverage=(hist>0).sum(0).tolist(),codes=[*range(31),255],mapping=plan()["mapping"])
    path = OUT/"audit.json"
    if action=="build" and not path.exists():
        write(path,report)
    require(report==parse(path),"Replay mismatch")
    print(action,checksum(path),flush=True)


def main(action):
    require(__debug__ and action in ("pilot","build","check"),"Unexpected action")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg,path = plan(),OUT/"plan.json"
        if action=="pilot" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Different plan")
        print("Plan",checksum(path),flush=True)
        replay(action)
        require(cfg==plan(),"Changed inputs")


if __name__=="__main__":
    main(sys.argv[1])
