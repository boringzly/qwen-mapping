"""Enlarge only the training split. Keep A intact, with one visit per distinct land tile."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

from qwen_rs.data import datasets, spatial_weights
from scripts import zoom
from scripts.coverage_data import BATCH
from scripts.night import atomic, check_val, checksum, parse, read, require
from scripts.ratio_data import COUNTS, indexed
from scripts.sunday_changes import ROOT, PREVIOUS, FULL, audit_change, instruction, band, verify_pixels
from scripts.sunday_data import DATA as SUNDAY, VAL, check_tiles, link, POOL
from scripts.zoom_data import draw

DATA = Path("runs/scale-input-v1")
TRAIN = zoom.TRAIN
FULL4 = "40e678587606e7079392665eb49fb79aba9eaca53a455bf3b198725cd6066b46"
WINDOWS = ("08b33bc7550c1d95ad902db9106f34ceb03a49384b69e3f3a9fe5a26d46c2df1",
           "ba380d1d40667e8809e07cdb1f0bc5480087da8f43eb73d8b017b9cc4e92bea3",
           "396a93461d9e27e0fff2ada155daced87ab0b1ce1bb3d0847c2c6a50b6ae1d14")
MIX = {0:1800,1:360,2:690,3:450}


def extra_windows():
    paths = [POOL/"more", SUNDAY/"third", SUNDAY/"fourth"]
    for path, digest in zip(paths,WINDOWS,strict=True):
        require(checksum(path/"windows.json")==digest,"Changed extra window index")
    check_tiles([{},*[parse(path/"windows.json") for path in paths]])
    require(checksum(SUNDAY/"full4"/TRAIN)==FULL4,"Changed full4 training split")
    extra = [r for r in read(SUNDAY/"full4"/TRAIN) if r["dataset"]=="land-cover-v2"
             and r["images"][0].split("/")[0] in {"more","third","fourth"}]
    require(len(extra)==12600 and len({r["images"][0] for r in extra})==6300, "Window count drift")
    return extra


def expanded_changes(base):
    require(checksum(ROOT/"cd-full-v1"/TRAIN)==FULL,"Changed change pool")
    rows,_ = audit_change(ROOT)
    earlier = [*(ROOT/p for p in PREVIOUS), SUNDAY/"full4", SUNDAY/"small4",
               zoom.coverage.DATA, zoom.data("fresh")[0], zoom.data("fresh77")[0]]
    seen = {r["images"][0] for src in earlier for r in read(src/TRAIN) if r.get("dataset")=="cd"}
    prior = [r for r in indexed(ROOT/"change-index-v1","train",COUNTS["train"])
             if "error" not in r and instruction(r,"train","train")["images"][0] in seen]
    require(len(rows)==200190 and len(prior)==len(seen)==25721,"Previous pair index drift")
    blocked = {h for r in prior for h in r["hashes"]}
    by_path = {instruction(r,"train","train")["images"][0]:r for r in rows}
    old = [r for r in base if r["dataset"]=="cd"]
    slots = [by_path[r["images"][0]] for r in old]
    require(Counter(map(band,slots))==MIX,"A area balance drift")
    pools = defaultdict(list)
    for row in rows:
        pools[tuple(row["size"]),band(row)].append(row)
    rng = random.Random(1225)
    for pool in pools.values():
        rng.shuffle(pool)
    picked = draw(slots*3,pools,blocked)
    require(Counter(map(band,picked))=={k:v*3 for k,v in MIX.items()},"Extra area balance drift")
    print("New training pairs",len(picked),"verifying both dates and labels",flush=True)
    with ThreadPoolExecutor(max_workers=3) as workers:
        for i,_ in enumerate(workers.map(verify_pixels,picked),1):
            if i%2000==0:
                print("checked",i,flush=True)
    return [dict(instruction(r,"train","train"),instruction=src["instruction"])
            for r,src in zip(picked,old*3,strict=True)]


def audit(rows):
    require(len(rows)==len({r["id"] for r in rows})==37000 and
            all(r["split"]=="train" and r["dataset"]!=BATCH for r in rows),"Invalid training cohort")
    tasks = Counter(r["task"] for r in rows)
    require(tasks==dict(segment=21400,change=13500,detect=2100),"Task distribution drift")
    lands = [r for r in rows if r["dataset"]=="land-cover-v2"]
    require(len(lands)==18200 and len({r["images"][0] for r in lands})==9100 and
            len({r["images"][0] for r in rows if r["dataset"]=="cd"})==13200,"Reused tile")
    require(all((DATA/p).is_file() for r in rows for p in r["images"]+([r["mask"]] if "mask" in r else [])),
            "Missing asset")
    print("Training instructions",dict(tasks),"land groups",len({r["group"] for r in lands}),flush=True)


def main():
    require(not (DATA/"verified.json").exists(),"Dataset already frozen")
    src, digest = zoom.data("fresh")
    require(checksum(src/TRAIN)==digest and checksum(zoom.data("fresh77")[0]/TRAIN)==zoom.data("fresh77")[1],
            "Training source changed")
    check_val(src,zoom.VALID)
    base = list(read(src/TRAIN))
    DATA.mkdir(exist_ok=True)
    for path in src.iterdir():
        if path.is_dir() or path.name==VAL:
            link(DATA/path.name,path)
    for key in ("more","third","fourth"):
        link(DATA/key,SUNDAY/"full4"/key)
    check_val(DATA,zoom.VALID)
    land = extra_windows()
    print("Validated 6300 additional land windows",flush=True)
    rows = base+land+expanded_changes(base)
    audit(rows)
    payload = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows)
    if not (DATA/TRAIN).exists():
        atomic(DATA/TRAIN,payload)
    require((DATA/TRAIN).read_text()==payload,"Refusing to replace a different manifest")
    ds,_,_ = datasets(DATA,768,True)
    pairs = ds.pair_queries(42,4)
    require(len(ds.items)==37000 and len(ds)==27168 and pairs==9832 and ds.enable_land()==9700,
            "Invalid joint training budget")
    weights = spatial_weights(ds.items)
    print("Spatial weights",[(k,round(w,4)) for k,w in weights.items() if k[0]=="change" or k[1]=="land-cover-v2"])
    record = dict(digest=checksum(DATA/TRAIN),units=len(ds),pairs=pairs)
    print(record,flush=True)
    atomic(DATA/"verified.json",json.dumps(record))


if __name__=="__main__":
    main()
