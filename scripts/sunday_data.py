"""Freeze matched passes without rewriting earlier segmentation or change data."""
from collections import Counter
import json
import hashlib

from PIL import Image
from qwen_rs.data import datasets
from scripts.weekend import ABC, POOL, TRAIN, FROZEN, VALID, audit
from scripts.weekend_data import VAL
from scripts.sunday_windows import DATA, MORE
from scripts.extension_manifest import replace, link
from scripts.night import atomic, read, parse, require, checksum, check_val

COHORTS = {
    # (satellite pass, change pass, enrich small positives)
    "fresh2": [(0,0,0),(1,1,0)],
    "small2": [(0,0,0),(1,1,1)],
    "loop4":  [(0,0,0),(1,0,0),(0,0,0),(1,0,0)],
    "cd4":    [(0,0,0),(1,1,0),(0,2,0),(1,3,0)],
    "full4":  [(i,i,0) for i in range(4)],
    "small4": [(i,i,int(i>0)) for i in range(4)],
}


def pass_rows(base, windows, changes, visit):
    rows = base.copy()
    for key,t in windows.items():
        offset = 9000+int(key)*2
        rows[offset:offset+2] = replace(rows[offset:offset+2],t)
    if changes:
        positions = [i for i,r in enumerate(base) if r.get("dataset")=="cd"]
        for i,item in zip(positions,changes,strict=True):
            r = rows[i]
            require(r["size"]==item["size"] and r["dataset"]==item["dataset"] and
                    r["task"]==item["task"]=="change" and item["split"]=="train","Unexpected switch")
            rows[i] = dict(item,instruction=r["instruction"])
    require(all(a["instruction"]==b["instruction"] for a,b in zip(base,rows,strict=True)), "Query drift")
    if not visit:
        return rows
    return [dict(r,id=r["id"]+f"-visit{visit+1}",pair_visit=visit) for r in rows]


def materialize(name, rows):
    scale = len(COHORTS[name])
    dest = DATA/name
    dest.mkdir(exist_ok=True)
    for p in (ABC/"B").iterdir():
        if p.is_dir() or p.name==VAL:
            link(dest/p.name,p)
    link(dest/"more",POOL/"more")
    for d in ("third","fourth"):
        link(dest/d,DATA/d)
    check_val(dest, VALID)
    require(len(rows)==len({r["id"] for r in rows})==14600*scale,"Query budget")
    require(Counter(r["task"] for r in rows)==dict(segment=8800*scale,change=3600*scale,detect=2200*scale),
            "Task distribution")
    changes = {r["images"][0] for r in rows if r.get("dataset")=="cd"}
    window_count = len({r["images"][0] for r in rows if r.get("dataset")=="land-cover-v2"})
    require(len(changes)==(3300 if name=="loop4" else 3300*scale) and
            window_count==(9100 if name in ("full4","small4") else 4900), "Unmatched unique images")
    path = dest/TRAIN
    payload = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows)
    if path.exists():
        require(path.read_text()==payload,"Refuse to change a frozen cohort")
    else:
        atomic(path,payload)
    train,_,_ = datasets(dest,768,True)
    for seed in (42,77):
        pairs = train.pair_queries(seed,4)
        require(pairs==3532*scale and len(train)==11068*scale, "Pairing budget")
    record = dict(train=checksum(path),pairs=pairs,units=len(train))
    atomic(dest/"verified.json",json.dumps(record))
    print(name,record,len(changes),window_count,flush=True)
    return record


def check_tiles(windows):
    seen = set()
    for batch in windows[1:]:
        require(len(batch)==2100,"Insufficient windows")
        for t in batch.values():
            require(t["split"]=="train" and t["sha"] not in seen,"Invalid slot")
            seen.update((t["sha"],t["reverse"]))
            for key,digest,mode in (("image","sha","RGB"),("mask","label","L")):
                root = POOL if t[key].startswith("more/") else DATA
                with Image.open(root/t[key]) as im:
                    require(im.size==(512,512) and im.mode==mode and
                            hashlib.sha256(im.tobytes()).hexdigest()==t[digest],"Satellite raster drift")


def main():
    for rel,expected in (
        ("third/windows.json","ba380d1d40667e8809e07cdb1f0bc5480087da8f43eb73d8b017b9cc4e92bea3"),
        ("fourth/windows.json","396a93461d9e27e0fff2ada155daced87ab0b1ce1bb3d0847c2c6a50b6ae1d14"),
        ("changes.json","8196e1d21266637cb6dd494b26eeb0715914616c1895eb9eaa55ebd3b314e111")):
        require(checksum(DATA/rel)==expected,"Staged selection drift")
    require(checksum(ABC/"B"/TRAIN)==audit()["train"]["B"] and
            checksum(POOL/"wide"/TRAIN)==FROZEN["wide"] and checksum(POOL/"more/windows.json")==MORE,
            "Earlier input drift")
    windows = [{},parse(POOL/"more/windows.json"),parse(DATA/"third/windows.json"),parse(DATA/"fourth/windows.json")]
    check_tiles(windows)
    base = list(read(ABC/"B"/TRAIN))
    changes = parse(DATA/"changes.json")
    require(len(changes)==3 and len(base)==14600,"Missing passes")
    summary = {}
    for name,passes in COHORTS.items():
        rows = []
        for visit,(sw,cd,enrich) in enumerate(passes):
            replacements = changes[cd-1][enrich] if cd else []
            rows.extend(pass_rows(base, windows[sw], replacements, visit))
        if name=="loop4":
            require(rows[:29200]==list(read(POOL/"wide"/TRAIN)),"First two passes differ from wide")
        summary[name]=materialize(name,rows)
    atomic(DATA/"audit.json",json.dumps(summary,sort_keys=True))
    print("Verified",checksum(DATA/"audit.json"),flush=True)


if __name__=="__main__":
    main()
