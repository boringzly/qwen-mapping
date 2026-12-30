"""Construct disjoint new CD pairs and an equal-step replay using only the released training pool."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

from qwen_rs.data import datasets
from scripts import scale_data as base, scale, change_calibration, zoom
from scripts.map_data import validation, training, write
from scripts.night import read, checksum, parse, require, atomic, check_val

ROOT = Path("runs/joint-input-v1")
TRAIN = base.TRAIN
COUNTS = (4800,1200,2400,3600)
EXTRA = sum(COUNTS)
UNITS = scale.UNITS+EXTRA
SEED = 1230154


def select():
    scale.validate()
    require(checksum(base.ROOT/"cd-full-v1"/TRAIN)==base.FULL,"Changed CD pool")
    pool,_ = base.audit_change(base.ROOT)
    require(len(pool)==200190,"Incomplete pool")
    old = [r for r in read(base.DATA/TRAIN) if r["dataset"]=="cd"]
    by_path = {base.instruction(r,"train","train")["images"][0]:r for r in pool}
    # Keep both dates out if either one was in an earlier 4B pool or the screening study.
    earlier = [*(base.ROOT/p for p in base.PREVIOUS),base.SUNDAY/"full4",base.SUNDAY/"small4",
               zoom.coverage.DATA,zoom.data("fresh")[0],zoom.data("fresh77")[0],base.DATA]
    seen = {r["images"][0] for src in earlier for r in read(src/TRAIN) if r.get("dataset")=="cd"}
    prior = [r for r in base.indexed(base.ROOT/"change-index-v1","train",base.COUNTS["train"])
             if "error" not in r and base.instruction(r,"train","train")["images"][0] in seen]
    require(len(seen)==len(prior) and len(old)==13200,"Missing previous training dates")
    blocked = {h for r in prior for h in r["hashes"]}
    for x in change_calibration.select()["fresh"]:
        blocked.update(x["hashes"])
    _,valid = validation("change",training("change"))
    groups = {r["group"] for r in old+valid}
    fresh,repeat = defaultdict(list),defaultdict(list)
    for s in old:
        repeat[base.band(by_path[s["images"][0]]),tuple(s["size"])].append(s)
    for row in pool:
        key = base.band(row),tuple(row["size"])
        if key in repeat and blocked.isdisjoint(row["hashes"]):
            fresh[key].append(row)
    rng = random.Random(SEED)
    for rows in [*fresh.values(),*repeat.values()]:
        rng.shuffle(rows)
    print("Eligible before drawing",[(k,len(fresh[k])) for k in sorted(repeat)],flush=True)
    picked,usage = [],Counter()
    for band,n in enumerate(COUNTS):
        for _ in range(n):
            # Match the old image-size mix within each area band, falling back to available sizes.
            keys = [k for k in repeat if k[0]==band and fresh[k]]
            require(bool(keys),"Not enough disjoint training pairs")
            key = min(keys,key=lambda k:(usage[k]+1)/len(repeat[k]))
            row = fresh[key].pop()
            new = base.instruction(row,"train","train")
            require(new["group"] not in groups and blocked.isdisjoint(row["hashes"]),"Overlapping dates")
            groups.add(new["group"])
            blocked.update(row["hashes"])
            old_row = repeat[key][usage[key]%len(repeat[key])]
            usage[key]+=1
            picked.append((row,new,old_row))
    rng.shuffle(picked)
    with ThreadPoolExecutor(max_workers=3) as workers:
        for i,_ in enumerate(workers.map(base.verify_pixels,(x[0] for x in picked)),1):
            if i%2000==0:
                print("Verified new pairs",i,flush=True)
    return picked


def prepare():
    require(not (ROOT/"ready.json").exists(),"Already prepared")
    picked = select()
    suffix = {"expanded":[],"replay":[]}
    for i,(_,fresh,old) in enumerate(picked):
        for name,item in (("expanded",fresh),("replay",old)):
            # Only human masks on the suffix, including the replay. Same prompt at each matched slot.
            suffix[name].append(dict(item,id=f"joint-{i}",dataset="cd-extension",instruction=old["instruction"]))
    original = (base.DATA/TRAIN).read_text()
    require(original.endswith("\n"),"Original manifest not terminated")
    meta = dict(parent=scale.DIGEST,seed=SEED,extra=list(COUNTS),units=UNITS,pairs=scale.PAIRS_TRAIN,
                old=13200,added=EXTRA,code=checksum(Path("scripts/joint_data.py")),digests={})
    ROOT.mkdir(exist_ok=True)
    for name,extra in suffix.items():
        dest = ROOT/name
        dest.mkdir(exist_ok=True)
        for p in base.DATA.iterdir():
            if p.is_dir() or p.name==base.VAL:
                link=dest/p.name
                if not link.is_symlink():
                    link.symlink_to(p.resolve())
                require(link.resolve()==p.resolve(),"Asset link changed")
        check_val(dest,zoom.VALID)
        payload=original+"".join(json.dumps(r,ensure_ascii=False)+"\n" for r in extra)
        if not (dest/TRAIN).exists():
            atomic(dest/TRAIN,payload)
        require((dest/TRAIN).read_text()==payload and all((dest/p).is_file() for r in extra
                for p in r["images"]+[r["mask"]]),"Missing labels or changed extra rows")
        ds,_,_=datasets(dest,768,True)
        require(len(ds.items)==len({r["id"] for r,*_ in ds.items})==37000+EXTRA and
                ds.pair_queries(42,4)==scale.PAIRS_TRAIN and len(ds)==UNITS and ds.enable_land()==scale.LAND,
                "Training budget mismatch")
        meta["digests"][name]=checksum(dest/TRAIN)
    write(ROOT/"ready.json",meta)
    print("Frozen",checksum(ROOT/"ready.json"),meta,flush=True)


if __name__=="__main__":
    prepare()
