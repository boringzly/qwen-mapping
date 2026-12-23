"""Two disjoint, size- and area-matched refreshes of training pairs only."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import random

from qwen_rs.data import datasets
from scripts.coverage import DATA, DIGEST, TRAIN, VALID
from scripts.coverage_data import BATCH
from scripts.night import atomic, check_val, checksum, read, require
from scripts.ratio_data import COUNTS, indexed
from scripts.sunday_changes import ROOT, PREVIOUS, FULL, audit_change, instruction, band, verify_pixels
from scripts.sunday_data import DATA as SUNDAY, VAL, pass_rows, link
from scripts.zoom import ROOT as RUNS

DEST = DATA.parent/"zoom-v1"
DIGESTS = {
    "a":"2eb70f90a56e35f787bb38ff16092f6a5a105d2ccbdbab9daf1dd9af8fca3b50",
    "b":"6edab6a22c2cd74f54380060f18bd6069569c7f0530773860bb1e3a89d2aa4a2",
}


def draw(slots, pools, blocked):
    picked = []
    for row in slots:
        candidates = pools[tuple(row["size"]), band(row)]
        while candidates:
            current = candidates.pop()
            if blocked.isdisjoint(current["hashes"]):
                blocked.update(current["hashes"])
                picked.append(current)
                break
        else:
            raise ValueError("Insufficient unseen pairs at this size and area")
    return picked


def prepare():
    require(checksum(DATA/TRAIN)==DIGEST and checksum(ROOT/"cd-full-v1"/TRAIN)==FULL,"Source drift")
    check_val(DATA,VALID)
    rows,_ = audit_change(ROOT)
    by_path = {instruction(r,"train","train")["images"][0]:r for r in rows}
    seen = {r["images"][0] for src in [*(ROOT/p for p in PREVIOUS),SUNDAY/"full4",SUNDAY/"small4",DATA]
            for r in read(src/TRAIN) if r.get("dataset")=="cd"}
    require(len(rows)==len(by_path)==200190 and len(seen)==19121,"Different change pool")
    # Some early pilot rows predate the final exclusions. Read their pixel hashes
    # from the source index even when the released training pool no longer lists them.
    prior = {r["index"]:r for r in indexed(ROOT/"change-index-v1","train",COUNTS["train"])
             if "error" not in r and instruction(r,"train","train")["images"][0] in seen}
    require(len(prior)==len(seen),"Unresolved previous pair")
    blocked = {h for r in prior.values() for h in r["hashes"]}
    print("Early rows outside released pool", len(seen-by_path.keys()),flush=True)
    base = list(read(DATA/TRAIN))
    require(len(base)==14500 and all(r["dataset"]!=BATCH for r in base),"Turbine quarantine")
    slots = [by_path[r["images"][0]] for r in base if r.get("dataset")=="cd"]
    require(Counter(map(band,slots))=={0:1800,1:360,2:690,3:450},"Different area mix")
    pools = defaultdict(list)
    for row in rows:
        pools[tuple(row["size"]),band(row)].append(row)
    rng = random.Random(1223)
    for pool in pools.values():
        rng.shuffle(pool)
    DEST.mkdir(exist_ok=True)
    RUNS.mkdir(parents=True,exist_ok=True)
    records = {}
    for tag in ("a","b"):
        picks = draw(slots,pools,blocked)
        print("Verifying both dates and masks",tag,len(picks),flush=True)
        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(verify_pixels,picks))
        changes = [instruction(r,"train","train") for r in picks]
        output = pass_rows(base,{},changes,0)
        require(len({r["id"] for r in output})==len(output)==14500,"Duplicate query")
        dest = DEST/tag
        dest.mkdir(exist_ok=True)
        for path in DATA.iterdir():
            if path.is_dir() or path.name==VAL:
                link(dest/path.name,path)
        check_val(dest,VALID)
        payload = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in output)
        if not (dest/TRAIN).exists():
            atomic(dest/TRAIN,payload)
        require((dest/TRAIN).read_text()==payload,"Refuse to overwrite different data")
        train,_,_ = datasets(dest,768,True)
        seed = 42 if tag=="a" else 77
        require(train.pair_queries(seed,4)==3532 and len(train)==10968,"Training unit drift")
        records[tag] = checksum(dest/TRAIN)
        print(tag,records[tag],flush=True)
    require(records==DIGESTS,"Freeze verified digests before releasing")
    atomic(RUNS/"data.ready",json.dumps(records))


if __name__=="__main__":
    prepare()
