"""One fixed additional pass with previously unused small-change pairs for both parents."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import random

from qwen_rs.data import datasets
from scripts.sunday_changes import (ABC, ROOT, PREVIOUS, FULL, TRAIN, audit, audit_change,
                                    instruction, draw, band, verify_pixels)
from scripts.sunday_data import pass_rows, VAL, VALID, link, DATA
from scripts.night import atomic, require, checksum, check_val, read

DEST = DATA.parent/"refine-v1"


def prepare():
    source = ABC/"B"
    require(checksum(ROOT/"cd-full-v1"/TRAIN) == FULL and checksum(source/TRAIN) == audit()["train"]["B"],
            "Source changed")
    rows, _ = audit_change(ROOT)
    seen = {r["images"][0] for folder in [*(ROOT/p for p in PREVIOUS), DATA/"full4", DATA/"small4"]
            for r in read(folder/TRAIN) if r.get("dataset") == "cd"}
    by_path = {instruction(r,"train","train")["images"][0]: r for r in rows}
    require(len(rows)==len(by_path)==200190, "Training pool changed")
    base = list(read(source/TRAIN))
    slots = [by_path[r["images"][0]] for r in base if r.get("dataset")=="cd"]
    pool = defaultdict(list)
    for path, r in by_path.items():
        if path not in seen and r["size"] in ([512,512],[1024,1024]):
            pool[r["size"][0],band(r)].append(r)
    rng = random.Random(1221)
    for group in pool.values():
        rng.shuffle(group)
    _, picked = draw(slots,pool,rng)
    print("Prior",len(seen),"decode",len(picked),flush=True)
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(verify_pixels,picked))
    changes = [instruction(r,"train","train") for r in picked]
    selected = {r["images"][0] for r in changes}
    require(len(selected)==3300 and not selected.intersection(seen),"Repeated pair")
    out = pass_rows(base,{},changes,0)
    require(len({r["id"] for r in out})==len(out)==14600,"Query budget changed")
    DEST.mkdir(exist_ok=True)
    for p in source.iterdir():
        if p.is_dir() or p.name==VAL:
            link(DEST/p.name,p)
    check_val(DEST,VALID)
    payload = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in out)
    if (DEST/TRAIN).exists():
        require((DEST/TRAIN).read_text()==payload,"Refuse to overwrite a different manifest")
    else:
        atomic(DEST/TRAIN,payload)
    train,_,_ = datasets(DEST,768,True)
    require(train.pair_queries(42,4)==3532 and len(train)==11068,"Unexpected pairing")
    print("Verified",checksum(DEST/TRAIN),flush=True)


if __name__=="__main__":
    prepare()
