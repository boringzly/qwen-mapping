"""Select distinct training-only change pairs with matched size and prompt slots."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random

from PIL import Image

from scripts.weekend import ABC, audit, TRAIN, atomic, checksum, require
from scripts.night import read
from scripts.prepare_change import instruction
from scripts.ratio_data import audit as audit_change
from scripts.sunday_windows import DATA

ROOT = Path("/data")
FULL = "a60513a5ed47b19adbeba44e2e28e62d8a171cf3791f0a66e4ff81365f6878c8"
PREVIOUS = ("cd-pilot-v1/mixed", "cd-pilot-v1/positive", "cd-pilot-v2/mixed", "cd-pilot-v2/positive",
            "cd-ratio-v1/equal", "cd-ratio-v1/double", "adaptive-v1", "seg-scenes-v1/half",
            "seg-scenes-v1/fresh", "objects-v1", "land-v2/diverse", "seg-1218-v1/abc/B")


def band(r):
    count = r["pixels"]
    n = math.prod(r["size"])
    return 0 if not count else 1 if 1000*count <= n else 2 if 100*count <= n else 3


def verify_pixels(row):
    item = instruction(row, "train", "train")
    paths = item["images"]+[item["mask"]]
    for i, (filename, digest) in enumerate(zip(paths, [*row["hashes"], row["label_hash"]], strict=True)):
        with Image.open(ABC/"B"/filename) as im:
            require(list(im.size) == row["size"] and im.mode == ("L" if i == 2 else "RGB") and
                    hashlib.sha256(im.tobytes()).hexdigest() == digest, "Change raster drift")
            if i == 2:
                counts = im.histogram()
                require(counts[255] == row["pixels"] and counts[0]+counts[255] == math.prod(im.size),
                        "Mask area drift")


def draw(base, pool, rng):
    # Only a subset of the large-change positive slots differs between alternatives.
    sizes = [r["size"][0] for r in base]
    target = [band(r) for r in base]
    ordinary = [pool[s,k].pop() for s,k in zip(sizes,target)]
    enriched = ordinary.copy()
    for side, n_tiny, n_minor in [(512,75,105), (1024,165,94)]:
        slots = [i for i, (s,k) in enumerate(zip(sizes,target)) if s == side and k == 3]
        rng.shuffle(slots)
        for label, n in ((1,n_tiny),(2,n_minor)):
            for _ in range(n):
                enriched[slots.pop()] = pool[side,label].pop()
    require(Counter(map(band, ordinary)) == {0:1800,1:120,2:491,3:889} and
            Counter(map(band, enriched)) == {0:1800,1:360,2:690,3:450}, "Unexpected change mixture")
    for a,b,c in zip(base,ordinary,enriched,strict=True):
        require(a["size"] == b["size"] == c["size"] and bool(a["pixels"]) == bool(c["pixels"]) and
                band(a) == band(b) and (b is c or band(a) == 3), "Slot mismatch")
    return ordinary,enriched


def main():
    require(checksum(ROOT/"cd-full-v1"/TRAIN) == FULL and checksum(ABC/"B"/TRAIN) == audit()["train"]["B"],
            "Input manifest changed")
    rows,_ = audit_change(ROOT)
    require(len(rows)==200190, "Change pool size drift")
    prior = {r["images"][0] for source in PREVIOUS for r in read(ROOT/source/TRAIN)
             if r["task"] == "change" and r.get("dataset") == "cd"}
    by_file = {instruction(r,"train","train")["images"][0]:r for r in rows}
    base = [by_file[r["images"][0]] for r in read(ABC/"B"/TRAIN) if r.get("dataset")=="cd"]
    require(len(base)==len({r["index"] for r in base})==3300, "Old change rows missing")
    pools = defaultdict(list)
    for path, r in by_file.items():
        if path not in prior and tuple(r["size"]) in ((512,512),(1024,1024)):
            pools[r["size"][0],band(r)].append(r)
    rng = random.Random(1220)
    for group in pools.values():
        rng.shuffle(group)
    pairs = [draw(base, pools, rng) for _ in range(3)]
    selected = {r["index"]: r for pair in pairs for arm in pair for r in arm}
    require(len(selected) == 3*(3300+439), "Repeated change pair")
    print("Released, excluded, decode",len(rows),len(prior),len(selected),flush=True)
    with ThreadPoolExecutor(max_workers=3) as workers:
        for i,_ in enumerate(workers.map(verify_pixels, list(selected.values())+base),1):
            if i%2000 == 0:
                print(i,flush=True)
    records = [[[instruction(r,"train","train") for r in arm] for arm in pair] for pair in pairs]
    dest = DATA/"changes.json"
    payload = json.dumps(records,ensure_ascii=False,separators=(",",":"))
    if dest.exists():
        require(dest.read_text()==payload,"Different change selection")
    else:
        atomic(dest,payload)
    print("Complete",checksum(dest),flush=True)


if __name__=="__main__":
    main()
