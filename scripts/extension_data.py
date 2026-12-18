"""Prepare fixed 2 m windows for the 4B extension without touching the prior pool."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import hashlib
import json
import random

import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window

from scripts.extension_experiment import DATA
from scripts.land_data import ROOT as LAND, GROUPS, OBJECTS, SCENES, OLD, remap
from scripts.land_experiment import SOURCE as LAND_SHA
from scripts.night import checksum, require, atomic, parse
from scripts.scene_data import prior_hashes
from scripts.scene_index import grid

BASE = DATA.parent
SAT = BASE/"satellite"
SAT_SHA = "922c85ccf8cb6041e0d5cb6c87042627a09641f3ba1c964022da5a33afac89cf"
AIR_SHA = "0dfc572c7ce5ced243484da75686fb01150eb0abb99df8128083b616488ae740"
SOURCE = Path("/source")


def index(domain):
    file = BASE/(domain+".split.json")
    require(checksum(file) == (SAT_SHA if domain == "satellite" else AIR_SHA), "Split changed")
    return parse(file)["records"]


def slots(part):
    """Replace 75% of each query pair, preserving the exact per-class positive/empty budget."""
    require(checksum(LAND/"land.json") == LAND_SHA, "Prior windows changed")
    original = [r for pair in parse(LAND/"land.json")[part] for r in pair]
    buckets = defaultdict(list)
    for i, r in enumerate(original):
        buckets[(*r["requests"], r["both"])].append(i)
    if part == "val":
        return buckets
    from scripts.land_data import quotas
    rng = random.Random(1218)
    for j, (key, _) in enumerate(quotas("train")):
        values = buckets[key]
        require(len(values) == (40 if key[2] else 50), "Old slot counts changed")
        rng.shuffle(values)
        buckets[key] = values[:30 if key[2] else 37 if j < 55 else 38]
    require(sum(map(len, buckets.values())) == 2100, "Wrong budget")
    return buckets


def candidates(part, exclude=()):
    quota = slots(part)
    absent = defaultdict(list)
    for a, b, both in quota:
        if not both:
            absent[a].append(b)
    pools = defaultdict(list)
    for name, r in index("satellite").items():
        if r["split"] != part:
            continue
        record = parse(SAT/"index"/(name+".json"))
        for x, y, hist in record["windows"]:
            amounts = [0]+[sum(hist[i] for i in codes) for codes in GROUPS]
            present = [k for k, n in enumerate(amounts) if n >= 512]
            tile = (name, x, y)
            for a, b in combinations(present, 2):
                pools[a, b, True].append(tile)
            for a in present:
                for b in absent[a]:
                    if amounts[b] == 0:
                        pools[a, b, False].append(tile)
    rng = random.Random(44)
    chosen, used = [], set(exclude)
    seen = Counter()
    for key in sorted(quota, key=lambda k: len(pools[k])/len(quota[k])):
        rows = pools[key]
        rng.shuffle(rows)
        group = set()
        for row in sorted(rows, key=lambda x: seen[x[0]]):
            if row in used or row[0] in group:
                continue
            chosen.append((key, row))
            group.add(row[0])
            seen[row[0]] += 1
            used.add(row)
            if len(group) == len(quota[key])+3:
                break
        if len(group) < len(quota[key])+3:
            for row in rows:
                if row not in used:
                    chosen.append((key, row))
                    used.add(row)
                    seen[row[0]] += 1
                    group.add(row)
                    if len(group) == len(quota[key])+3:
                        break
        require(len(group) >= len(quota[key]), f"Insufficient candidates for {key}")
    return chosen


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def extract(job, target=DATA):
    name, group, part, batch = job
    meta = parse(SAT/"index"/(name+".json"))
    im = SOURCE/"卫星/images"/(name+".tif")
    label = SAT/"labels"/im.name
    require(checksum(label) == meta["label_hash"] and
            [im.stat().st_size, im.stat().st_mtime_ns] == meta["stat"][:2], "Source changed")
    output = []
    with rasterio.Env(GDAL_CACHEMAX=64000000, GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(im) as src, rasterio.open(label) as ref:
            require(grid(src) == meta["image"] and src.transform == ref.transform and
                    src.shape == ref.shape and src.crs == ref.crs, "Grid mismatch")
            for i, (a, b, both), x, y in sorted(batch, key=lambda x: (x[-1], x[-2])):
                window = Window(x, y, 512, 512)
                rgb = src.read([3, 2, 1], window=window, masked=False).transpose(1, 2, 0)
                mask = remap(ref.read(1, window=window))
                mask[(rgb == 0).all(2)] = 255
                n = np.bincount(mask.ravel(), minlength=256)
                if (n[255] > 512**2//10 or n[a] < 512 or (n[b] < 512 if both else n[b] != 0)
                        or rgb.min() == rgb.max()):
                    continue
                path = f"sat/{part}-{i:05d}"
                Image.fromarray(rgb).save(target/(path+".tif"))
                Image.fromarray(mask).save(target/(path+".png"))
                output.append(dict(order=i, scene=name, x=x, y=y, split=part, group="sat-"+group,
                                   requests=[a,b], both=both, image=path+".tif", mask=path+".png",
                                   sha=digest(rgb), reverse=digest(rgb[..., ::-1]), label=digest(mask)))
    return output


def blocked():
    hashes = prior_hashes(Path("/data"))
    history = parse(SCENES/"tiles.json")["tiles"]
    hashes.update(t["sha256"] for t in history["train"]+history["val"]+parse(OLD/"windows.json"))
    hashes.update(r["sha256"] for r in parse(OBJECTS/"decoded.json") if "error" not in r)
    hashes.update(t["sha256"] for groups in parse(LAND/"land.json").values() for pair in groups for t in pair)
    return hashes


def prepare():
    require(not (DATA/"sat.json").exists(), "Satellite crops already frozen")
    (DATA/"sat").mkdir(parents=True, exist_ok=True)
    jobs = []
    split = index("satellite")
    for part in ("val", "train"):
        work = defaultdict(list)
        for i, (key, (name, x, y)) in enumerate(candidates(part)):
            work[name].append((i, key, x, y))
        jobs.extend((name, split[name]["group"], part, batch) for name, batch in sorted(work.items()))
        print(part, len(work), sum(len(x) for x in work.values()), flush=True)
    valid = defaultdict(list)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, results in enumerate(pool.map(extract, jobs), 1):
            for t in results:
                valid[t["split"]].append(t)
            if i % 25 == 0:
                print("extracted", i, "/", len(jobs), flush=True)
    avoid = blocked()
    selected = {}
    for part in ("val", "train"):
        selected[part] = {}
        vacancies = slots(part)
        for t in sorted(valid[part], key=lambda r: r["order"]):
            todo = vacancies[(*t["requests"], t["both"])]
            if todo and not avoid.intersection((t["sha"], t["reverse"])):
                selected[part][todo.pop()] = t
                avoid.update((t["sha"], t["reverse"]))
        require(not any(vacancies.values()), "Missing slots "+str([k for k,v in vacancies.items() if v]))
        print(part, len(selected[part]), len({t["scene"] for t in selected[part].values()}), flush=True)
    atomic(DATA/"sat.json", json.dumps(selected, sort_keys=True))


if __name__ == "__main__":
    prepare()
