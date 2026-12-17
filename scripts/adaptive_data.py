"""Extend the frozen half cohort with train-only scene windows and joint task replay."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image

from scripts.night import atomic, checksum, parse, read, require
from scripts.prepare_change import indexed
from scripts.ratio_data import COUNTS
from scripts.scene_data import choose, eligible, extract, prior_hashes, query, split_scenes
from scripts.scene_experiment import DATA, HASHES
from scripts.scene_index import lookup

ROOT = DATA.parent/"adaptive-v1"
TRAIN = "instructions_train.jsonl"
VAL = "instructions_val.jsonl"
TILES_HASH = "d3277f6ac53df90027925a0f92252dfcdb60fd558e7f3a859e18932408c816a1"
POOL_HASH = "a60513a5ed47b19adbeba44e2e28e62d8a171cf3791f0a66e4ff81365f6878c8"


def location(item):
    return item["scene"], item["x"], item["y"]


def new_windows(source, root, count=3000):
    require(checksum(DATA/"tiles.json") == TILES_HASH, "Changed scene partition")
    info = parse(DATA/"indexed.json")
    records = [parse(p) for p in sorted((DATA/"index").glob("*.json"))]
    require(len(records) == info["n"] == 186 and info["rule"] == hashlib.sha256(lookup().tobytes()).hexdigest(),
            "Index or conversion rule changed")
    splits = split_scenes(records)
    old = parse(DATA/"tiles.json")["tiles"]
    reserved = set()
    for split, rows in old.items():
        for item in rows:
            require(splits[item["scene"]] == (split, item["group"]), "Split drift")
            reserved.add(location(item))
    pool = eligible(records, splits)["train"]
    pool = {k: [t for t in items if location(t) not in reserved] for k, items in pool.items()}
    pool = {k: items for k, items in pool.items() if items}
    chosen = choose(pool, count+300, 442, True)
    jobs = defaultdict(list)
    for item in chosen:
        item["index"] += 10000
        jobs[item["scene"]].append(item)
    (root/"tiles").mkdir(exist_ok=True)
    available = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        tasks = [(source, root, r, jobs[r["scene"]]) for r in records if r["scene"] in jobs]
        for i, items in enumerate(executor.map(extract, tasks), 1):
            available.extend(items)
            if i % 20 == 0:
                print("sampled", i, "/", len(tasks), flush=True)
    blocked = prior_hashes(root.parent)
    blocked.update(t["sha256"] for rows in old.values() for t in rows)
    picked = []
    for t in sorted(available, key=lambda t: t["index"]):
        with Image.open(root/t["image"]) as im:
            reverse = hashlib.sha256(np.asarray(im)[:, :, ::-1].tobytes()).hexdigest()
        if t["sha256"] not in blocked and reverse not in blocked:
            blocked.update((t["sha256"], reverse))
            picked.append(t)
            if len(picked) == count:
                break
    require(len(picked) == count and {t["scene"] for t in picked} == set(pool), "Insufficient coverage")
    atomic(root/"windows.json", json.dumps(picked))
    print("new tiles", len(picked), "scenes", len(pool), flush=True)
    return picked


def small(row):
    return any((x2-x1)*(y2-y1) <= 1024 for x1, y1, x2, y2 in (b["xyxy"] for b in row["boxes"]))


def replay(base, rng):
    """Sample fresh requests, limiting repeated sources and retaining negatives."""
    full = DATA.parent/"cd-full-v1"/TRAIN
    require(checksum(full) == POOL_HASH, "Changed audited training pool")
    seen = {r["id"] for r in base}
    positive = {f'cd-train-{r["index"]}' for r in indexed(DATA.parent/"change-index-v1", "train",
                                                         COUNTS["train"]) if r.get("pixels", 0)}
    cd = [[], []]
    groups = defaultdict(list)
    for r in read(full):
        if r["id"] in seen:
            continue
        if r["dataset"] == "cd":
            cd[int(r["source_id"] in positive)].append(r)
        elif r["task"] == "detect" or r["dataset"] in (16, 30, 32, 35):
            groups[r["dataset"]].append(r)
    extra = rng.sample(cd[0], 900) + rng.sample(cd[1], 900)
    for key, rows in sorted(groups.items()):
        rng.shuffle(rows)
        if rows[0]["task"] == "segment":
            extra.extend(rows[:300])
        else:
            # Keep up to half the requests per source for positive small-object examples.
            limit = 400 if key == 22 else 200
            priority = [r for r in rows if small(r)][:limit//2]
            ids = {r["id"] for r in priority}
            extra.extend((priority + [r for r in rows if r["id"] not in ids])[:limit])
    # Complete low-supply quotas from the unused audited requests.
    seen.update(r["id"] for r in extra)
    for task, count in (("detect", 1800), ("segment", 1200)):
        remaining = [r for rows in groups.values() for r in rows if r["task"] == task and r["id"] not in seen]
        extra.extend(rng.sample(remaining, count-sum(r["task"] == task for r in extra)))
    return extra


def build(root=ROOT, source=Path("/source")):
    require(not (root/"audit.json").exists(), "Already frozen")
    root.mkdir(exist_ok=True)
    for key, target in (("labels", DATA/"labels"), ("prior", DATA/"tiles"),
                        ("assets", DATA.parent/"blue17/assets"), ("change", DATA.parent/"change-index-v1")):
        if not (root/key).exists():
            (root/key).symlink_to(target, target_is_directory=True)
        require((root/key).resolve() == target.resolve(), "Unexpected link")
    windows = new_windows(source, root)
    require(checksum(DATA/"half"/TRAIN) == HASHES["half"] and checksum(DATA/"half"/VAL) == HASHES["val"],
            "Half cohort changed")
    base = list(read(DATA/"half"/TRAIN))
    for row in base:
        if row["images"][0].startswith("tiles/"):
            row["images"] = [row["images"][0].replace("tiles/", "prior/")]
            row["mask"] = row["mask"].replace("tiles/", "prior/")
    rng = random.Random(42)
    names = parse(DATA.parent/"blue17/classes03.json")
    templates = [r for r in base if r["dataset"] == 3]
    more = [query(t, c, names, rng.choice(templates)) for t in windows for c in t["categories"]]
    train = base + more + replay(base, rng)
    require(len(train) == len({r["id"] for r in train}) == 16800, "Repeated instruction")
    require(Counter(r["task"] for r in train) == dict(segment=9600, detect=3600, change=3600), "Bad mix")
    # Keep the original validation manifest byte-for-byte. Its paths point at frozen validation tiles.
    for r in read(DATA/"half"/VAL):
        for path in [*r["images"], r["mask"]]:
            if not (root/path).exists():
                (root/path).symlink_to(DATA/path)
            require((root/path).resolve() == (DATA/path).resolve(), "Validation target changed")
    atomic(root/TRAIN, "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in train))
    atomic(root/VAL, (DATA/"half"/VAL).read_text(encoding="utf8"))
    require(checksum(root/VAL) == HASHES["val"], "Validation drift")
    report = dict(train=checksum(root/TRAIN), val=checksum(root/VAL), windows=checksum(root/"windows.json"),
                  tiles=len(windows), scenes=len({t["scene"] for t in windows}),
                  classes=Counter(c for t in windows for c in t["categories"]),
                  small_requests=sum(small(r) for r in train if r["task"] == "detect"),
                  sources=Counter(r["dataset"] for r in train))
    atomic(root/"audit.json", json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    build()
