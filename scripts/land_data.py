"""Broad land-cover queries, kept separate from fine labels and the original spatial split."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image

from scripts.adaptive_data import location, TILES_HASH
from scripts.adaptive_experiment import DATA as OLD, WINDOWS
from scripts.night import atomic, checksum, parse, require
from scripts.object_data import ROOT as OBJECTS, TRAIN, VAL
from scripts.scene_data import extract, prior_hashes, split_scenes
from scripts.scene_experiment import DATA as SCENES

ROOT = Path("/data/land-v2")
ANCHOR = Path("/data/land-v1")
# This is a versioned working taxonomy, not an official land-use standard.
# Keep the first seven codes stable for the frozen pilot queries.
TAXONOMY = {
    "耕地": (1, 2), "林地": tuple(range(7, 14)), "水域": (25,), "草地": (14, 15, 16, 17),
    "居民地": (18,), "道路": (19,), "大棚": (24,), "园地": (3, 4, 5, 6), "裸地": (27,), "硬化地表": (21,),
}
CATEGORIES = tuple(TAXONOMY)
GROUPS = tuple(TAXONOMY.values())
KEYS = tuple(range(1, len(GROUPS)+1))
PILOT, EXTRA = KEYS[:7], KEYS[7:]
require(len(set().union(*GROUPS)) == sum(map(len, GROUPS)) and
        set().union(*GROUPS) <= set(range(1, 31)), "Overlapping or invalid child codes")


def quotas(part):
    # Pair each broad type with every other one. Also ask each class on absent images.
    if part == "train":
        ids, n, negatives = KEYS, 20, ((2, 4, 5, 6, 8, 1, 9, 10, 3, 7), (5, 6, 4, 7, 3, 2, 10, 9, 1, 8))
        count = 25
    else:
        require(part == "val", "Unknown split")
        ids, n, negatives = EXTRA, 30, (EXTRA[1:]+EXTRA[:1], EXTRA[-1:]+EXTRA[:-1])
        count = 10
    targets = [((a, b, True), n) for a, b in combinations(ids, 2)]
    for perm in negatives:
        require(sorted(perm) == list(ids) and all(a != b for a, b in zip(ids, perm)), "Bad absence pairs")
        targets.extend(((a, b, False), count) for a, b in zip(ids, perm))
    return targets


def remap(mask):
    if not (((mask >= 0) & (mask <= 30)) | (mask == 255)).all():
        raise ValueError("Expected the aligned 30-class labels")
    lut = np.zeros(256, np.uint8)
    for target, ids in enumerate(GROUPS, 1):
        lut[list(ids)] = target
    lut[255] = 255
    return lut[mask]


def jobs(rows, part):
    targets = quotas(part)
    absent = defaultdict(list)
    for (a, b, both), _ in targets:
        if not both:
            absent[a].append(b)
    options = defaultdict(lambda: defaultdict(list))
    for r in rows:
        counts = r["counts"]
        pos = [k for k in (KEYS if part == "train" else EXTRA) if counts[k] >= 512]
        for a, b in combinations(pos, 2):
            options[a, b, True][r["scene"]].append(r)
        for a in pos:
            for b in absent[a]:
                if not counts[b]:
                    options[a, b, False][r["scene"]].append(r)
    rng = random.Random(422)
    allocated = set()
    result = []
    need = 2 if part == "train" else 1
    def capacity(k):
        return sum(len(v)//need for v in options[k[0]].values())/k[1]
    for key, count in sorted(targets, key=capacity):
        a, b, both = key
        groups = options[key]
        buckets = {}
        for scene, cells in groups.items():
            cells = [r for r in cells if location(r) not in allocated]
            rng.shuffle(cells)
            if need == 2:
                # Nearest foreground amounts within a scene, randomly choose the repeated member.
                cells.sort(key=lambda r: (int(math.log2(r["counts"][a])), r["counts"][b]))
            sets = [cells[j:j+need] for j in range(0, len(cells)-need+1, need)]
            if sets:
                rng.shuffle(sets)
                buckets[scene] = sets
        chosen = []
        while buckets and len(chosen) < count+max(5, count//5):
            scenes = list(buckets)
            rng.shuffle(scenes)
            for scene in scenes:
                pair = buckets[scene].pop()
                rng.shuffle(pair)
                chosen.append(pair)
                if not buckets[scene]:
                    del buckets[scene]
                if len(chosen) == count+max(5, count//5):
                    break
        require(len(chosen) >= count, f"Insufficient {part} {key} {len(chosen)} / {count}")
        for pair in chosen:
            for t in pair:
                allocated.add(location(t))
                t.update(categories=[a, b] if both else [a], requests=[a, b], both=both)
        result.append((key, count, chosen))
    return result


def plan():
    require(checksum(SCENES/"tiles.json") == TILES_HASH and checksum(OLD/"windows.json") == WINDOWS,
            "Original split changed")
    records = [parse(f) for f in sorted((SCENES/"index").glob("*.json"))]
    require(len(records) == 186, "Incomplete sources")
    split = split_scenes(records)
    historical = parse(SCENES/"tiles.json")["tiles"]
    historical = historical["train"] + historical["val"] + parse(OLD/"windows.json")
    reserved = {location(t) for t in historical}
    require(checksum(ANCHOR/"land.json") == "bbd8731ea1563b1928d53fc71cfb0a9ed59460d51a707692d9bec1849a2a8f90",
            "Pilot changed")
    reserved.update(location(t) for pair in parse(ANCHOR/"land.json")["val"] for t in pair)
    pools = defaultdict(list)
    for record in records:
        scene = record["scene"]
        part, group = split[scene]
        for x, y, histogram in record["windows"]:
            if (scene, x, y) in reserved:
                continue
            counts = [0] + [sum(histogram[k] for k in ids) for ids in GROUPS]
            pools[part].append(dict(x=x, y=y, scene=scene, group=group, split=part, counts=counts,
                                    dominant=max(range(1, 31), key=histogram.__getitem__)))
    plans = {part: jobs(pools[part], part) for part in ("train", "val")}
    stats = {}
    for part, batches in plans.items():
        stats[part] = {}
        for k in KEYS:
            options = [r for r in pools[part] if r["counts"][k] >= 512]
            stats[part][k] = dict(candidates=len(options), available_scenes=len({r["scene"] for r in options}))
        flat = [t for _, _, batch in batches for pair in batch for t in pair]
        require(len(flat) == len(set(map(location, flat))), "Duplicate planned location")
        for i, t in enumerate(flat):
            # extract() checks each original class separately, so validate grouped masks below.
            t["categories"] = [t["dominant"]]
            t["index"] = i + (40000 if part == "train" else 50000)
        print(part, len(flat), len(set(map(location, flat))), stats[part], flush=True)
    return records, historical, plans, stats


def broad_tile(root, t, path):
    with Image.open(path) as mask:
        m = remap(np.asarray(mask))
    amounts = np.bincount(m.ravel(), minlength=256)[:len(KEYS)+1].tolist()
    a, b = t["requests"]
    if amounts[a] < 512 or (amounts[b] < 512 if t["both"] else amounts[b] != 0):
        return None
    name = str(Path(t["image"]).with_suffix(".png")).replace(".png", "-broad.png")
    Image.fromarray(m).save(root/name)
    return dict(t, mask=name, categories=t["requests"], counts=amounts,
                valid=int((m != 255).sum()), label_sha256=hashlib.sha256(m.tobytes()).hexdigest())


def pilot(root, blocked):
    out = []
    for (t,) in parse(ANCHOR/"land.json")["val"]:
        with Image.open(ANCHOR/t["image"]) as f:
            rgb = np.asarray(f)
            digest = hashlib.sha256(rgb.tobytes()).hexdigest()
            reverse = hashlib.sha256(rgb[:, :, ::-1].tobytes()).hexdigest()
        require(digest == t["sha256"] and not {digest, reverse} & blocked, "Pilot image mismatch")
        blocked.update((digest, reverse))
        link = root/t["image"]
        if not link.exists():
            link.symlink_to(ANCHOR/t["image"])
        require(link.resolve() == (ANCHOR/t["image"]).resolve(), "Wrong pilot asset")
        tile = broad_tile(root, t, (ANCHOR/t["image"]).with_suffix(".png"))
        with Image.open(root/tile["mask"]) as mask, Image.open(ANCHOR/t["mask"]) as old:
            x, y = np.asarray(mask), np.asarray(old)
            require(hashlib.sha256(y.tobytes()).hexdigest() == t["label_sha256"] and
                    all(np.array_equal(x == k, y == k) for k in (*PILOT, 255)), "Pilot labels changed")
        out.append([tile])
    return out


def stage(root=ROOT, source=Path("/source")):
    require(not (root/"land.json").exists(), "Already staged")
    records, historical, plans, stats = plan()
    root.mkdir(exist_ok=True)
    if not (root/"labels").exists():
        (root/"labels").symlink_to(SCENES/"labels", target_is_directory=True)
    require((root/"labels").resolve() == (SCENES/"labels").resolve(), "Wrong source labels")
    (root/"tiles").mkdir(exist_ok=True)
    work = defaultdict(list)
    for batches in plans.values():
        for _, _, batch in batches:
            for pair in batch:
                for t in pair:
                    work[t["scene"]].append(t)
    tasks = [(source, root, r, work[r["scene"]]) for r in records if r["scene"] in work]
    good = {}
    with ProcessPoolExecutor(max_workers=3) as ex:
        for i, tiles in enumerate(ex.map(extract, tasks), 1):
            for t in tiles:
                good[t["index"]] = t
            if i % 20 == 0:
                print("scenes", i, len(tasks), "valid", len(good), flush=True)
    blocked = prior_hashes(root.parent)
    blocked.update(t["sha256"] for t in historical)
    blocked.update(r["sha256"] for r in parse(OBJECTS/"decoded.json") if "error" not in r)
    accepted = {}
    for part in ("val", "train"):
        released = pilot(root, blocked) if part == "val" else []
        for key, required, batch in plans[part]:
            found = 0
            for group in batch:
                selected = []
                for candidate in group:
                    t = good.get(candidate["index"])
                    if not t or t["sha256"] in blocked:
                        break
                    with Image.open(root/t["image"]) as image:
                        reverse = hashlib.sha256(np.asarray(image)[:, :, ::-1].tobytes()).hexdigest()
                    if reverse in blocked:
                        break
                    tile = broad_tile(root, t, root/t["mask"])
                    if not tile:
                        break
                    blocked.update((reverse, t["sha256"]))
                    selected.append(tile)
                if len(selected) == len(group):
                    released.append(selected)
                    found += 1
                    if found == required:
                        break
            require(found == required, f"Insufficient valid windows {part} {key} {found} / {required}")
        if part == "train":
            random.Random(441).shuffle(released)
        accepted[part] = released
        for k in KEYS:
            positive = [r for group in released for r in group if k in r["requests"] and r["counts"][k]]
            neg = sum(1 for group in released for r in group if k in r["requests"] and not r["counts"][k])
            stats[part][k].update(positive=len(positive), negative=neg, scenes=len({r["scene"] for r in positive}),
                                  groups=len({r["group"] for r in positive}),
                                  fraction=sum(r["counts"][k] for r in positive)/sum(r["valid"] for r in positive))
            require((len(positive), neg) == ((460, 100) if part == "train" else (80, 20)), "Quota drift")
    atomic(root/"support.json", json.dumps(stats, indent=2))
    atomic(root/"land.json", json.dumps(accepted))
    print("staged", checksum(root/"land.json"), flush=True)


if __name__ == "__main__":
    plan() if "plan" in sys.argv else stage()
