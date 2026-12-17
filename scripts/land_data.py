"""Seven user-priority surface categories. Preserve original label files and geographic split."""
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

ROOT = Path("/data/land-v1")
CATEGORIES = ("耕地", "林地", "水域", "草地", "居民地", "道路", "大棚")
GROUPS = ((1, 2), tuple(range(7, 14)), (25,), (14, 15, 16, 17), (18,), (19,), (24,))
KEYS = tuple(range(1, 8))
# Each absence permutation asks once per class. The two alternatives avoid empty strata.
ABSENCE = ((2, 4, 5, 6, 7, 1, 3), (5, 6, 4, 7, 1, 3, 2))


def remap(mask):
    if not (((mask >= 0) & (mask <= 30)) | (mask == 255)).all():
        raise ValueError("Expected the aligned 30-class labels")
    lut = np.zeros(256, np.uint8)
    for target, ids in enumerate(GROUPS, 1):
        lut[list(ids)] = target
    lut[255] = 255
    return lut[mask]


def jobs(rows, part):
    targets = [((a, b, True), 40 if part == "train" else 10) for a, b in combinations(KEYS, 2)]
    for perm, count in zip(ABSENCE, (60, 20) if part == "train" else (15, 5)):
        targets.extend(((i, j, False), count) for i, j in enumerate(perm, 1))
    options = defaultdict(lambda: defaultdict(list))
    for r in rows:
        counts = r["counts"]
        pos = [k for k in KEYS if counts[k] >= 512]
        for a, b in combinations(pos, 2):
            options[a, b, True][r["scene"]].append(r)
        for a in pos:
            for perm in ABSENCE:
                b = perm[a-1]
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
            t["index"] = i + (20000 if part == "train" else 30000)
        print(part, len(flat), len(set(map(location, flat))), stats[part], flush=True)
    return records, historical, plans, stats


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
        released = []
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
                    with Image.open(root/t["mask"]) as mask:
                        m = remap(np.asarray(mask))
                    amounts = np.bincount(m.ravel(), minlength=256)[:8].tolist()
                    a, b, both = key
                    if amounts[a] < 512 or (amounts[b] < 512 if both else amounts[b] != 0):
                        break
                    blocked.update((reverse, t["sha256"]))
                    name = t["mask"].replace(".png", "-seven.png")
                    Image.fromarray(m).save(root/name)
                    selected.append(dict(t, mask=name, categories=t["requests"], counts=amounts,
                                         valid=int((m != 255).sum()), label_sha256=hashlib.sha256(m.tobytes()).hexdigest()))
                if len(selected) == len(group):
                    released.append(selected)
                    found += 1
                    if found == required:
                        break
            require(found == required, f"Insufficient valid windows {part} {key} {found} / {required}")
        random.Random(441).shuffle(released)
        accepted[part] = released
        for k in KEYS:
            positive = [r for group in released for r in group if k in r["requests"] and r["counts"][k]]
            neg = sum(1 for group in released for r in group if k in r["requests"] and not r["counts"][k])
            stats[part][k].update(positive=len(positive), negative=neg, scenes=len({r["scene"] for r in positive}),
                                  groups=len({r["group"] for r in positive}),
                                  fraction=sum(r["counts"][k] for r in positive)/sum(r["valid"] for r in positive))
            require((len(positive), neg) == ((640, 160) if part == "train" else (80, 20)), "Quota drift")
    atomic(root/"support.json", json.dumps(stats, indent=2))
    atomic(root/"land.json", json.dumps(accepted))
    print("staged", checksum(root/"land.json"), flush=True)


if __name__ == "__main__":
    plan() if "plan" in sys.argv else stage()
