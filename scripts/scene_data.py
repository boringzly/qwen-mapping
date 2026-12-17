"""Build two paired 30-class substitutions without changing detection or change records."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window

from scripts.native_experiment import MANIFEST, POOL
from scripts.night import atomic, checksum, parse, read, require
from scripts.scene_index import ROOT, SIDE, grid, lookup


def split_scenes(records, seed=42):
    """Connect neighboring or overlapping frames and keep each coarse parent in one split."""
    parent = {r["scene"]: r["scene"] for r in records}

    def find(k):
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, left in enumerate(records):
        x, y, a, b = left["image"]["bounds"]
        for right in records[:i]:
            u, v, c, d = right["image"]["bounds"]
            p, q = left["scene"], right["scene"]
            same_parent = p.rsplit("_", 2)[0] == q.rsplit("_", 2)[0]
            near = max(x, u) <= min(a, c)+.001 and max(y, v) <= min(b, d)+.001
            if same_parent or near:
                parent[find(p)] = find(q)
    groups = sorted({find(k) for k in parent})
    random.Random(seed).shuffle(groups)
    boundary = round(len(groups)*.2)
    require(0 < boundary < len(groups), "Need independent spatial groups")
    held = set(groups[:boundary])
    return {k: ("val" if find(k) in held else "train", find(k)) for k in parent}


def eligible(records, splits):
    pools = {"train": defaultdict(list), "val": defaultdict(list)}
    for record in records:
        name = record["scene"]
        split, group = splits[name]
        for x, y, counts in record["windows"]:
            # Avoid asking for categories represented only by a few uncertain pixels.
            labels = [k for k in range(1, 31) if counts[k] >= 512]
            if len(labels) >= 2:
                pools[split][name].append(dict(scene=name, group=group, x=x, y=y,
                                              labels=labels, split=split))
    return pools


def choose(pool, number, seed, balance):
    """Visit scenes in rounds. Validation uses random pairs and never uses model predictions."""
    rng = random.Random(seed)
    used = Counter()
    pending = {k: list(v) for k, v in pool.items()}
    for v in pending.values():
        rng.shuffle(v)
    picked = []
    while len(picked) < number:
        scenes = [k for k, items in pending.items() if items]
        require(bool(scenes), "Not enough distinct eligible tiles")
        rng.shuffle(scenes)
        for key in scenes:
            items = pending[key]
            if balance:
                def score(item):
                    low = sorted(used[k] for k in item["labels"])[:2]
                    return 2*low[0] + low[1]
                i = min(range(len(items)), key=lambda j: score(items[j]))
                tile = items.pop(i)
                categories = sorted(tile["labels"], key=lambda k: (used[k], rng.random()))[:2]
            else:
                tile = items.pop()
                categories = rng.sample(tile["labels"], 2)
            used.update(categories)
            picked.append(dict(tile, categories=categories, index=len(picked)))
            if len(picked) == number:
                break
    return picked


def extract(job):
    source, root, record, entries = job
    name = record["scene"]
    rgb_path = source/"images"/(name+".tif")
    mask_path = root/"labels"/(name+".tif")
    require(checksum(mask_path) == record["label_hash"], "Aligned label changed")
    require([rgb_path.stat().st_size, rgb_path.stat().st_mtime_ns] == record["stat"][:2],
            "Original image changed")
    result = []
    with rasterio.Env(GDAL_CACHEMAX=48000000, GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(rgb_path) as rgb, rasterio.open(mask_path) as seg:
            require(grid(rgb) == record["image"] and rgb.transform.almost_equals(seg.transform, precision=1e-12)
                    and rgb.shape == seg.shape and rgb.crs == seg.crs, "Inconsistent grid")
            for item in entries:
                window = Window(item["x"], item["y"], SIDE, SIDE)
                # User-confirmed B,G,R,NIR. The GeoTIFF alpha interpretation is misleading.
                view = rgb.read([3, 2, 1], window=window, masked=False).transpose(1, 2, 0)
                mask = seg.read(1, window=window)
                mask[(view == 0).all(2)] = 255
                counts = np.bincount(mask.ravel(), minlength=256)
                if (counts[255] > SIDE**2//10 or min(counts[k] for k in item["categories"]) < 512
                        or view.max() == view.min()):
                    continue
                tile = f'{item["split"]}-{item["index"]:05d}'
                image, label = f"tiles/{tile}.tif", f"tiles/{tile}.png"
                Image.fromarray(view).save(root/image)
                Image.fromarray(mask).save(root/label)
                result.append(dict(item, image=image, mask=label, sha256=hashlib.sha256(view.tobytes()).hexdigest(),
                                   label_sha256=hashlib.sha256(mask.tobytes()).hexdigest()))
    return result


def prior_hashes(data):
    blocked = {h for part in ("train", "val") for r in read(data/"blue17"/f"{part}.jsonl") for h in r["hashes"]}
    for filename in (data/"change-index-v1").glob("*/*/rows.jsonl"):
        for row in read(filename):
            blocked.update(row.get("hashes", []))
    require(len(blocked) > 200000, "Missing overlap checks")
    return blocked


def freeze_tiles(source, root, records, pools, workers):
    by_name = defaultdict(list)
    for split, limit, seed in (("val", 500, 43), ("train", 750, 42)):
        for item in choose(pools[split], limit, seed, split == "train"):
            by_name[item["scene"]].append(item)
    jobs = [(source, root, r, by_name[r["scene"]]) for r in records if r["scene"] in by_name]
    (root/"tiles").mkdir(exist_ok=True)
    available = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for i, items in enumerate(executor.map(extract, jobs), 1):
            available.extend(items)
            if i % 20 == 0:
                print("sampled", i, "/", len(jobs), flush=True)
    blocked = prior_hashes(root.parent)
    accepted, skipped = {}, Counter(invalid=sum(map(len, by_name.values()))-len(available))
    for split, n in (("val", 400), ("train", 600)):
        accepted[split] = []
        for item in sorted((r for r in available if r["split"] == split), key=lambda r: r["index"]):
            if item["sha256"] in blocked:
                skipped["overlap"] += 1
                continue
            blocked.add(item["sha256"])
            accepted[split].append(item)
            if len(accepted[split]) == n:
                break
        require(len(accepted[split]) == n, "Too few usable tiles")
    require(not ({r["group"] for r in accepted["val"]} & {r["group"] for r in accepted["train"]}),
            "Leaked scene group")
    atomic(root/"tiles.json", json.dumps(dict(tiles=accepted, skipped=skipped)))
    return accepted, skipped


def query(item, cls, names, template=None):
    category = names[str(cls)]
    prompt = f"请勾出影像中的{category}范围"
    if template is not None:
        require(template["query"] in template["instruction"], "Unexpected training prompt")
        prompt = template["instruction"].replace(template["query"], category)
    key = f'scenes-{item["split"]}-{item["index"]}'
    return dict(id=f"{key}-{cls}", source_id=key, group="scenes-"+item["group"], dataset=3,
                task="segment", split=item["split"], category=cls, query=category, instruction=prompt,
                images=[item["image"]], size=[SIDE, SIDE], mask=item["mask"], foreground=cls,
                class_ids=list(range(31)), ignore_index=255)


def replace_pairs(base, fresh, names):
    positions = defaultdict(list)
    for j, row in enumerate(base):
        if row["dataset"] == 3:
            positions[tuple(row["images"])].append(j)
    pairs = list(positions.values())
    require(all(len(p) == 2 for p in pairs) and len(fresh) <= len(pairs), "Expected paired training requests")
    random.Random(42).shuffle(pairs)
    result = list(base)
    for pair, item in zip(pairs, fresh):
        for i, cls in zip(pair, item["categories"]):
            result[i] = query(item, cls, names, base[i])
    return result


def build(source, root, workers):
    require(not (root/"audit.json").exists(), "Frozen experiment already exists")
    info = parse(root/"indexed.json")
    require(info["rule"] == hashlib.sha256(lookup().tobytes()).hexdigest(), "Conversion rule drift")
    records = [parse(p) for p in sorted((root/"index").glob("*.json"))]
    require(len(records) == info["n"], "Incomplete inventory")
    splits = split_scenes(records)
    pools = eligible(records, splits)
    print("groups", Counter(v[0] for v in set(splits.values())), "scenes", Counter(v[0] for v in splits.values()),
          "eligible", {k: len(v) for k, v in pools.items()}, flush=True)
    tiles, skipped = freeze_tiles(source, root, records, pools, workers)
    base = POOL/"equal/instructions_train.jsonl"
    require(checksum(base) == MANIFEST, "Control dataset changed")
    old = list(read(base))
    names = parse(root.parent/"blue17/classes03.json")
    val = [query(item, k, names) for item in tiles["val"] for k in item["categories"]]
    summary = dict(index=info, excluded=skipped, raw_pixels=sum(sum(r["counts"]) for r in records),
                   counts=np.sum([r["counts"] for r in records], axis=0).tolist(),
                   source_classes=int(np.count_nonzero(np.sum([r["raw_counts"] for r in records], 0)[1:])),
                   size_mismatch=sum((r["image"]["width"], r["image"]["height"]) !=
                                     (r["source"]["width"], r["source"]["height"]) for r in records),
                   offset_max=max(max(r["shift"]) for r in records),
                   windows=sum(len(r["windows"]) for r in records), arms={})
    for split in ("train", "val"):
        summary[split] = dict(scenes=sum(v[0] == split for v in splits.values()), eligible=len(pools[split]),
                              groups=len({g for k, g in splits.values() if k == split}),
                              windows=sum(map(len, pools[split].values())), tiles=len(tiles[split]),
                              sampled=len({r["scene"] for r in tiles[split]}),
                              classes=Counter(k for t in tiles[split] for k in t["categories"]))
    for arm, n in (("half", 300), ("fresh", 600)):
        train = replace_pairs(old, tiles["train"][:n], names)
        require(sum(a != b for a, b in zip(train, old)) == 2*n and len(train) == 6000, "Budget drift")
        folder = root/arm
        folder.mkdir(exist_ok=True)
        for key, target in (("assets", "../../blue17/assets"), ("change", "../../change-index-v1"),
                            ("tiles", "../tiles")):
            if not (folder/key).exists():
                (folder/key).symlink_to(target, target_is_directory=True)
            require((folder/key).resolve() == (folder/target).resolve(), "Unexpected asset path")
        hashes = {}
        for split, items in (("train", train), ("val", val)):
            require(len({r["id"] for r in items}) == len(items), "Duplicate instruction")
            path = folder/f"instructions_{split}.jsonl"
            atomic(path, "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in items))
            hashes[split] = checksum(path)
        summary["arms"][arm] = hashes
    require(summary["arms"]["half"]["val"] == summary["arms"]["fresh"]["val"], "Validation mismatch")
    atomic(root/"audit.json", json.dumps(summary, indent=2))
    print("ready", summary["arms"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("/source"))
    cli.add_argument("--out", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    build(args.source, args.out, args.workers)
