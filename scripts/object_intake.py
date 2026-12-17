"""Read-only intake of the additional binary masks and curated YOLO collections."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image
import rasterio

from scripts.night import atomic, checksum, parse, require

ROOT = Path("/data/objects-v1")
SOURCE = Path("/source")
MASKS = {"光伏板", "水产养殖", "浒苔", "高压线塔"}
NAMES = {"光伏": "光伏板", "水产养殖": "水产养殖", "浒苔": "浒苔",
         "日照+东营高压线塔": "高压线塔", "储油罐": "储油罐", "固化池": "固化池",
         "风机": "风机", "桥梁": "桥梁", "灯杆-数据集_高精度2500": "灯杆",
         "井盖-dataset_yolo_mix_v6_quality": "井盖"}


def inventory(source):
    """Match by stem only. Never infer annotation order from directory listings."""
    result = {}
    for top in ("单要素分割类", "目标类"):
        for p in sorted((source/top).iterdir()):
            for d, _, files in os.walk(p):
                d = Path(d)
                if (d.name != "images" and d.parent.name != "images") or not files:
                    continue
                paths = [d/f for f in files if Path(f).suffix.lower() in (".jpg", ".png", ".tif", ".tiff", ".jpeg")]
                require(len(paths) == len({f.stem for f in paths}), "Ambiguous image stem")
                targets = []
                for tag in ("txt", "labels", "annotations"):
                    folder = d.parent/tag if d.name == "images" else d.parent.parent/tag/d.name
                    if folder.exists():
                        labels = [a for a in folder.iterdir() if a.suffix.lower() in
                                  (".png", ".tif", ".txt", ".json", ".xml", ".tiff")]
                        matched = {a.stem: a for a in labels}
                        require(len(labels) == len(matched), "Ambiguous annotation")
                        targets.append(matched)
                result[str(d.relative_to(source))] = [
                    [str(f.relative_to(source)), *(str(v[f.stem].relative_to(source)) if f.stem in v else ""
                                                  for v in targets)] for f in sorted(paths)]
    return result


def parent(name, stem):
    if name == "风机":
        m = re.match(r"E([\d.]+)_N([\d.]+)", stem)
        if m:
            return "_".join(str(math.floor(float(x)*10)) for x in m.groups())
    if name == "水产养殖":
        return stem.split("_y")[0]
    if name == "高压线塔":
        return stem.split("_tile")[0]
    if name == "灯杆":
        return stem.split("_x")[0]
    if name == "井盖":
        return stem
    if name == "桥梁":
        return stem.rsplit("_", 1)[0]
    if m := re.search(r"(?:^|_)([RQST]_\d+_\d+_\d+_\d+)_", stem):
        return m.group(1)
    if m := re.fullmatch(r"([a-zA-Z]*_?)(\d+)", stem):
        return m[1]+str(int(m[2])//32)
    if "_Level_" in stem:
        return stem.split("_Level_")[0]
    return stem.rsplit("_", 2)[0]


def groups(pool):
    """Hold out whole parent groups, preferring a split near 15% of the images."""
    keys = sorted(pool)
    require(len(keys) >= 2, "Insufficient parent groups")
    rng = random.Random(42)
    target = sum(map(len, pool.values()))*.15
    best = (float("inf"), [])
    for _ in range(32):
        rng.shuffle(keys)
        n = 0
        for i, key in enumerate(keys[:-1], 1):
            n += len(pool[key])
            if abs(n-target) < best[0]:
                best = abs(n-target), keys[:i]
            if n >= target:
                break
    return set(best[1])


def candidates(index, source):
    skip = Counter()
    pools = defaultdict(lambda: defaultdict(list))
    for key, rows in sorted(index.items()):
        category = key.split("/")[1]
        if "训练样本_512" in key:
            skip["prior_512"] += len(rows)
            continue
        if category not in NAMES:
            skip[category] += len(rows)
            continue
        name = NAMES[category]
        if key.endswith("/test"):
            skip["test"] += len(rows)
            continue
        split = key.split("/")[-1] if name == "井盖" else None
        lookup = {}
        if name == "灯杆":
            with (source/key).with_name("选择清单.csv").open(encoding="utf-8-sig") as f:
                for line in csv.DictReader(f):
                    part = {"train": "train", "clean_val": "val"}[line["split"]]
                    lookup[line["slice_image"]] = part, line["sample_type"], line["label_sha256"].lower()
            require(len(lookup) == len(rows), "Lamp curation drift")
        for image, label, *_ in rows:
            if not label:
                skip["unpaired"] += 1
                continue
            group = parent(name, Path(image).stem)
            part, kind, sha = lookup.get(Path(image).name, (split, "", ""))
            pools[name][group].append(dict(name=name, raw=image, target=label, group=name+"/"+group,
                                          split=part, kind=kind, sha=sha))
    require(set(pools) == set(NAMES.values()), "Incomplete inventory")
    jobs = []
    stats = {}
    for name, pool in sorted(pools.items()):
        held = groups(pool) if name not in ("灯杆", "井盖") else None
        parts = defaultdict(list)
        for g, rows in sorted(pool.items()):
            for row in rows:
                if held is not None:
                    row["split"] = "val" if g in held else "train"
                parts[row["split"]].append(row)
        require(set(parts) == {"train", "val"} and not ({r["group"] for r in parts["train"]} &
                {r["group"] for r in parts["val"]}), "Invalid split")
        stats[name] = {}
        for part, cap in (("val", 180), ("train", 1200)):
            rows = parts[part]
            random.Random(42).shuffle(rows)
            stats[name][part] = [len(rows), len({r["group"] for r in rows})]
            jobs.extend(rows[:cap])
    return jobs, dict(available=stats, withheld=skip)


def yolo(text, size, lamp=False):
    result = defaultdict(list)
    w, h = size
    for line in text.splitlines():
        if not line.strip():
            continue
        cat, *numbers = line.split()
        if cat not in (("0", "1") if lamp else ("0",)) or len(numbers) != 4:
            raise ValueError("class_or_shape")
        x, y, a, b = map(float, numbers)
        if not all(0 <= v <= 1 for v in (x, y, a, b)) or not a or not b:
            raise ValueError("invalid_box")
        raw = ((x-a/2)*w, (y-b/2)*h, (x+a/2)*w, (y+b/2)*h)
        box = [min(u, max(0., round(v, 4))) for v, u in zip(raw, (w, h, w, h))]
        if box[2]-box[0] < .5 or box[3]-box[1] < .5:
            raise ValueError("degenerate")
        result[cat].append(dict(xyxy=box, truncated=min(box[0], box[1], w-box[2], h-box[3]) < 1))
    return dict(result)


def read_pixels(path, name):
    if name in ("高压线塔", "水产养殖"):
        with rasterio.open(path) as f:
            if f.count != 4 or set(f.dtypes) != {"uint8"}:
                raise ValueError("non_bgrn")
            return Image.fromarray(f.read([3, 2, 1]).transpose(1, 2, 0))
    with Image.open(path) as im:
        if im.mode != "RGB":
            raise ValueError("non_rgb")
        return im.copy()


def fingerprint(im):
    return hashlib.sha256(im.tobytes()).hexdigest()


def decode(row, source=SOURCE, root=ROOT):
    name = row["name"]
    uid = hashlib.sha256(row["raw"].encode()).hexdigest()[:24]
    record = dict(row, uid=uid, image=f"novel/{uid}.tif")
    target = source/row["target"]
    try:
        im = read_pixels(source/row["raw"], name)
        if im.size not in ((512, 512), (1024, 1024)):
            raise ValueError("shape")
        if np.std(np.asarray(im.convert("L").resize((64, 64)))) < 2:
            raise ValueError("blank")
        if name in MASKS:
            with rasterio.open(target) as label:
                if label.count != 1 or (label.width, label.height) != im.size:
                    raise ValueError("mask_shape")
                mask = label.read(1)
                if not ((mask == 0) | (mask == 1)).all():
                    raise ValueError("mask_values")
            mask = mask.astype(np.uint8)
            # Completely black margins are not reliable negatives.
            mask[(np.asarray(im).max(axis=-1) == 0) & (mask == 0)] = 255
            if (mask == 255).mean() > .75:
                raise ValueError("margin")
            record.update(mask=f"novel/{uid}.png", foreground=1, ignore_index=255,
                          positive=bool((mask == 1).any()), pixels=int((mask == 1).sum()))
            label = Image.fromarray(mask)
            label.save(root/record["mask"])
            record["label_sha256"] = fingerprint(label)
        else:
            data = target.read_bytes()
            boxes = yolo(data.decode("utf-8-sig"), im.size, name == "灯杆")
            if name == "灯杆":
                kind = "positive" if "0" in boxes else "manhole" if "1" in boxes else "empty"
                if kind != row["kind"] or hashlib.sha256(data).hexdigest() != row["sha"]:
                    raise ValueError("lamp_manifest")
            record.update(boxes=boxes.get("0", []), second=boxes.get("1", []), positive="0" in boxes)
        record.update(size=im.size, sha256=fingerprint(im))
        im.save(root/record["image"])
        return record
    except (ValueError, OSError) as e:
        return dict(row, error=str(e)[:65] if isinstance(e, ValueError) else type(e).__name__)


def prepare(root=ROOT, source=SOURCE):
    root.mkdir(exist_ok=True)
    (root/"novel").mkdir(exist_ok=True)
    require(not (root/"audit.json").exists() and not (root/"decoded.json").exists(), "Already staged")
    if not (root/"inventory.json").exists():
        atomic(root/"inventory.json", json.dumps(inventory(source), ensure_ascii=False))
    jobs, report = candidates(parse(root/"inventory.json"), source)
    print(report, len(jobs), flush=True)
    atomic(root/"inventory-audit.json", json.dumps(report, ensure_ascii=False))
    count = Counter()
    decoded = []
    with ThreadPoolExecutor(7) as workers, rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for i, record in enumerate(workers.map(lambda r: decode(r, source, root), jobs), 1):
            count[(record["name"], record["split"], record.get("error", str(record.get("positive"))))] += 1
            decoded.append(record)
            if i % 500 == 0:
                print(i, count.most_common(4), record["name"], flush=True)
    atomic(root/"decoded.json", json.dumps(decoded, ensure_ascii=False))
    print(count, flush=True)
    print("complete", checksum(root/"decoded.json"), flush=True)


if __name__ == "__main__":
    prepare()
