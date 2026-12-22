"""Build a new instruction manifest without the entire suspect turbine collection."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.land_manifest import link
from scripts.night import atomic, checksum, check_val, read, require
from scripts.refine import DATA as SOURCE, DIGEST as ORIGINAL, TRAIN, VALID

DATA = SOURCE.parent/"coverage-v1"
DIGEST = "570e13d3e5cd1b14a04c9c1046ea41fda7d7499db491b3f831a3a49ce1dd8624"
ROOT = Path("runs/coverage-v1")
BATCH = "new-风机"
OBJECTS = Path("/data/objects-v1")
HASHES = {
    "train": "f0d8655250a2c6f43288a77d86f2001de8a9ca16c65ce20fd52364d0f7060c3a",
    "val": "34a7930388a5379f6c6b5c68c87ff0085154185ca9a54c0918b202d5f3dfe257",
}


def green_box(rgb, boxes):
    """Screen only. A green line near three annotated edges suggests a burned-in box."""
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    pixels = (green >= 150) & (green-red >= 70) & (green-blue >= 70)
    for b in boxes:
        x, y, u, v = map(round, b["xyxy"])
        if min(u-x, v-y) < 12:
            continue
        edges = [pixels[max(0, yy-4):yy+5, x:u].any(0) for yy in (y, v)]
        edges += [pixels[y:v, max(0, xx-4):xx+5].any(1) for xx in (x, u)]
        if sum(line.mean() >= .7 for line in edges) >= 3:
            return True
    return False


def inspect(root, row):
    with Image.open(root/row["images"][0]) as im:
        require(im.mode == "RGB" and list(im.size) == row["size"], "Bad turbine image")
        return green_box(np.asarray(im), row["boxes"])


def screen():
    stats, catalog = {}, {}
    for split, digest in HASHES.items():
        file = OBJECTS/f"instructions_{split}.jsonl"
        require(checksum(file) == digest, "Turbine manifest changed")
        rows = [r for r in read(file) if r["dataset"] == BATCH]
        require(len(rows) == (600 if split == "train" else 100), "Unexpected collection size")
        flags = {r["id"]: inspect(OBJECTS, r) for r in rows}
        require(len(flags) == len(rows), "Repeated instruction")
        stats[split] = dict(images=len(rows), flagged=sum(flags.values()))
        if split == "train":
            catalog = flags
    return stats, catalog


def partition(lines):
    keep, excluded = [], []
    for line in lines:
        r = json.loads(line)
        require(r["split"] == "train", "Non-training example")
        if r["dataset"] == BATCH:
            excluded.append(r)
        else:
            keep.append(line)
    return keep, excluded


def prepare():
    from qwen_rs.data import datasets
    require(checksum(SOURCE/TRAIN) == ORIGINAL, "Input changed")
    check_val(SOURCE, VALID)
    keep, excluded = partition((SOURCE/TRAIN).read_text(encoding="utf8").splitlines(True))
    require(len(keep) == 14500 and len(excluded) == 100, "Wrong budget")
    stats, catalog = screen()
    excluded_images = {r["images"][0] for r in excluded}
    require(len(excluded_images) == len(excluded) and all(
        (SOURCE/r["images"][0]).samefile(OBJECTS/r["images"][0]) for r in excluded
    ), "Unexpected image reference")
    stats["removed"] = dict(images=len(excluded), flagged=sum(catalog[r["id"]] for r in excluded))
    retained = [json.loads(line) for line in keep]
    require(not excluded_images.intersection(p for r in retained for p in r["images"]), "Image reused")
    wind = [r for r in retained if r.get("query") == "风机"]
    require(len(wind) == 160 and all(r["dataset"] == 12 for r in wind), "Unexpected wind source")
    require(not any(inspect(SOURCE, r) for r in wind), "Another outlined turbine")
    DATA.mkdir(exist_ok=True)
    for path in SOURCE.iterdir():
        if path.is_dir() or path.name == "instructions_val.jsonl":
            link(DATA/path.name, path)
    if not (DATA/TRAIN).exists():
        atomic(DATA/TRAIN, "".join(keep))
    require(checksum(DATA/TRAIN) == DIGEST, "Filtered manifest mismatch")
    check_val(DATA, VALID)
    train, _, _ = datasets(DATA, 768, True)
    pairs = train.pair_queries(42, 4)
    require(pairs == 3532 and len(train) == 10968, "Changed pairing budget")
    report = dict(source=ORIGINAL, train=DIGEST, screen=stats,
                  tasks=Counter(r["task"] for r in retained), units=len(train), pairs=pairs)
    ROOT.mkdir(parents=True, exist_ok=True)
    atomic(ROOT/"audit.json", json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    prepare()
