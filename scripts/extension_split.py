"""Private, frozen inventories for the satellite and aerial extension. No crops or training here."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import random
import re

import numpy as np
from PIL import Image

from scripts.land_data import CATEGORIES, GROUPS
from scripts.night import atomic, checksum, parse, require
from scripts.scene_data import split_scenes
from scripts.scene_index import ROOT as FIRST, lookup

OUT = Path("/prepared")
SOURCE = Path("/source")
CLASSES = ("背景", "建筑", "道路", "水体", "林地", "耕地", "大棚", "彩钢房")


def aerial_groups(names):
    """Group adjacent sheet numbers within each prefix, without inferring geographic bounds."""
    positions = {}
    for name in sorted(names):
        m = re.fullmatch(r"([A-Z][0-9]{2}[A-Z])([0-9]{6}|[0-9]{8})", name)
        require(m, "Unexpected aerial sheet ID")
        block, digits = m.groups()
        middle = len(digits)//2
        positions[name] = (block, int(digits[:middle]), int(digits[middle:]))
    groups = {}
    for name in sorted(positions):
        if name in groups:
            continue
        pending = [name]
        while pending:
            n = pending.pop()
            if n in groups:
                continue
            groups[n] = name
            p, y, x = positions[n]
            pending.extend(k for k, (q, v, u) in positions.items() if k not in groups and
                           q == p and abs(x-u) <= 1 and abs(y-v) <= 1)
    return groups


def aerial_split(sheets, seed=42):
    groups = aerial_groups(sheets)
    ids = sorted(set(groups.values()))
    rng = random.Random(seed)
    # Pick a reproducible subset closest to 20% of sheets. Require both sheet families.
    choices = []
    for _ in range(1000):
        rng.shuffle(ids)
        held = set()
        for k in ids:
            held.add(k)
            val = {s for s, g in groups.items() if g in held}
            if len(val) > len(sheets)*.3:
                break
            train = set(sheets)-val
            if all({s[:4] for s in part} == {s[:4] for s in sheets} and
                   set().union(*(sheets[s] for s in part)) == set(range(1, 8)) for part in (train, val)):
                choices.append((abs(len(val)-len(sheets)*.2), val))
    require(choices, "No independent aerial split covers all classes")
    picked = min(choices, key=lambda x: x[0])[1]
    return {name: ("val" if name in picked else "train", g) for name, g in groups.items()}


def air():
    src = SOURCE/"航空"
    require(tuple((src/"分类体系.txt").read_text(encoding="utf-8-sig").strip().split("，")) == CLASSES[1:],
            "Aerial taxonomy changed")
    images = {p.stem: p for p in (src/"images_3b").glob("*.jpg")}
    masks = {p.stem: p for p in (src/"labels").glob("*.png")}
    require(images.keys() == masks.keys() and len(images) == 990, "Unexpected aerial pairs")
    records = {}
    sheets, seen = defaultdict(set), set()
    for k in sorted(images):
        m = re.fullmatch(r"(.+)_r[0-9]+_c[0-9]+", k)
        require(m, "Unexpected aerial tile")
        sheet = m.group(1)
        with Image.open(images[k]) as im, Image.open(masks[k]) as mask:
            require(im.mode == "RGB" and mask.mode == "L" and im.size == mask.size == (1024, 1024),
                    "Wrong aerial image format")
            sha = hashlib.sha256(im.tobytes()).hexdigest()
            require(sha not in seen, "Duplicate RGB tile")
            seen.add(sha)
            hist = np.bincount(np.array(mask).ravel(), minlength=8)
            require(len(hist) == 8, "Invalid aerial label")
            sheets[sheet].update(int(v) for v in np.flatnonzero(hist) if v)
            records[k] = dict(sheet=sheet, rgb=sha, label=checksum(masks[k]), counts=hist.tolist())
    require(len(sheets) == 33 and set(Counter(r["sheet"] for r in records.values()).values()) == {30},
            "Changed aerial collection")
    splits = aerial_split(sheets)
    for r in records.values():
        r["split"], r["group"] = splits[r["sheet"]]
    summary = {}
    for part in ("train", "val"):
        rows = [r for r in records.values() if r["split"] == part]
        summary[part] = dict(tiles=len(rows), sheets=len({r["sheet"] for r in rows}),
                             groups=len({r["group"] for r in rows}),
                             positive={label: sum(r["counts"][i] > 0 for r in rows)
                                       for i, label in enumerate(CLASSES) if i})
    return dict(records=records, summary=summary, labels=CLASSES, metres_approx=.2)


def satellite_split(old, new):
    """Anchor existing spatial groups. Never join the old validation region to new training."""
    fixed = split_scenes([old[k] for k in sorted(old)])
    ids = sorted(set(new)-set(old))
    joined = split_scenes([old[k] for k in sorted(old)]+[new[k] for k in ids])
    anchors = defaultdict(set)
    for k, (part, _) in fixed.items():
        anchors[joined[k][1]].add(part)
    result = {}
    for k in ids:
        part, group = joined[k]
        if "val" in anchors[group]:
            part = "reserve"
        elif "train" in anchors[group]:
            part = "train"
        result[k] = (part, group)
    return result


def satellite():
    staged = OUT/"satellite"
    rule = hashlib.sha256(lookup().tobytes()).hexdigest()
    require(parse(staged/"indexed.json") == dict(n=500, rule=rule), "Wait for satellite indexing")
    def read_grid(root):
        data = {}
        for file in sorted((root/"index").glob("*.json")):
            r = parse(file)
            require(r["rule"] == rule and r["scene"] == file.stem, "Unexpected scene")
            data[file.stem] = {key: r[key] for key in ("scene", "image", "shift")}
        return data
    old, new = read_grid(FIRST), read_grid(staged)
    shared = sorted(set(old) & set(new))
    require((len(old), len(new), len(shared)) == (186, 500, 2), "Source inventory changed")
    for name in shared:
        for directory in ("images", "label"):
            path = Path(directory)/(name+".tif")
            require(checksum(SOURCE/"卫星"/path) == checksum(Path("/previous")/path),
                    "Same name but different bytes. Review before combining")
    def intersection(a, b):
        x, y, u, v = a["image"]["bounds"]
        l, t, r, h = b["image"]["bounds"]
        return max(0, min(u, r)-max(x, l))*max(0, min(v, h)-max(y, t))/((u-x)*(v-y))
    rows = {}
    for name, (part, group) in satellite_split(old, new).items():
        overlap = max(intersection(new[name], v) for v in old.values())
        require(not (part == "val" and overlap > 0), "New validation overlaps the old pool")
        rows[name] = dict(split=part, group=group, overlap=overlap)
    stats = dict(duplicates=len(shared), partial=sum(r["overlap"] > 0 for r in rows.values()),
                 max_overlap=max(r["overlap"] for r in rows.values()),
                 max_shift=max(max(r["shift"]) for r in new.values()),
                 scenes=Counter(r["split"] for r in rows.values()),
                 groups=Counter(dict((r["group"], r["split"]) for r in rows.values()).values()))
    return dict(records=rows, excluded=shared, summary=stats, rule=rule, metres=2, bands="BGRN")


def support():
    """Count candidate windows before class pairing, image deduplication or sampling."""
    splits = parse(OUT/"satellite.split.json")["records"]
    totals = {p: np.zeros((len(GROUPS), 2), dtype=np.int64) for p in ("train", "val", "reserve")}
    for key, meta in splits.items():
        record = parse(OUT/"satellite/index"/(key+".json"))
        require(record["label_hash"] == checksum(OUT/"satellite/labels"/(key+".tif")), "Changed aligned labels")
        hist = np.asarray([w[2] for w in record["windows"]]).reshape(-1, 31)
        counts = np.array([(hist[:, ids].sum(axis=1) >= 512).sum() for ids in GROUPS])
        totals[meta["split"]] += np.stack((counts > 0, counts), axis=1)
    return {p: dict(zip(CATEGORIES, v.tolist())) for p, v in totals.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("domain", choices=("aerial", "satellite"))
    domain = cli.parse_args().domain
    path = OUT/(domain+".split.json")
    result = air() if domain == "aerial" else satellite()
    text = json.dumps(result, sort_keys=True, ensure_ascii=False)
    if path.exists():
        require(path.read_text(encoding="utf8") == text, "Inventory changed, use a separate output directory")
    else:
        atomic(path, text)
    print(domain, checksum(path), result["summary"], flush=True)
    if domain == "satellite":
        print("positive scenes / candidate windows", support(), flush=True)


if __name__ == "__main__":
    main()
