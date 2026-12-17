"""Matched exposure: twice on one window vs one visit to each of two windows from the same scene."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from PIL import Image

from scripts.land_data import ROOT, OBJECTS, CATEGORIES, KEYS, TRAIN, VAL
from scripts.night import atomic, checksum, parse, read, require
from scripts.object_data import replay
from scripts.object_experiment import DIGEST as OBJECT_DIGEST

PROMPTS = ("提取{}", "请分割图中的{}。", "将{}区域标成前景", "标出所有{}的范围")
HELD = "请勾出这张影像中的{}范围"


def link(path, target):
    if not path.exists():
        path.symlink_to(target, target_is_directory=target.is_dir())
    require(path.resolve() == target.resolve(), "Unexpected path")


def shared(root):
    require(checksum(OBJECTS/TRAIN) == OBJECT_DIGEST, "Previous manifest drift")
    link(root/"replay.json", ROOT/"replay.json")
    link(root/"areas", ROOT/"tiles")
    link(root/"novel", OBJECTS/"novel")
    data = replay(root)
    grouped = defaultdict(list)
    for r in read(OBJECTS/TRAIN):
        if r["images"][0].startswith("novel/") and r["dataset"] == "new-"+r["category"]:
            grouped[r["dataset"]].append(r)
    require(len(grouped) == 10, "Supplement missing")
    rng = random.Random(42)
    for name, rows in sorted(grouped.items()):
        data.extend(rng.sample(rows, 300 if rows[0]["task"] == "segment" else 100))
    return data


def query(tile, cls, visit):
    name = CATEGORIES[cls-1]
    key = f'land-{tile["index"]}'
    text = HELD if tile["split"] == "val" else PROMPTS[visit % len(PROMPTS)]
    return dict(id=key+f"-{cls}-{visit}", source_id=key, split=tile["split"], group="scenes-"+tile["group"],
                dataset="land-cover-v2", task="segment", category=cls, query=name, instruction=text.format(name),
                images=[tile["image"].replace("tiles/", "areas/")], size=[512, 512],
                mask=tile["mask"].replace("tiles/", "areas/"), foreground=cls, class_ids=[0, *KEYS],
                ignore_index=255)


def requests(groups, repeat):
    rows = []
    for i, pair in enumerate(groups):
        require(len(pair) == 2 and pair[0]["group"] == pair[1]["group"] and pair[0]["scene"] == pair[1]["scene"]
                and pair[0]["requests"] == pair[1]["requests"] and pair[0]["both"] == pair[1]["both"]
                and pair[0]["image"] != pair[1]["image"], "Not a matched pair")
        for visit in range(2):
            tile = pair[0 if repeat else visit]
            for j, cls in enumerate(tile["requests"]):
                rows.append(query(tile, cls, (i+j+2*visit) % 4))
    return rows


def check_tiles(groups):
    hashes, locations = set(), set()
    parts = defaultdict(set)
    for part, entries in groups.items():
        for pair in entries:
            for tile in pair:
                parts[part].add(tile["group"])
                require(tile["split"] == part and tile["sha256"] not in hashes, "Repeated training image")
                hashes.add(tile["sha256"])
                locations.add((tile["scene"], tile["x"], tile["y"]))
                for key, field in (("image", "sha256"), ("mask", "label_sha256")):
                    with Image.open(ROOT/tile[key]) as im:
                        require(hashlib.sha256(im.tobytes()).hexdigest() == tile[field], "Asset drift")
    require(not parts["train"].intersection(parts["val"]) and len(locations) == len(hashes) == 2800+50*len(KEYS),
            "Geographic group overlap")


def build():
    from qwen_rs.data import datasets
    require(not (ROOT/"audit.json").exists(), "Already frozen")
    cohorts = parse(ROOT/"land.json")
    check_tiles(cohorts)
    valid = [query(t, c, 0) for pair in cohorts["val"] for t in pair for c in t["requests"]]
    require(len(valid) == 100*len(KEYS) and Counter(r["foreground"] for r in valid) == {k: 100 for k in KEYS},
            "Validation quota drift")
    audit = dict(replay=checksum(ROOT/"replay.json"), land=checksum(ROOT/"land.json"), arms={})
    compare = None
    for name in ("repeat", "diverse"):
        root = ROOT/name
        root.mkdir(exist_ok=True)
        common = shared(root)
        focused = requests(cohorts["train"], name == "repeat")
        selected = common + focused
        require(len(selected) == len({r["id"] for r in selected}), "Repeated query")
        require(len(focused) == 5600 and Counter(r["foreground"] for r in focused) == {k: 560 for k in KEYS},
                "Training quota drift")
        experiment = common + [{k: row[k] for k in ("group", "foreground", "instruction")} for row in focused]
        require(compare is None or compare == experiment, "Study conditions changed")
        compare = experiment
        for file, rows in ((TRAIN, selected), (VAL, valid)):
            atomic(root/file, "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
        ds, val, _ = datasets(root, 768, True)
        for item in (ds, val):
            for row, *_ in item.items:
                for asset in [*row["images"], *([row["mask"]] if "mask" in row else [])]:
                    require((root/asset).is_file(), "Missing asset")
        pairs = ds.pair_queries(42, 4)
        audit["arms"][name] = dict(train=checksum(root/TRAIN), val=checksum(root/VAL),
                                  tasks=Counter(r["task"] for r in selected), pairs=pairs, units=len(ds),
                                  count=len(selected), windows=len({r["source_id"] for r in focused}))
    a, b = audit["arms"].values()
    require(all(a[k] == b[k] for k in ("pairs", "units", "count", "tasks", "val"))
            and a["windows"] == 1400 and b["windows"] == 2800, "Unmatched training schedule")
    atomic(ROOT/"audit.json", json.dumps(audit, indent=2))
    print(audit, flush=True)


if __name__ == "__main__":
    build()
