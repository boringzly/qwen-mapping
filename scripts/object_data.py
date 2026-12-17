"""Freeze a capped ten-source expansion and a separate, training-only replay."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image

from scripts.adaptive_experiment import DATA as PRIOR, DIGEST
from scripts.night import atomic, checksum, parse, read, require
from scripts.object_intake import MASKS, NAMES, ROOT, fingerprint
from scripts.scene_data import prior_hashes

RELEVANT = {"风机": 12, "桥梁": 13, "光伏板": 16}
TRAIN, VAL = "instructions_train.jsonl", "instructions_val.jsonl"


def unit(im):
    vec = np.array(im.convert("L").resize((16, 16), Image.Resampling.BOX), dtype=np.float32).flatten()
    vec -= vec.mean()
    return vec/max(1e-6, np.linalg.norm(vec))


def views(path):
    with Image.open(path) as im:
        if im.size == (512, 512):
            return [fingerprint(im)], [unit(im)]
        gray = im.convert("L")
        windows = [(x, y, x+512, y+512) for x, y in ((0, 0), (512, 0), (0, 512), (512, 512), (256, 256))]
        return ([fingerprint(im), *(fingerprint(im.crop(b)) for b in windows)],
                [unit(gray), *(unit(gray.crop(b)) for b in windows)])


def similar(vectors, references):
    """Reject if any whole image or 512 crop has extremely high thumbnail correlation."""
    if not len(references):
        return np.zeros(len(vectors), dtype=bool)
    refs = np.array(references, dtype=np.float32)
    answer = []
    for i in range(0, len(vectors), 64):
        batch = vectors[i:i+64]
        sims = np.concatenate(batch, axis=0) @ refs.T
        answer.extend(np.maximum.reduceat(sims.max(axis=1), np.cumsum([0]+[len(v) for v in batch[:-1]])) >= .985)
    return np.asarray(answer)


def screen(root):
    saved = root/"screened.json"
    source = checksum(root/"decoded.json")
    if saved.is_file():
        value = parse(saved)
        require(value["digest"] == source, "Staged images changed")
        return value
    blocked = prior_hashes(root.parent)
    old = parse(root.parent/"seg-scenes-v1/tiles.json")["tiles"]
    for t in old["train"] + old["val"] + parse(PRIOR/"windows.json"):
        blocked.add(t["sha256"])
    records = parse(root/"decoded.json")
    reasons = Counter()
    hashes, features = {}, {}
    clean = []
    for r in records:
        if "error" in r:
            reasons[r["name"]+"/"+r["error"]] += 1
        else:
            clean.append(r)
    with ThreadPoolExecutor(5) as executor:
        for i, (r, (h, vectors)) in enumerate(zip(clean, executor.map(lambda r: views(root/r["image"]), clean)), 1):
            require(r["sha256"] == h[0], "Staged pixels changed")
            hashes[r["uid"]] = h
            features[r["uid"]] = vectors
            if i % 2000 == 0:
                print("screen", i, flush=True)
    def reference(r):
        with Image.open(root.parent/"blue17"/r["inputs"][0]) as im:
            return unit(im)
    reject = set()
    for key, number in RELEVANT.items():
        with ThreadPoolExecutor(4) as ex:
            prior = list(ex.map(reference, read(root.parent/f"blue17/metadata/{number}.jsonl")))
        batch = [r for r in clean if r["name"] == key]
        flags = similar([features[r["uid"]] for r in batch], prior)
        reject.update(r["uid"] for r, hit in zip(batch, flags) if hit)
        print("prior", key, len(prior), sum(flags), flush=True)
    # Compare full images to all held-out images across categories, including lamp vs manhole.
    val = [r for r in clean if r["split"] == "val"]
    train = [r for r in clean if r["split"] == "train"]
    flags = similar([features[r["uid"]] for r in train], [features[r["uid"]][0] for r in val])
    reject.update(r["uid"] for r, hit in zip(train, flags) if hit)
    # A 512 lamp slice may itself be part of a larger image in the other collection.
    manhole_train = [r for r in train if r["name"] == "灯杆"]
    refs = [v for r in val if r["name"] == "井盖" for v in features[r["uid"]]]
    flags = similar([features[r["uid"]] for r in manhole_train], refs)
    reject.update(r["uid"] for r, hit in zip(manhole_train, flags) if hit)
    kept, full, crops = [], set(), set()
    for r in val + train:
        h = hashes[r["uid"]]
        if blocked.intersection(h):
            reasons[r["name"]+"/prior"] += 1
        elif r["uid"] in reject:
            reasons[r["name"]+"/similar"] += 1
        elif h[0] in full or h[0] in crops or full.intersection(h[1:]):
            reasons[r["name"]+"/repeat"] += 1
        else:
            kept.append(r)
            full.add(h[0])
            crops.update(h[1:])
    value = dict(kept=kept, skipped=reasons, digest=source)
    atomic(saved, json.dumps(value, ensure_ascii=False))
    return value


def select(rows, count):
    """Keep real negatives, capped at 30% where positives are available."""
    require(len(rows) >= count, "Too few eligible images")
    yes = [r for r in rows if r["positive"]]
    no = [r for r in rows if not r["positive"]]
    take = min(len(yes), count - min(round(count*.3), len(no)))
    require(take > 0, "No foreground")
    return yes[:take] + no[:count-take]


def prompt(task, name, split, rng):
    if task == "detect":
        options = ("框出所有{}", "请检测图中的{}。", "用矩形框标出每个{}", "请用方框标注影像里的全部{}。")
    else:
        options = ("提取{}", "请分割图中的{}。", "将{}区域标成前景", "请勾出影像中的{}范围")
    return (rng.choice(options[:-1]) if split == "train" else options[-1]).format(name)


def instruction(row, rng, secondary=False):
    source = row["name"]
    name = "井盖" if secondary else source
    task = "segment" if source in MASKS else "detect"
    ident = "novel-"+row["uid"]
    result = dict(id=ident+"@"+name, source_id=ident, dataset="new-"+source, split=row["split"],
                  task=task, group="novel/"+row["group"], category=name, query=name,
                  instruction=prompt(task, name, row["split"], rng), images=[row["image"]], size=row["size"])
    if task == "segment":
        result.update(mask=row["mask"], foreground=1, ignore_index=255)
    else:
        result["boxes"] = row["second" if secondary else "boxes"]
    return result


def replay(root):
    plan = parse(root/"replay.json")
    require(plan["base"] == DIGEST == checksum(PRIOR/TRAIN), "Base manifest drift")
    ids = plan["indices"]
    old = list(read(PRIOR/TRAIN))
    require(ids == sorted(set(ids)) and all(type(i) is int and 0 <= i < len(old) for i in ids), "Bad selection")
    rows = [old[i] for i in ids]
    require(all(r["split"] == "train" for r in rows), "Not a training selection")
    for key in ("tiles", "prior", "assets", "change"):
        if not (root/key).exists():
            (root/key).symlink_to(PRIOR/key, target_is_directory=True)
        require((root/key).resolve() == (PRIOR/key).resolve(), "Unexpected replay path")
    return rows


def build(root=ROOT):
    from qwen_rs.data import datasets
    require(not (root/"audit.json").exists(), "Already frozen")
    result = screen(root)
    pools = defaultdict(list)
    for row in result["kept"]:
        pools[row["split"], row["name"]].append(row)
    print("withheld", result["skipped"], flush=True)
    print("available", [(k, len(v), sum(r["positive"] for r in v)) for k, v in pools.items()], flush=True)
    mix = replay(root)
    rng = random.Random(42)
    stats = {}
    for part, cap, file in (("train", 600, TRAIN), ("val", 100, VAL)):
        data = mix.copy() if part == "train" else []
        stats[part] = {}
        for name in sorted(NAMES.values()):
            selected = select(pools[part, name], cap)
            extra = 0
            for row in selected:
                data.append(instruction(row, rng))
                if name == "灯杆" and part == "train" and row["second"]:
                    data.append(instruction(row, rng, True))
                    extra += 1
            stats[part][name] = dict(images=len(selected), groups=len({r["group"] for r in selected}),
                                     positive=sum(r["positive"] for r in selected), second=extra)
        require(len(set(r["id"] for r in data)) == len(data), "Repeated instruction")
        atomic(root/file, "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in data))
    train, val, _ = datasets(root, 768, True)
    pairs = train.pair_queries(42, 4)
    result = dict(sources=stats, prior=len(mix), train=checksum(root/TRAIN), val=checksum(root/VAL),
                  replay=checksum(root/"replay.json"), decoded=result["digest"], skipped=result["skipped"],
                  tasks=Counter(r[1] for r in train.items), units=len(train), pairs=pairs,
                  instructions=len(train.items), validation=len(val))
    atomic(root/"audit.json", json.dumps(result, indent=2, ensure_ascii=False))
    print(result, flush=True)


if __name__ == "__main__":
    build()
