"""Build matched pilots or a full joint manifest. Never mix the extra test scenes into training."""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from PIL import Image


def read(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def indexed(root, split, count):
    for offset in range(0, count, 256):
        rows = list(read(root/split/f"{offset:06d}"/"rows.jsonl"))
        if [r["index"] for r in rows] != list(range(offset, min(offset+256, count))):
            raise ValueError(f"Incomplete block at {split}/{offset}")
        yield from rows


@lru_cache(maxsize=32)
def blank(width, height):
    return {hashlib.sha256(bytes([v])*(width*height*3)).hexdigest() for v in (0, 255)}


def identity(row, split):
    stem = Path(row["name"]).stem
    if split in ("positive", "negative"):
        # Field campaign and tile, irrespective of polarity.
        return "external:"+stem
    # Ignore the new serial number when protecting a source tile across splits.
    return "sorted:"+stem.partition("_")[2]


def keys(row, split):
    return {identity(row, split), *row.get("hashes", [])}


def overlap(base, index, count):
    """Recover the original scene prefixes from exact image pairs, never from serial order."""
    old, scenes, matches = {}, {"train": set(), "val": set()}, Counter()
    for split in scenes:
        for row in read(base/(split+".jsonl")):
            if row["task"] == "change":
                old[tuple(sorted(row["hashes"]))] = (split, row["mask"])
    for row in indexed(index, "positive", count):
        if "error" in row:
            continue
        pair = tuple(sorted(row["hashes"]))
        if pair in old:
            split, mask = old[pair]
            with Image.open(base/mask) as im:
                equal = hashlib.sha256(im.tobytes()).hexdigest() == row["label_hash"]
            matches[split if equal else split+"_mask_conflict"] += 1
            scenes[split].add(identity(row, "positive").rsplit("_", 1)[0])
    return dict(matches, train_prefixes=len(scenes["train"]), val_prefixes=len(scenes["val"]),
                shared_prefixes=len(scenes["train"] & scenes["val"]))


def filter_rows(rows, split, blocked, stats):
    """Exclude every occurrence of a conflicting pair. Treat A/B and B/A as the same input."""
    labels, conflicts, used = {}, set(), set()
    for row in rows:
        if "error" not in row:
            pair = tuple(sorted(row["hashes"]))
            if labels.setdefault(pair, row["label_hash"]) != row["label_hash"]:
                conflicts.add(pair)
    for r in rows:
        ids = keys(r, split)
        if "error" in r:
            reason = "unsupported"
        elif ids & blank(*r["size"]) or r["hashes"][0] == r["hashes"][1]:
            reason = "blank_or_identical"
        elif tuple(sorted(r["hashes"])) in conflicts:
            reason = "conflicting_labels"
        elif ids & blocked:
            reason = "reserved"
        elif ids & used:
            reason = "repeat"
        elif split in ("positive", "negative") and bool(r["pixels"]) != (split == "positive"):
            reason = "folder_disagreement"
        else:
            used.update(ids)
            yield r
            reason = "positive" if r["pixels"] else "negative"
        stats[reason] += 1


def instruction(r, partition, split, position=None):
    i = r["index"]
    stem = f"change/{partition}/{i//256*256:06d}/{i}_"
    group = identity(r, partition)
    if split == "test":
        group = group.rsplit("_", 1)[0]
    source = f"cd-{partition}-{i}"
    prompts = ["检测两期影像的变化区域", "标出发生变化的区域。", "提取两期影像的变化掩膜"]
    return dict(id=source+"@变化区域", source_id=source, group=group, split=split, task="change",
                category="变化区域", query="变化区域", dataset="cd-test" if split == "test" else "cd",
                instruction=prompts[(i if position is None else position) % len(prompts)]
                if split == "train" else "两期影像中哪些位置发生了变化？",
                images=[stem+"a.tif", stem+"b.tif"], size=r["size"], mask=stem+"mask.png", foreground=255)


def pick(rows, n_pos, n_neg):
    chosen = []
    for r in rows:
        if r["pixels"] and n_pos:
            n_pos -= 1
        elif not r["pixels"] and n_neg:
            n_neg -= 1
        else:
            continue
        chosen.append(r)
    if n_pos or n_neg:
        raise ValueError("Not enough audited examples of each polarity")
    return chosen


def replay_with_pairs(base, replay):
    """Keep per-source quotas but use two distinct requests per selected multi-class image."""
    quotas = Counter(r["dataset"] for r in replay if r["dataset"] in (3, 22))
    groups = defaultdict(dict)
    for row in read(base/"instructions_train.jsonl"):
        if row["dataset"] in quotas and ("boxes" not in row or row["boxes"]):
            groups[row["source_id"]][row["category"]] = row
    fixed = [r for r in replay if r["task"] != "change" and r["dataset"] not in quotas]
    for key in sorted(groups, key=lambda k: hashlib.sha256(k.encode()).digest()):
        rows = list(groups[key].values())
        src = rows[0]["dataset"]
        if len(rows) >= 2 and quotas[src] >= 2:
            fixed.extend(rows[:2])
            quotas[src] -= 2
    if any(quotas.values()):
        raise ValueError("Insufficient paired replay")
    return fixed


def write(out, index, base, splits):
    out.mkdir(parents=True)
    for name, src in [("change", index), ("assets", base/"assets")]:
        (out/name).symlink_to(os.path.relpath(src.resolve(), out.resolve()), target_is_directory=True)
    checks = []
    for split, rows in splits.items():
        path = out/f"instructions_{split}.jsonl"
        with path.open("w", encoding="utf8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        checks.append(f"{digest}  {path.name}\n")
        print(out.name, split, len(rows), Counter(r["task"] for r in rows), digest)
    (out/"SHA256SUMS").write_text("".join(checks))


def prepare(base, index, out, val_count, full, baseline):
    counts = json.loads((index/"complete.json").read_text()) if full else {
        "train": 2048, "val": 1024 if baseline else val_count}
    reserved = {h for s in ("train", "val") for r in read(base/(s+".jsonl")) for h in r["hashes"]}
    old = base if full else base/"pilot2"
    replay = list(read(old/"instructions_train.jsonl"))
    val = list(read(old/"instructions_val.jsonl"))
    stats, test, selected = {}, [], {}
    order = ("positive", "negative", "val", "train") if full else ("val", "train")
    if baseline:
        order = ("val",)
    for split in order:
        rows = list(indexed(index, split, counts[split]))
        stats[split] = Counter()
        clean = list(filter_rows(rows, split, reserved, stats[split]))
        print(split, stats[split], flush=True)
        # Protect all readable imagery in a higher-priority pool, even rejected tiles.
        if split != "train":
            for r in rows:
                reserved.update(keys(r, split))
        if split in ("positive", "negative"):
            test.extend(instruction(r, split, "test") for r in clean)
        else:
            selected[split] = clean
    if full:
        stats["legacy_overlap"] = overlap(base, index, counts["positive"])
        print("legacy_overlap", stats["legacy_overlap"], flush=True)
        train = replay + [instruction(r, "train", "train") for r in selected["train"]]
        val.extend(instruction(r, "val", "val") for r in selected["val"])
        write(out, index, base, dict(train=train, val=val, test=test))
    elif baseline:
        val.extend(instruction(r, "val", "val") for r in pick(selected["val"], 256, 256))
        write(out, index, base, dict(train=replay, val=val))
    else:
        fixed = replay_with_pairs(base, replay)
        fixed.extend([r for r in replay if r["task"] == "change"][:128])
        val.extend(instruction(r, "val", "val") for r in pick(selected["val"], 256, 256))
        for arm, pos, neg in [("mixed", 256, 384), ("positive", 640, 0)]:
            batch = pick(selected["train"], pos, neg)
            train = fixed + [instruction(r, "train", "train", i) for i, r in enumerate(batch)]
            write(out/arm, index, base, dict(train=train, val=val))
    (out/"audit.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("index", "base", "out"):
        p.add_argument("--"+arg, required=True, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot-val-count", type=int, dest="val_count")
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--full", action="store_true")
    prepare(**vars(p.parse_args()))
