"""Audit the frozen change pool and vary the positive fraction at fixed task quotas."""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from scripts.compare_change import VAL_HASH
from scripts.prepare_change import filter_rows, indexed, instruction, keys, read, write

CHANGE_HASH = "1f3f64b8d8269c786d6bc650acb1314b254dc8b26ff40ddd1b28e7fe659ade83"
LEGACY_HASH = "6a6cf00d48fefd149ee4598d68585e1fca88a9fe0b26a34736ffa8d18ad3e8a2"
COUNTS = dict(positive=3606, negative=12180, val=22685, train=208705)
ARMS = ("equal", "double")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_val(folder, digest):
    require(checksum(folder/"instructions_val.jsonl") == digest, f"Validation changed in {folder}")


def frozen_val(base, index, dest):
    """Build the new validation-only view while train is still being indexed."""
    blocked = {h for split in ("train", "val") for r in read(base/f"{split}.jsonl") for h in r["hashes"]}
    for part in ("positive", "negative"):
        for row in indexed(index, part, COUNTS[part]):
            blocked.update(keys(row, part))
    rows = list(indexed(index, "val", COUNTS["val"]))
    clean = list(filter_rows(rows, "val", blocked, Counter()))
    write(dest, index, base, dict(train=list(read(base/"pilot2/instructions_train.jsonl")),
                                  val=[instruction(r, "val", "val") for r in clean]))
    check_val(dest, CHANGE_HASH)


def audit(root):
    """Check all released rows against their original index, including both dates."""
    base, index, full = root/"blue17", root/"change-index-v1", root/"cd-full-v1"
    require(json.loads((index/"complete.json").read_text()) == COUNTS, "Incomplete index")
    check_val(base, LEGACY_HASH)
    check_val(root/"cd-baseline-v1", VAL_HASH)
    check_val(root/"cd-val-v1", CHANGE_HASH)
    summary = json.loads((full/"audit.json").read_text())
    protected = {h for split in ("train", "val") for r in read(base/f"{split}.jsonl") for h in r["hashes"]}
    views = {}
    for split in ("train", "val", "test"):
        stream = read(full/f"instructions_{split}.jsonl")
        if split != "test":
            for old in read(base/f"instructions_{split}.jsonl"):
                require(next(stream, None) == old, f"Legacy {split} changed")
        views[split] = stream
    val_ref = read(root/"cd-val-v1/instructions_val.jsonl")
    reserved_pairs, errors, totals, train = {}, Counter(), {}, []
    for part, count in COUNTS.items():
        split = "test" if part in ("positive", "negative") else part
        raw = list(indexed(index, part, count))
        tally = Counter()
        for r in filter_rows(raw, part, protected, tally):
            row = next(views[split], None)
            require(row == instruction(r, part, split), f"{part} manifest disagrees with index")
            if part == "val":
                require(next(val_ref, None) == row, "Baseline validation selection changed")
            elif part == "train":
                train.append(r)
        require(dict(tally) == summary[part] and sum(tally.values()) == count, f"{part} audit mismatch")
        totals[part] = dict(tally)
        for r in raw:
            if part != "train":
                protected.update(keys(r, part))
            if "error" in r:
                if part == "train":
                    errors[r["error"].split(":", 1)[0]] += 1
                continue
            pair = tuple(sorted(r["hashes"]))
            if part == "train":
                if pair in reserved_pairs:
                    errors["held_pair"] += 1
                    if r["label_hash"] != reserved_pairs[pair]:
                        errors["held_pair_label_disagreement"] += 1
            else:
                reserved_pairs[pair] = r["label_hash"]
    require(all(next(it, None) is None for it in [*views.values(), val_ref]), "Extra rows in manifests")
    return train, dict(counts=totals, diagnostics=dict(errors))


def stratum(row):
    """Size plus a coarse source proxy. A serial prefix is not a geographic ID."""
    tail = Path(row["name"]).stem.split("_", 1)[1]
    group = f"{len(tail)}d-{tail[:2]}" if tail.isdecimal() else tail.split("_", 1)[0]
    return (*row["size"], group)


def matched(rows, n, rng):
    """Draw 2n common positives, 2n common negatives and n matched alternatives per arm."""
    bins = defaultdict(lambda: ([], []))
    for r in rows:
        bins[stratum(r)][int(r["pixels"] > 0)].append(r)
    options = []
    for neg, pos in bins.values():
        rng.shuffle(pos)
        rng.shuffle(neg)
        options.extend(zip(neg, pos))
    require(len(options) >= n, "Insufficient within-stratum alternatives")
    switches = rng.sample(options, n)
    used = {r["index"] for pair in switches for r in pair}
    common = []
    for polarity in (True, False):
        pool = [r for r in rows if r["index"] not in used and bool(r["pixels"]) == polarity]
        require(len(pool) >= 2*n, "Insufficient joint training pool")
        common.extend(rng.sample(pool, 2*n))
    return [common + [pair[i] for pair in switches] for i in (0, 1)]


def replay(rows, units, rng):
    """One unit has 24 segmentation, 18 detection and three legacy change requests."""
    quotas = {3: 12, 16: 3, 30: 3, 32: 3, 35: 3, 22: 4, 11: 2, 12: 2, 13: 2, 14: 2,
              17: 2, 21: 2, 24: 2, 1: 3}
    by_source = defaultdict(list)
    for r in rows:
        by_source[r["dataset"]].append(r)
    fixed = []
    for source, quota in quotas.items():
        k = quota*units
        if source in (3, 22):
            groups = defaultdict(dict)
            for r in by_source[source]:
                if r.get("boxes", True):
                    groups[(r["group"], tuple(r["images"]))][r["category"]] = r
            options = [list(g.values()) for g in groups.values() if len(g) >= 2]
            for group in rng.sample(options, k//2):
                fixed.extend(rng.sample(group, 2))
        else:
            fixed.extend(rng.sample(by_source[source], k))
    return fixed


def prepare(root, dest, units, seed):
    require(units > 0, "Use at least one unit of 60 instructions")
    require(not dest.exists(), "Choose a fresh output directory")
    base = root/"blue17"
    rows, report = audit(root)
    rng = random.Random(seed)
    fixed = replay(read(base/"instructions_train.jsonl"), units, rng)
    variants = matched(rows, 3*units, rng)
    val = list(read(root/"cd-baseline-v1/instructions_val.jsonl"))
    report.update(units=units, seed=seed, arms={})
    for arm, batch in zip(ARMS, variants):
        train = fixed + [instruction(r, "train", "train", i) for i, r in enumerate(batch)]
        require(len({r["id"] for r in train}) == 60*units, "Duplicate or missing instruction")
        require(Counter(r["task"] for r in train) == dict(segment=24*units, change=18*units,
                                                          detect=18*units), "Wrong task budget")
        positive = 3*units + sum(bool(r["pixels"]) for r in batch)
        require(positive == (9 if arm == "equal" else 12)*units, "Wrong change composition")
        write(dest/arm, root/"change-index-v1", base, dict(train=train, val=val))
        check_val(dest/arm, VAL_HASH)
        report["arms"][arm] = dict(positive=positive, negative=18*units-positive,
                                   sizes=dict(Counter(r["size"][0] for r in batch)),
                                   sha256=checksum(dest/arm/"instructions_train.jsonl"))
    require(list(map(stratum, variants[0])) == list(map(stratum, variants[1])), "Unmatched sources")
    (dest/"audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--units", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if args.validation_only:
        frozen_val(args.root/"blue17", args.root/"change-index-v1", args.out)
    else:
        prepare(args.root, args.out, args.units, args.seed)
