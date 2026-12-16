"""Describe label inconsistencies on exactly repeated RGB pairs without changing the data."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.prepare_change import blank, indexed


def conflicts(records):
    groups = defaultdict(list)
    for r in records:
        if "error" in r or set(r["hashes"]) & blank(*r["size"]) or r["hashes"][0] == r["hashes"][1]:
            continue
        groups[tuple(sorted(r["hashes"]))].append(r)
    for group in groups.values():
        if len({r["label_hash"] for r in group}) > 1:
            yield group


def describe(records, mask):
    totals, overlap = Counter(), []
    for group in conflicts(records):
        kind = "different_masks" if all(r["pixels"] for r in group) else "empty_vs_positive"
        totals[kind+"_groups"] += 1
        totals[kind+"_rows"] += len(group)
        totals["opposite_order_groups"] += int(len({r["hashes"][0] for r in group}) > 1)
        if kind == "different_masks":
            arrays = [mask(r) for r in group]
            iou = min(np.count_nonzero(a & b)/np.count_nonzero(a | b) for a, b in combinations(arrays, 2))
            overlap.append(iou)
    if overlap:
        totals.update(iou_zero=overlap.count(0.), iou_ge_90=sum(v >= .9 for v in overlap))
        totals["min_pair_iou_median"] = float(np.median(overlap))
    return dict(totals)


def inspect(index, part, size):
    def load(r):
        i = r["index"]
        with Image.open(index/part/f"{i//256*256:06d}"/f"{i}_mask.png") as im:
            return np.array(im) == 255
    return describe(indexed(index, part, size), load)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("/data/change-index-v1"))
    root = parser.parse_args().index
    counts = json.loads((root/"complete.json").read_text())
    print(json.dumps({k: inspect(root, k, counts[k]) for k in ("val", "train")}, indent=2))
