"""Matched registration stress and small-foreground segmentation probes. No test or training images."""
from collections import Counter, defaultdict
import hashlib
import json
import random
import sys

import numpy as np
from PIL import Image
import torch

from qwen_rs.data import Instructions
from qwen_rs.runtime import evaluate, open_checkpoint
from scripts.night import EVAL, atomic, check_val, checksum, parse, read, require
from scripts.object_experiment import DATA, MASK_ARMS, PARENT, ROOT, VALID, check_plan
from scripts.land_experiment import LAND, TRIALS, VALID as LAND_VALID
from scripts.scene_experiment import DATA as SCENES, HASHES

ARMS = ("fixed", *TRIALS)
SHIFTS = ((4, 0), (-4, 0), (0, 4), (0, -4))


def move(rgb, dx, dy):
    """Translate without wraparound. Borders are excluded in every condition."""
    h, w = rgb.shape[-2:]
    n = max(abs(dx), abs(dy))
    padded = np.pad(rgb.permute(1, 2, 0).numpy(), ((n, n), (n, n), (0, 0)), mode="edge")
    out = padded[n-dy:n-dy+h, n-dx:n-dx+w]
    return torch.from_numpy(out.copy()).permute(2, 0, 1)


def transform(s, source, shift, same):
    a, b = s["native"]
    peer = a if same else b
    if any(shift):
        peer = move(peer, *shift)
    thumb = Image.fromarray(peer.permute(1, 2, 0).numpy()).resize(
        s["images"].shape[-2:][::-1], Image.Resampling.BICUBIC)
    query = torch.from_numpy(np.array(thumb)).permute(2, 0, 1).float()/127.5 - 1
    target = s["target"].clone()
    if same:
        target[target >= 0] = 0
    target[..., :8, :] = target[..., -8:, :] = -1
    target[..., :, :8] = target[..., :, -8:] = -1
    return dict(s, source=source, native=torch.stack([a, peer]),
                images=torch.stack([s["images"][0], query]), target=target)


def selection(rows):
    # Read only label counts and IDs. No prior prediction enters the sample decision.
    pools = defaultdict(list)
    for i, row in enumerate(rows):
        n = row["positive"]
        band = "empty" if not n else "minor" if n*100 <= row["pixels"] else "large"
        pools[band].append((i, row["id"]))
    rng = random.Random(42)
    return [(band, *pair) for band, count in (("empty", 128), ("minor", 128), ("large", 64))
            for pair in rng.sample(pools[band], count)]


def ordered_labels(items, rows):
    # Runtime reports are sorted lexicographically by ID, manifests retain acquisition order.
    records = {r["id"]: r for r in rows}
    keys = [r["id"] for r, *_ in items]
    require(len(keys) == len(set(keys)) == len(records) == len(rows) and set(keys) == records.keys(),
            "Different change sample IDs")
    return [records[k] for k in keys]


def samples(ids):
    check_val(EVAL["change"][0], EVAL["change"][1])
    data = Instructions(EVAL["change"][0], "val", 768, True)
    previous = ordered_labels(data.items, list(read(PARENT/"change/review.jsonl")))
    require(len(previous) == len(data) == 22248, "Incomplete change reference")
    for j, (band, i, ident) in enumerate(selection(previous)):
        s = data[i]
        require(ident == s["id"] and previous[i]["positive"] == int((s["target"] > 0).sum()),
                "Label or order drift")
        delta = SHIFTS[j % len(SHIFTS)]
        ids.append((band, ident, delta))
        yield transform(s, band, (0, 0), False)
        yield transform(s, band+"-shift", delta, False)
        if band == "empty":
            yield transform(s, "identical", (0, 0), True)
            yield transform(s, "identical-shift", delta, True)
    check_val(SCENES/"half", HASHES["val"])
    check_val(LAND/"diverse", LAND_VALID)
    for name, folder in (("scenes", SCENES/"half"), ("supplement", DATA), ("broad", LAND/"diverse")):
        dataset = Instructions(folder, "val", 768, True)
        for i, (row, task, *_) in enumerate(dataset.items):
            if task != "segment":
                continue
            sample = dataset[i]
            mask = sample["target"]
            fg = int((mask > 0).sum())
            if 0 < 100*fg <= int((mask >= 0).sum()):
                ids.append((name, row["id"], fg))
                yield dict(sample, source=name)


def check_routes(result):
    """Score misrouted segment requests as empty masks. Verify the failed prompt frequencies."""
    src = result["by_source"]
    seg = result["metrics"]["segment/default"]
    rows = [v for k, v in src.items() if k.startswith("segment/default/")]
    require(seg["n"] == 568 and seg["empty"] == 0, "Small foreground cohort changed")
    for field in ("n", "tp", "fp", "fn", "routed"):
        require(sum(v[field] for v in rows) == seg[field], "Small foreground totals disagree")
    require(all(v["n"] == v["routed"] for k, v in src.items() if k.startswith("change/")),
            "Inspect change routing before using stress scores")
    errors = result["route_errors"]
    require(all(r["expected"] == "segment" and r["predicted"] != "segment" for r in errors),
            "Unexpected task error")
    confusion = result["true_by_predicted"]["segment"]
    require(sum(confusion.values()) == seg["n"] and confusion["segment"] == seg["routed"],
            "Segment routing matrix disagrees")
    counts = result["segment_prompts"]
    wrong = {r["prompt"] for r in errors}
    require(len(wrong) == len(errors) and wrong <= set(counts) and sum(counts.values()) == seg["n"] and
            sum(counts[p] for p in wrong) == seg["n"]-seg["routed"], "Misrouted prompt counts changed")


def check(result, sha):
    require(result["weight"] == sha and result["manifest"] == VALID and result["broad"] == LAND_VALID and result["side"] == 768
            and result["threshold"] == .3 and result["margin"] == 8, "Stress protocol changed")
    src = result["by_source"]
    require(result["metrics"]["change/default"]["n"] == 896, "Change stress incomplete")
    for band in ("minor", "large", "empty", "identical"):
        a, b = (src["change/default/"+band+k] for k in ("", "-shift"))
        require(a["n"] == b["n"] == (64 if band == "large" else 128)
                and a["tp"]+a["fn"] == b["tp"]+b["fn"], "Matched observations changed")
    require(src["change/default/identical"]["empty"] == 128, "Synthetic negatives changed")
    check_routes(result)
    return {k: (v["n"], v["tp"]+v["fn"], v["empty"]) for k, v in src.items()}


def run(name):
    require(name in ARMS and torch.cuda.device_count() == 1, "Expected one selected GPU")
    torch.set_num_threads(2)
    check_plan()
    folder = ROOT/name
    sha = checksum(folder/"final/rs.safetensors")
    require(sha == parse(folder/"checked.json")["sha256"], "Unverified weights")
    path = folder/"stress.json"
    if not path.exists():
        device = torch.device("cuda")
        model, config = open_checkpoint(folder/"final", device)
        require(config["size"] == 768 and not config["smoke"], "Not a 768 model")
        ids = []
        frequencies = Counter()
        def stream():
            for sample in samples(ids):
                if sample["task"] == "segment":
                    frequencies[sample["prompt"]] += 1
                yield sample
        report = evaluate(model, stream(), device, .3, diagnostics=True)
        report["segment_prompts"] = frequencies
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        report.update(weight=sha, selection=digest, manifest=VALID, broad=LAND_VALID, threshold=.3, side=768, margin=8)
        atomic(path, json.dumps(report, indent=2))
    report = parse(path)
    print(name, check(report, sha), flush=True)
    atomic(folder/"stress.checked.json", json.dumps(dict(sha256=checksum(path))))


if __name__ == "__main__":
    run(sys.argv[1])
