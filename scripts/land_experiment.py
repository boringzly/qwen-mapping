"""Matched broad-category supervision on top of the fixed 768 ten-source continuation."""
import argparse
import json

import numpy as np
from PIL import Image

from scripts.land_data import ROOT as LAND, KEYS, CATEGORIES, TRAIN, VAL
from scripts.land_manifest import check_tiles, requests, shared
from scripts.night import PHASES, atomic, checksum, check_val, parse, require, train_run
from scripts.object_experiment import (ROOT, MASK_ARMS, arguments as prior_arguments, check_plan, final_check, retain,
                                       INIT, DIGEST)

CONTROLS = ("repeat", "diverse")
TRIALS = (*CONTROLS, *MASK_ARMS)
PARENT = ROOT/"fixed"
DIGESTS = dict(repeat="a1b19307f8aaf9cfe8b727da3a52614cc2cd455a159cf2965137154a4f49e6b2",
               diverse="8d83d08b823071bc7daa61fe81383de678b2d7722ec93cb9d521bc77882c8e58")
VALID = "3e1cc8d0224786049b6986eacc320d994b76f087de7de2b1ddbc28990087e535"
SOURCE = "78dc274b90519233a4e91cce79527a0e96688c8e98d821e59c0c7e86ddc2c081"
SUPPORT = "1c7d7e8bdada8615be1d200aded133323f6a2589efadb3cdc083a66c71847461"
PAIRS, UNITS = 3532, 11068


def cohort(name):
    return "repeat" if name == "repeat" else "diverse"


def arguments(name, resume=None):
    require(name in TRIALS, "Invalid experiment")
    args = prior_arguments(name if name in MASK_ARMS else "fixed", resume)
    if not resume:
        args[args.index("--init-from")+1] = str(PARENT/"final")
    args[args.index("--data")+1] = str(LAND/cohort(name))
    args[args.index("--out")+1] = str(ROOT/name)
    return args


def plan(name):
    if name == "fixed":
        return dict(args=prior_arguments(name), init=INIT, train=DIGEST)
    return dict(args=arguments(name), init=parse(PARENT/"checked.json")["sha256"], train=DIGESTS[cohort(name)])


def verify_data():
    from qwen_rs.data import datasets
    require(checksum(LAND/"land.json") == SOURCE, "Land source drift")
    require(checksum(LAND/"support.json") == SUPPORT, "Land support drift")
    data = parse(LAND/"land.json")
    check_tiles(data)
    for arm in CONTROLS:
        folder = LAND/arm
        require(checksum(folder/TRAIN) == DIGESTS[arm], "Wrong training data")
        check_val(folder, VALID)
        train, val, _ = datasets(folder, 768, True)
        expected = shared(folder) + requests(data["train"], arm == "repeat")
        require(len(train) == len(expected) == 14600 and len(val) == 100*len(KEYS), "Bad cohort size")
        require([r for r, *_ in train.items] == expected, "Instruction mismatch")
        require(train.pair_queries(42, 4) == PAIRS and len(train) == UNITS, "Pair count changed")
    print("Land manifests and native tiles verified", flush=True)


def verify_parent():
    check_plan()
    require(parse(ROOT/"fixed.plan.json") == plan("fixed"), "Wrong fixed parent")
    require(checksum(PARENT/"final/rs.safetensors") == parse(PARENT/"checked.json")["sha256"], "Parent drift")


def train(name):
    import torch
    torch.set_num_threads(2)
    verify_parent()
    info = plan(name)
    require(checksum(LAND/cohort(name)/TRAIN) == info["train"], "Training set drift")
    check_val(LAND/cohort(name), VALID)
    train_run(ROOT/name, info["train"], lambda resume: arguments(name, resume), init_hash=info["init"])
    final_check(name, PAIRS, UNITS)


class Overlap:
    """Which annotated surfaces account for extra foreground? No label is a model input."""
    def __init__(self, dataset):
        self.rows = {r["id"]: (r["foreground"], dataset.root/r["mask"]) for r, *_ in dataset.items}
        self.hits = np.zeros((len(KEYS), len(KEYS)+1), dtype=np.int64)

    def __call__(self, sample, mask):
        code, path = self.rows[sample["id"]]
        with Image.open(path) as raw:
            labels = np.asarray(raw)
        selected = labels[mask.numpy().astype(bool)]
        require(not len(selected) or selected.max() <= len(KEYS), "Invalid or ignored pixel counted")
        self.hits[code-1] += np.bincount(selected, minlength=len(KEYS)+1)


def check_broad(result, sha, variant):
    require(result["manifest"] == VALID and result["weight"] == sha and result["variant"] == variant
            and result["side"] == 768 and result["threshold"] == .3, "Invalid broad-category protocol")
    total = result["metrics"]["segment/default"]
    require(total["n"] == 100*len(KEYS) and total["empty"] == 20*len(KEYS) and result["distinct_prompts"] == len(KEYS),
            "Wrong validation")
    truth = {}
    for field in ("tp", "fp", "fn", "n", "empty", "routed", "empty_fp", "empty_pixels"):
        require(total[field] == sum(v.get(field, 0) for v in result["by_source"].values()), "Group count drift")
    for key, r in result["by_source"].items():
        truth[key] = (r["n"], r["tp"]+r["fn"], r["empty"], r.get("empty_pixels", 0))
    overlap = np.asarray(result["overlap"])
    require(overlap.shape == (len(KEYS), len(KEYS)+1) and (overlap >= 0).all(), "Invalid overlap counts")
    for c in KEYS:
        rows = [v for k, v in truth.items() if k.startswith(f"segment/default/{c}@")]
        require(sum(r[0] for r in rows) == 100 and sum(r[2] for r in rows) == 20, "Class counts changed")
        stats = [v for k, v in result["by_source"].items() if k.startswith(f"segment/default/{c}@")]
        require(overlap[c-1, c] == sum(v["tp"] for v in stats) and
                overlap[c-1].sum() == sum(v["tp"]+v["fp"] for v in stats), "Overlap counts disagree")
    return truth


def broad(name):
    import torch
    from qwen_rs.data import Instructions
    from qwen_rs.runtime import open_checkpoint, evaluate
    device = torch.device("cuda")
    torch.set_num_threads(2)
    folder = ROOT/name
    sha = checksum(folder/"final/rs.safetensors")
    require(sha == parse(folder/"checked.json")["sha256"], "Unverified study model")
    check_val(LAND/"diverse", VALID)
    ds = Instructions(LAND/"diverse", "val", 768, native=True)
    order = {g: i for i, g in enumerate(sorted({r["group"] for r, *_ in ds.items}))}
    model = None
    truth = None
    for variant in ("broad", "reword"):
        dest = folder/variant
        dest.mkdir(exist_ok=True)
        if not (dest/"result.json").exists():
            if model is None:
                model, meta = open_checkpoint(folder/"final", device)
                require(not meta["smoke"] and meta["size"] == 768 and meta["tuning"]["native_fusion"], "Wrong model")
            def samples():
                for i, (row, *_) in enumerate(ds.items):
                    sample = ds[i]
                    # Source/group is consumed only by the metrics code after prediction.
                    sample["source"] = str(row["foreground"])+"@"+str(order[row["group"]])
                    if variant == "reword":
                        sample["prompt"] = f'把属于{row["query"]}的像素标出来。'
                    yield sample
            observer = Overlap(ds)
            result = evaluate(model, samples(), device, .3, diagnostics=True, segment_observer=observer)
            result.update(manifest=VALID, weight=sha, side=768, threshold=.3, variant=variant,
                          overlap=observer.hits.tolist())
            atomic(dest/"result.json", json.dumps(result, ensure_ascii=False, indent=2))
        result = parse(dest/"result.json")
        counts = check_broad(result, sha, variant)
        require(truth is None or counts == truth, "Wording changed labels")
        truth = counts
        atomic(dest/"checked.json", json.dumps(dict(manifest=VALID, result=checksum(dest/"result.json"))))
        print(name, variant, result["metrics"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=("fixed", *TRIALS, "verify"))
    cli.add_argument("phase", nargs="?", choices=("train", "broad", "new", "scenes", "queries", *PHASES))
    a = cli.parse_args()
    if a.name == "verify":
        verify_parent()
        verify_data()
    else:
        import torch
        require(torch.cuda.device_count() == 1 and torch.cuda.is_available(), "One visible GPU required")
        if a.phase == "broad":
            broad(a.name)
        elif a.phase == "train":
            train(a.name)
        else:
            require(a.name in TRIALS, "Not a land study arm")
            retain(a.name, a.phase)
