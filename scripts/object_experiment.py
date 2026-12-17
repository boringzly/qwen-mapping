"""Two matched 4B continuations, plus before/after checks on identical new instructions."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from scripts.adaptive_experiment import ROOT as PREVIOUS, arguments as base_args
from scripts.native_experiment import check_spatial
from scripts.night import (EVAL, PHASES, atomic, check_val, check_weights, checksum, evaluate,
                           parse, read, require, train_run)
from scripts.object_data import MASKS, NAMES, ROOT as DATA, TRAIN, VAL, replay
from scripts.scene_experiment import scene_eval

ROOT = Path("runs/objects-v1")
PARENT = PREVIOUS/"adaptive"
INIT = "e71a628447f58a53b528a1529f71a1b148e313bf480ee69fb4199fd862b7e11f"
ARMS = ("fixed", "mixed")
MASK_ARMS = {"contour": "--contour-refine", "align": "--temporal-align"}
PROBES = {"new768": (768, False), "new512": (512, False), "wording": (768, True)}
DIGEST = "f0d8655250a2c6f43288a77d86f2001de8a9ca16c65ce20fd52364d0f7060c3a"
VALID = "34a7930388a5379f6c6b5c68c87ff0085154185ca9a54c0918b202d5f3dfe257"
PAIRS, UNITS = 826, 12536

def arguments(name, resume=None):
    require(name in (*ARMS, *MASK_ARMS), "Unknown arm")
    args = base_args("adaptive", resume)
    if not resume:
        args[args.index("--init-from")+1] = str(PARENT/"final")
    args[args.index("--out")+1] = str(ROOT/name)
    args[args.index("--data")+1] = str(DATA)
    if name == "mixed":
        args.extend(("--train-sizes", "512", "640", "768"))
    if name in MASK_ARMS:
        args.append(MASK_ARMS[name])
    return args


def check_plan():
    require(checksum(PARENT/"final/rs.safetensors") == INIT == parse(PARENT/"checked.json")["sha256"],
            "Wrong initialization")
    require(checksum(DATA/TRAIN) == DIGEST and checksum(DATA/VAL) == VALID, "Data drift")
    for dataset, digest, _ in EVAL.values():
        check_val(dataset, digest)


def verify():
    from PIL import Image
    from qwen_rs.data import datasets
    check_plan()
    train, val, _ = datasets(DATA, 768, True)
    prior = replay(DATA)
    require(len(prior) == 7200 and [v[0] for v in train.items[:len(prior)]] == prior, "Replay drift")
    require(len(val) == 1000 and len(train) == PAIRS+UNITS, "Wrong data budget")
    pool = {r["image"]: r for r in parse(DATA/"decoded.json") if "error" not in r}
    used = set()
    for split, items in (("train", train.items[len(prior):]), ("val", val.items)):
        counts = Counter()
        for row, *_ in items:
            image = row["images"][0]
            meta = pool[image]
            require(meta["split"] == split and row["size"] == meta["size"], "Image in wrong partition")
            if image in used:
                require(split == "train" and meta["name"] == "灯杆" and row["query"] == "井盖"
                        and meta["second"] == row["boxes"], "Unexpected repeated image")
                continue
            counts[meta["name"]] += 1
            used.add(image)
            pairs = [(image, meta["sha256"])]
            if "mask" in row:
                pairs.append((row["mask"], meta["label_sha256"]))
            else:
                require(row["boxes"] == meta["boxes"], "Target drift")
            for path, digest in pairs:
                with Image.open(DATA/path) as im:
                    require(hashlib.sha256(im.tobytes()).hexdigest() == digest, "Image or mask changed")
        require(counts == {k: (600 if split == "train" else 100) for k in NAMES.values()}, "Source quota")
    require(train.pair_queries(42, 4) == PAIRS and len(train) == UNITS, "Pair budget")
    train.train_sizes([512, 640, 768], 42)
    print("verified", DIGEST, VALID, Counter(train.global_side(train.items[u[0]][0]) for u in train.units))


def train(name):
    import torch
    torch.set_num_threads(2)
    check_plan()
    folder = ROOT/name
    train_run(folder, DIGEST, lambda resume: arguments(name, resume), init_hash=INIT)
    final_check(name, PAIRS, UNITS)


def final_check(name, pairs, units):
    import torch
    folder = ROOT/name
    info = check_weights("equal", folder=folder, native=True, pairs=pairs, units=units)
    config = parse(folder/"final/rs.json")
    require(config.get("train_sizes", []) == ([512, 640, 768] if name == "mixed" else []), "Wrong scales")
    require(config["tuning"]["adaptive_fusion"] and config["tuning"]["small_head"], "Wrong model architecture")
    extra = 0
    for arm, flag in MASK_ARMS.items():
        key = flag[2:].replace("-", "_")
        require(config["tuning"].get(key, False) == (name == arm), "Incorrect mask branch")
        if name == arm:
            from safetensors.torch import load_file
            from qwen_rs.native import ContourRefine, TemporalAlign
            module = ContourRefine() if arm == "contour" else TemporalAlign()
            extra = sum(p.numel() for p in module.parameters())
            state = load_file(str(folder/"final/rs.safetensors"))
            require(bool(torch.count_nonzero(state[key+".delta.weight"])), "Inactive mask branch")
    require(info["parameters"] == 52269550 + extra, "Wrong parameter count")
    atomic(folder/"checked.json", json.dumps(info))
    print(name, info, flush=True)


def score_check(report, probe, digest):
    side, alternate = PROBES[probe]
    require(report["manifest"] == VALID and report["sha256"] == digest and report["global_side"] == side
            and report["alternate"] == alternate and report["threshold"] == .3 and report["split"] == "val"
            and report["distinct_prompts"] == 10 and not report["smoke"], "Probe drift")
    expected = {("segment" if k in MASKS else "detect")+"/default/new-"+k for k in NAMES.values()}
    require(set(report["by_source"]) == expected, "Different category population")
    gold = {}
    for key, row in report["by_source"].items():
        require(row["n"] == 100, "Expected 100 images per category")
        gold[key] = (row["empty"], row["tp"]+row["fn"], row.get("empty_pixels"))
    for key, total in report["metrics"].items():
        rows = [v for k, v in report["by_source"].items() if k.startswith(key+"/")]
        for field in ("tp", "fp", "fn", "routed", "n", "empty", "empty_errors"):
            require(total[field] == sum(r[field] for r in rows), "Source counts disagree")
        for r in [*rows, total]:
            mult = 2 if key.startswith("detect") else 1
            expected = mult*r["tp"]/max(1, mult*r["tp"]+r["fp"]+r["fn"])
            require(math.isclose(expected, r["f1_at_50" if mult == 2 else "foreground_iou"]), "Metric drift")
    require(sum(r["n"] for r in report["metrics"].values()) == 1000, "Incomplete validation")
    return gold


def novel(name):
    import torch
    from qwen_rs.data import Instructions
    from qwen_rs.runtime import evaluate as score, open_checkpoint
    check_plan()
    source = PARENT if name == "before" else ROOT/name
    sha = checksum(source/"final/rs.safetensors")
    require(sha == parse(source/"checked.json")["sha256"], "Unverified model")
    torch.set_num_threads(2)
    model = None
    truth = None
    device = torch.device("cuda")
    for probe, (side, alternate) in PROBES.items():
        dest = ROOT/name/probe
        dest.mkdir(parents=True, exist_ok=True)
        print(name, probe, flush=True)
        if not (dest/"result.json").exists():
            if model is None:
                model, meta = open_checkpoint(source/"final", device)
                require(not meta["smoke"] and meta["tuning"]["native_fusion"] and meta["size"] == 768, "Wrong model")
            data = Instructions(DATA, "val", side, True)
            def samples():
                for i, (row, task, *_) in enumerate(data.items):
                    sample = data[i]
                    if alternate:
                        template = "找出影像里所有的{}并逐一画框。" if task == "detect" else "哪些像素属于{}？请给出掩膜。"
                        sample["prompt"] = template.format(row["query"])
                    yield sample
            result = score(model, samples(), device, .3, diagnostics=True)
            result.update(threshold=.3, smoke=False, sha256=sha, manifest=VALID, global_side=side, split="val",
                          alternate=alternate)
            atomic(dest/"result.json", json.dumps(result, ensure_ascii=False, indent=2))
        result = parse(dest/"result.json")
        gold = score_check(result, probe, sha)
        require(truth is None or truth == gold, "Different targets")
        truth = gold
        atomic(dest/"checked.json", json.dumps(dict(manifest=VALID, result=checksum(dest/"result.json"))))
        print(name, probe, "verified", result["metrics"], flush=True)


def run(name, phase):
    require(name in ARMS or (name, phase) == ("before", "new"), "Invalid stage")
    if phase == "train":
        train(name)
    else:
        retain(name, phase)


def retain(name, phase):
    if phase == "new":
        novel(name)
    elif phase == "scenes":
        scene_eval(name, run_root=ROOT)
    elif phase in PHASES:
        evaluate(name, phase, root=ROOT, diagnostics=True)
        if phase == "legacy":
            check_spatial(parse(ROOT/name/phase/"result.json"))
    elif phase == "queries":
        folder = ROOT/name
        if not (folder/"query-check.json").exists():
            subprocess.run([sys.executable, "scripts/check_queries.py", "--run", str(folder)],
                           check=True, timeout=1800)
        q = parse(folder/"query-check.json")["sources"]
        require(q["segment/3"]["pairs"] == 400 and q["detect/22"]["pairs"] == 176, "Pair count drift")
    else:
        raise ValueError(phase)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=(*ARMS, "before", "verify"))
    parser.add_argument("phase", nargs="?", choices=("train", "new", "scenes", *PHASES, "queries"))
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.name == "verify":
        verify()
    else:
        import torch
        require(torch.cuda.device_count() == 1 and torch.cuda.is_available(), "Need one visible GPU")
        run(args.name, args.phase)
