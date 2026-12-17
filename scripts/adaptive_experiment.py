"""Matched training and validation from the previous half checkpoint."""
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from scripts.adaptive_data import ROOT as DATA, TRAIN, TILES_HASH, location
from scripts.native_experiment import arguments as previous_args, check_spatial
from scripts.night import (EVAL, PHASES, atomic, check_val, check_weights, checksum, evaluate, parse,
                           read, require, train_run)
from scripts.scene_experiment import DATA as SCENES, HASHES, ROOT as PRIOR, scene_eval

ROOT = Path("runs/adaptive-v1")
ARMS = ("replay", "adaptive")
PARENT = PRIOR/"half/final"
PARENT_HASH = "05f0a0671dd0bbea0da0246ec6725343363199e0c8c96f195b32efcd18eb1124"
DIGEST = "8439edd6867bfc343616abc5712192176b9b5eb5c27bc85cc9479eac739d9511"
WINDOWS = "5f3038ab0de82523b825eeb14b5fa9804d12acfe608c40e45df134723bb4ebc3"
PAIRS, UNITS = 3820, 12980


def arguments(name, resume=None):
    require(name in ARMS, "Unknown arm")
    args = previous_args("native", resume)
    if not resume:
        args[args.index("--init-from")+1] = str(PARENT)
    args[args.index("--out")+1] = str(ROOT/name)
    args[args.index("--data")+1] = str(DATA)
    if name == "adaptive":
        args.extend(("--adaptive-fusion", "--small-head"))
    return args


def checks():
    require(checksum(PARENT/"rs.safetensors") == PARENT_HASH, "Wrong parent")
    require(checksum(DATA/TRAIN) == DIGEST and checksum(DATA/"windows.json") == WINDOWS, "Training drift")
    check_val(DATA, HASHES["val"])
    for dataset, digest, _ in EVAL.values():
        check_val(dataset, digest)


def verify():
    from PIL import Image
    from qwen_rs.data import datasets
    checks()
    require(checksum(SCENES/"tiles.json") == TILES_HASH, "Scene split drift")
    old = parse(SCENES/"tiles.json")["tiles"]
    more = parse(DATA/"windows.json")
    require(len(more) == 3000, "Expected 3000 new tiles")
    all_tiles = old["train"] + old["val"] + more
    require(len(all_tiles) == len({location(t) for t in all_tiles}) == len({t["sha256"] for t in all_tiles}),
            "Duplicate tile")
    require(not ({t["group"] for t in old["train"]+more} & {t["group"] for t in old["val"]}),
            "Held-out scene leaked")
    for root, rows in ((DATA, more), (SCENES, old["train"]+old["val"])):
        for row in rows:
            for key, digest in (("image", "sha256"), ("mask", "label_sha256")):
                with Image.open(root/row[key]) as im:
                    require(hashlib.sha256(im.tobytes()).hexdigest() == row[digest], "Tile corrupted")
    train, val, _ = datasets(DATA, 768, True)
    require(len(train) == 16800 and len(val) == 800, "Wrong split size")
    require(Counter(item[1] for item in train.items) == dict(segment=9600, detect=3600, change=3600),
            "Unexpected task mix")
    for dataset in (train, val):
        for row, *_ in dataset.items:
            for path in [*row["images"], *([row["mask"]] if "mask" in row else [])]:
                require((DATA/path).is_file(), "Missing asset")
                if dataset is val:
                    require((DATA/path).resolve() == (SCENES/path).resolve(), "Validation file changed")
    require(train.pair_queries(42, 4) == PAIRS and len(train) == UNITS, "Unexpected training budget")
    print("verified", DIGEST, PAIRS, UNITS, flush=True)


def run(name):
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    require(torch.cuda.device_count() == 1, "One visible device per lane required")
    checks()
    folder = ROOT/name
    def mark(phase):
        print(name, phase, flush=True)
        atomic(ROOT/f"{name}.state", phase+"\n")
    mark("train")
    train_run(folder, DIGEST, lambda resume: arguments(name, resume), init_hash=PARENT_HASH)
    info = check_weights("equal", folder=folder, native=True, pairs=PAIRS, units=UNITS)
    config = parse(folder/"final/rs.json")
    require(config["native_lr"] == .0005 and config["focus_weight"] == 0., "Wrong optimizer")
    for key in ("adaptive_fusion", "small_head"):
        require(config["tuning"][key] == (name == "adaptive"), "Wrong model")
    if name == "adaptive":
        tensors = load_file(str(folder/"final/rs.safetensors"))
        for key in ("adaptive_fusion.instruction.3", "small_head.refine.2",
                    *("adaptive_fusion.spatial."+t for t in ("segment", "change", "detect"))):
            require(bool(torch.count_nonzero(tensors[key+".weight"])), "Untrained "+key)
        del tensors
    atomic(folder/"checked.json", json.dumps(info))
    print(info, flush=True)
    mark("scenes")
    scene_eval(name, run_root=ROOT)
    gc.collect()
    torch.cuda.empty_cache()
    for phase in PHASES:
        mark(phase)
        evaluate(name, phase, root=ROOT, diagnostics=True)
        if phase == "legacy":
            check_spatial(parse(folder/phase/"result.json"))
    mark("queries")
    if not (folder/"query-check.json").exists():
        subprocess.run([sys.executable, "scripts/check_queries.py", "--run", str(folder)],
                       check=True, timeout=1800)
    sources = parse(folder/"query-check.json")["sources"]
    require(sources["segment/3"]["pairs"] == 400 and sources["detect/22"]["pairs"] == 176,
            "Same-image counts changed")
    mark("complete")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=("verify", *ARMS))
    name = cli.parse_args().name
    ROOT.mkdir(exist_ok=True, parents=True)
    verify() if name == "verify" else run(name)
