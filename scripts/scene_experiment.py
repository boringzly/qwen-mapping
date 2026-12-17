"""Keep non-segmentation queries and the optimizer schedule fixed as scene data changes."""
import argparse
import gc
import hashlib
import json
from collections import Counter
from pathlib import Path
import subprocess
import sys

from scripts.native_experiment import (ROOT as VISUAL, PREVIOUS, MANIFEST, POOL, EVAL,
                                       arguments as visual_args, check_spatial)
from scripts.night import (BASE, BASE_HASH, PHASES, atomic, check_val, check_weights, checksum, evaluate,
                           parse, read, require, train_run)
from scripts.scene_index import ROOT as DATA, lookup


ROOT = Path("runs/seg-scenes-v1")
ARMS = ("half", "fresh")
BASELINES = ("equal", "deep", "native", "focus")
FOLDERS = {name: (PREVIOUS if name in ("equal", "deep") else VISUAL if name in BASELINES else ROOT)/name
           for name in (*BASELINES, *ARMS)}
HASHES = dict(half="c434037a9af205ee46afb43d0660545ed85aaba5b1704d4b28d5814154db8299",
              fresh="795a45b6000249adda29613643a78dbf8ba3ad5f7e6353493931896bc1ec6a56",
              val="18fe71d3117b0dd87ca346a6cedec5973d4a74e46ddadac270d5aa53262bcfba")


def arguments(name, resume=None):
    args = visual_args("native", resume)
    args[args.index("--data")+1] = str(DATA/name)
    args[args.index("--out")+1] = str(ROOT/name)
    return args


def verify():
    from PIL import Image
    from qwen_rs.data import datasets
    require(checksum(POOL/"equal/instructions_train.jsonl") == MANIFEST, "Changed baseline")
    require(parse(DATA/"audit.json")["index"]["rule"] == hashlib.sha256(lookup().tobytes()).hexdigest(),
            "Conversion rule changed")
    old = list(read(POOL/"equal/instructions_train.jsonl"))
    check = parse(DATA/"tiles.json")["tiles"]
    seen, groups = set(), set()
    for split, expected in (("train", 600), ("val", 400)):
        require(len(check[split]) == expected, "Tile count mismatch")
        for row in check[split]:
            require(row["sha256"] not in seen, "Repeated tile")
            seen.add(row["sha256"])
            if split == "train":
                groups.add(row["group"])
            else:
                require(row["group"] not in groups, "Shared scene group")
            for key, digest in (("image", "sha256"), ("mask", "label_sha256")):
                with Image.open(DATA/row[key]) as im:
                    require(hashlib.sha256(im.tobytes()).hexdigest() == row[digest], "Tile corrupted")
    for name, count in zip(ARMS, (600, 1200)):
        require(checksum(DATA/name/"instructions_train.jsonl") == HASHES[name], "Train manifest mismatch")
        check_val(DATA/name, HASHES["val"])
        train, val, _ = datasets(DATA/name, 768, True)
        require(len(train) == len(old) == 6000 and len(val) == 800, "Split size mismatch")
        diff = [r for i, (r, *_) in enumerate(train.items) if r != old[i]]
        require(len(diff) == count and all(r["dataset"] == 3 and r["task"] == "segment" for r in diff),
                "Only dataset 3 should change")
        require(all(r == old[i] for i, (r, *_) in enumerate(train.items) if old[i]["dataset"] != 3),
                "Replay order changed")
        require(train.pair_queries(42, 4) == 800 and len(train) == 5200, "Budget mismatch")
        print(name, "verified", len(diff), "substitutions", flush=True)


def scene_eval(name, *, run_root=None):
    import torch
    from qwen_rs.data import Instructions
    from qwen_rs.runtime import evaluate as score, open_checkpoint
    folder = FOLDERS[name] if run_root is None else run_root/name
    dest = (run_root or ROOT)/name/"scenes"
    check_val(DATA/"half", HASHES["val"])
    model_hash = checksum(folder/"final/rs.safetensors")
    require(model_hash == parse(folder/"checked.json")["sha256"], "Unverified weights")
    if not (dest/"result.json").is_file():
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.53)
        device = torch.device("cuda")
        model, meta = open_checkpoint(folder/"final", device)
        dataset = Instructions(DATA/"half", "val", 768, meta["tuning"].get("native_fusion", False))
        require(meta["size"] == 768 and not meta["smoke"] and len(dataset) == 800, "Invalid scene protocol")
        def samples():
            for i, (item, *_) in enumerate(dataset.items):
                sample = dataset[i]
                # Only the metrics accumulator sees the class index.
                sample["source"] = str(item["foreground"])
                yield sample
        report = score(model, samples(), device, .3, diagnostics=True)
        report.update(split="val", threshold=.3, manifest=HASHES["val"], sha256=model_hash)
        dest.mkdir(parents=True, exist_ok=True)
        atomic(dest/"result.json", json.dumps(report, ensure_ascii=False, indent=2))
    report = parse(dest/"result.json")
    total = report["metrics"]["segment/default"]
    require(report["manifest"] == HASHES["val"] and report["sha256"] == model_hash
            and total["n"] == 800 and report["threshold"] == .3, "Incorrect evaluation")
    expected = Counter(str(r["foreground"]) for r in read(DATA/"half/instructions_val.jsonl"))
    require({k.split("/")[-1]: v["n"] for k, v in report["by_source"].items()} == expected,
            "Different category counts")
    for field in ("n", "routed", "tp", "fp", "fn"):
        require(sum(v[field] for v in report["by_source"].values()) == total[field], "Scene totals changed")
    atomic(dest/"checked.json", json.dumps({"sha256": checksum(dest/"result.json")}))
    print(name, total, report["spatial_diagnostics"]["segment/default"], flush=True)


def run(name):
    folder = ROOT/name
    def mark(phase):
        print(name, phase, flush=True)
        atomic(ROOT/f"{name}.state", phase+"\n")
    if name in ARMS:
        import torch
        torch.set_num_threads(2)
        require(torch.cuda.device_count() == 1, "One dedicated GPU required")
        require(checksum(BASE/"final/rs.safetensors") == BASE_HASH, "Wrong parent")
        require(checksum(DATA/name/"instructions_train.jsonl") == HASHES[name], "Wrong training digest")
        check_val(DATA/name, HASHES["val"])
        mark("train")
        train_run(folder, HASHES[name], lambda resume: arguments(name, resume))
        info = check_weights("equal", folder=folder, native=True)
        config = parse(folder/"final/rs.json")
        require(config["native_lr"] == .0005 and config["focus_weight"] == 0., "Wrong optimizer settings")
        atomic(folder/"checked.json", json.dumps(info))
        print(info, flush=True)
    mark("scenes")
    scene_eval(name)
    if name in ARMS:
        # Release this process's model allocations before the CLI evaluation subprocess.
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
        require(parse(folder/"query-check.json")["sources"]["segment/3"]["pairs"] == 400,
                "Same-image sample count changed")
    mark("complete")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=("verify", *FOLDERS))
    args = cli.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    verify() if args.name == "verify" else run(args.name)
