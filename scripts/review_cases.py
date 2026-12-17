"""Private, deterministic visual audit sample. Selection never depends on prediction scores."""
import argparse
import base64
from collections import Counter, defaultdict
import gc
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import tarfile

import numpy as np
from PIL import Image
import torch
from torchvision.ops import box_iou

from qwen_rs.data import Instructions, model_inputs
from qwen_rs.model import decode
from qwen_rs.runtime import matches, open_checkpoint
from scripts.adaptive_data import small
from scripts.adaptive_experiment import DATA, ROOT, SCENES, checks
from scripts.night import EVAL, atomic, checksum, parse, require
from scripts.scene_experiment import ROOT as OLD

WORK = ROOT/"review"
CACHE = WORK/"cache"
OUT = WORK/"private"
MODELS = {"half": OLD/"half", "fresh": OLD/"fresh", "replay": ROOT/"replay", "adaptive": ROOT/"adaptive"}


def digest(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def select(dataset, mode, rng):
    rows = [row for row, *_ in dataset.items]
    if mode in ("train", "scenes"):
        by_tile = defaultdict(list)
        for i, r in enumerate(rows):
            if r["dataset"] == 3 and r["images"][0].startswith("tiles/"):
                by_tile[r["images"][0]].append(i)
        pending = list(by_tile.values())
        rng.shuffle(pending)
        found = set()
        def labels(pair):
            return {rows[i]["category"] for i in pair}
        for _ in range(30 if mode == "train" else 26):
            pair = max(pending, key=lambda p: len(labels(p) - found))
            pending.remove(pair)
            require(len(pair) == len(labels(pair)) == 2, "Unexpected paired sample")
            found.update(labels(pair))
            for i in pair:
                yield i, "整景分割"
        require(len(found) == (30 if mode == "train" else 26), "Incomplete class coverage")
    if mode in ("train", "legacy"):
        for source in (16, 30, 32, 35, 11, 12, 13, 14, 17, 21, 22, 24):
            options = [i for i, r in enumerate(rows) if r["dataset"] == source]
            rng.shuffle(options)
            if rows[options[0]]["task"] == "segment":
                for i in options[:3]:
                    yield i, "专项分割"
                continue
            chosen = []
            for pred in (small, lambda r: r["boxes"] and not small(r), lambda r: not r["boxes"]):
                i = next((k for k in options if pred(rows[k])), None)
                if i is not None:
                    chosen.append(i)
            chosen.extend([i for i in options if i not in chosen][:3-len(chosen)])
            for i in chosen:
                yield i, "小目标" if small(rows[i]) else ("常规目标" if rows[i]["boxes"] else "无目标")
    if mode in ("train", "change"):
        options = [i for i, r in enumerate(rows) if r["dataset"] == "cd"]
        rng.shuffle(options)
        quota = Counter({"无变化": 8, "小变化": 8, "较大变化": 8})
        for i in options:
            with Image.open(dataset.root/rows[i]["mask"]) as im:
                area = (np.asarray(im) == rows[i]["foreground"]).mean()
            band = "无变化" if area == 0 else ("小变化" if area <= .01 else "较大变化")
            if quota[band]:
                quota[band] -= 1
                yield i, band
            if not any(quota.values()):
                break
        require(not any(quota.values()), "Missing change strata")


def datasets():
    return {k: Instructions(path, "train" if k == "train" else "val", 768, native=True)
            for k, path in (("train", DATA), ("scenes", SCENES/"half"), ("legacy", EVAL["legacy"][0]),
                            ("change", EVAL["change"][0]))}


def mask_uri(array):
    f = BytesIO()
    Image.fromarray(array.astype(np.uint8)).save(f, format="PNG")
    return "data:image/png;base64,"+base64.b64encode(f.getvalue()).decode("ascii")


def matched_boxes(boxes, truth):
    """Preserve the evaluation confidence order and one-to-one matching."""
    pairs = {}
    if boxes and truth:
        iou = box_iou(torch.tensor([b["xyxy"] for b in boxes]), torch.tensor(truth).float())
        for i, row in enumerate(iou):
            j = int(row.argmax())
            if row[j] >= .5:
                pairs[i] = j
                iou[:, j] = -1
    matched = set()
    require(matches(boxes, truth, matched) == len(pairs) and matched == set(pairs.values()),
            "Display and scoring disagree")
    return pairs


def prepare():
    if (CACHE/"index.json").exists():
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    (OUT/"rgb").mkdir(parents=True, exist_ok=True)
    data = datasets()
    rng = random.Random(442)
    items, mapping, hashes = [], [], defaultdict(set)
    for mode, dataset in data.items():
        for i, band in select(dataset, mode, rng):
            row = dataset.items[i][0]
            sample = dataset[i]
            split, task = row["split"], row["task"]
            images = []
            for rgb in sample["native"]:
                pixels = rgb.permute(1, 2, 0).numpy()
                sha = hashlib.sha256(pixels.tobytes()).hexdigest()
                hashes[split].add(sha)
                path = OUT/"rgb"/(sha+".png")
                if not path.exists():
                    Image.fromarray(pixels).save(path, compress_level=2)
                images.append(path.name)
            key = digest(json.dumps([mode, row["id"], row["instruction"], images], ensure_ascii=False))[:20]
            target = sample["target"]
            item = dict(key=key, split=split, task=task, prompt=sample["prompt"], label=row["query"],
                        band=band, images=images, size=sample["size"])
            if task == "detect":
                item["boxes"] = target
            else:
                y = target[0, 0].numpy()
                item.update(gold=mask_uri(np.where(y < 0, 127, (y > 0)*255)),
                            fraction=float((y > 0).sum()/max(1, (y >= 0).sum())))
                if band == "整景分割":
                    with Image.open(dataset.root/row["mask"]) as im:
                        classes = np.array(im)
                    item["classes"] = mask_uri(classes)
                    item["present"] = [int(v) for v in np.unique(classes) if 0 < v <= 30]
            items.append(item)
            mapping.append(dict(key=key, mode=mode, index=i, id=row["id"], split=split))
    require(not hashes["train"] & hashes["val"], "Review split overlap")
    require(len({r["key"] for r in items}) == 232 and sum(r["split"] == "train" for r in items) == 120,
            "Audit sample size changed")
    atomic(CACHE/"cases.json", json.dumps(items, ensure_ascii=False))
    atomic(CACHE/"index.json", json.dumps(mapping, ensure_ascii=False))
    print(Counter((r["split"], r["task"]) for r in items), flush=True)


@torch.inference_mode()
def predictions(name):
    path = CACHE/(name+".json")
    folder = MODELS[name]
    sha = checksum(folder/"final/rs.safetensors")
    require(sha == parse(folder/"checked.json")["sha256"], "Wrong checkpoint")
    if path.exists():
        require(parse(path)["sha"] == sha, "Cached weights changed")
        return
    device = torch.device("cuda")
    model, meta = open_checkpoint(folder/"final", device)
    require(meta["size"] == 768 and not meta["smoke"] and meta["tuning"]["native_fusion"], "Invalid model")
    data = datasets()
    results = {}
    for index, case in enumerate(parse(CACHE/"index.json")):
        s = data[case["mode"]][case["index"]]
        require(s["id"] == case["id"], "Changed selection")
        pred = model(**model_inputs(s, device), prompt=s["prompt"])
        out = dict(route=pred["task"])
        if out["route"] == s["task"]:
            gold = s["target"]
            decoded = decode(pred, s["size"], .3)
            if s["task"] == "detect":
                matched = set()
                tp = matches(decoded, gold, matched)
                out.update(boxes=decoded, tp=tp, fp=len(decoded)-tp, fn=len(gold)-tp,
                           matched=sorted(matched), hits=sorted(matched_boxes(decoded, gold)))
            else:
                raw = decoded.cpu().numpy()
                valid = gold[0, 0].numpy() >= 0
                truth = gold[0, 0].numpy() > 0
                out.update(mask=mask_uri(raw*255), tp=int((raw & truth).sum()),
                           fp=int((raw & ~truth & valid).sum()), fn=int((~raw & truth).sum()))
        results[case["key"]] = out
        if index % 50 == 0:
            print(name, index, flush=True)
    atomic(path, json.dumps(dict(sha=sha, outputs=results)))


def publish(names):
    cases = parse(CACHE/"cases.json")
    models = {}
    for name in names:
        cache = parse(CACHE/(name+".json"))
        require(cache["sha"] == parse(MODELS[name]/"checked.json")["sha256"], "Model version changed")
        models[name] = cache["sha"]
        for case in cases:
            case.setdefault("pred", {})[name] = cache["outputs"][case["key"]]
    payload = dict(cases=cases, models=models, labels=parse(DATA.parent/"blue17/classes03.json"),
                   inventory=checksum(CACHE/"index.json"))
    template = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    html = template.replace("__CASES__", json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c"))
    atomic(OUT/"index.html", html)
    files = {f for c in cases for f in c["images"]}
    for f in files:
        with Image.open(OUT/"rgb"/f) as rgb:
            require(f == hashlib.sha256(rgb.tobytes()).hexdigest()+".png", "Image changed")
    archive = WORK/("review.tar" if names else "labels.tar")
    with tarfile.open(archive.with_suffix(".tmp"), "w") as tar:
        tar.add(OUT/"index.html", arcname="index.html")
        for f in sorted(files):
            tar.add(OUT/"rgb"/f, arcname="rgb/"+f)
    archive.with_suffix(".tmp").replace(archive)
    print(archive, checksum(archive), len(files), len(cases), models, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("prepare", "labels", "predict", "publish"))
    args = cli.parse_args()
    torch.set_num_threads(2)
    checks()
    prepare()
    if args.mode == "predict":
        for name in MODELS:
            predictions(name)
            gc.collect()
            torch.cuda.empty_cache()
    if args.mode != "prepare":
        publish([] if args.mode == "labels" else list(MODELS))
