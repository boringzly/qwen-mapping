"""Workstation-only gallery. Take the first positive and first negative per source before scoring."""
import base64
from collections import defaultdict
from io import BytesIO
import json

from PIL import Image
import torch

from qwen_rs.data import Instructions, model_inputs
from qwen_rs.model import decode
from qwen_rs.runtime import open_checkpoint
from scripts.night import atomic, checksum, parse, require
from scripts.object_experiment import ARMS, DATA, PARENT, ROOT, VALID, check_plan
from scripts.review_cases import mask_uri


def choose(rows):
    pool = defaultdict(list)
    for i, (r, *_) in enumerate(rows):
        pool[r["query"]].append((i, "boxes" not in r or bool(r["boxes"])))
    for name in sorted(pool):
        pairs = pool[name]
        # The frozen manifest sorts positives before negatives. Use the last when no empty exists.
        yield pairs[0][0]
        yield next((i for i, ok in pairs if not ok), pairs[-1][0])


def layer(a):
    return mask_uri(a.astype("uint8")*255)


@torch.no_grad()
def run():
    check_plan()
    torch.set_num_threads(2)
    device = torch.device("cuda")
    data = Instructions(DATA, "val", 768, native=True)
    groups = parse(DATA/"audit.json")["sources"]["val"]
    records = []
    picks = list(choose(data.items))
    require(len(set(picks)) == 20, "Incomplete visual sample")
    for i in picks:
        row, *_ = data.items[i]
        sample = data[i]
        image = BytesIO()
        with Image.open(DATA/row["images"][0]) as im:
            im.save(image, format="JPEG", quality=90)
        target = sample["target"]
        item = dict(name=row["query"], prompt=sample["prompt"], task=sample["task"], size=sample["size"],
                    image="data:image/jpeg;base64,"+base64.b64encode(image.getvalue()).decode("ascii"))
        if sample["task"] == "detect":
            item["truth"] = target
            n = len(target)
        else:
            n = (target > 0).sum().item()
            item["truth"] = layer((target[0, 0] > 0).numpy())
        item["empty"] = n == 0
        if i % 100 == 0 or groups[row["query"]]["positive"] == 100:
            require(n > 0, "Expected positive")
        records.append(item)
    hashes = {}
    for name in ("before", *ARMS):
        folder = PARENT if name == "before" else ROOT/name
        sha = checksum(folder/"final/rs.safetensors")
        require(sha == parse(folder/"checked.json")["sha256"]
                == parse(ROOT/name/"new768/result.json")["sha256"], "Checkpoint mismatch")
        hashes[name] = sha
        model, _ = open_checkpoint(folder/"final", device)
        for i, item in zip(picks, records):
            s = data[i]
            pred = model(**model_inputs(s, device), prompt=s["prompt"])
            if pred["task"] != s["task"]:
                item[name] = None
                continue
            output = decode(pred, s["size"], .3)
            if s["task"] == "detect":
                item[name] = [b["xyxy"] for b in output]
            else:
                item[name] = layer(output.cpu().numpy() & (s["target"][0, 0].numpy() >= 0))
            del pred
        del model
        torch.cuda.empty_cache()
        print("gallery", name, len(records), flush=True)
    atomic(ROOT/"private-gallery.json", json.dumps(dict(manifest=VALID, models=hashes, items=records),
                                                   ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    run()
