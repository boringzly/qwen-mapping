"""Private broad-category and two-date comparisons, selected on ground truth alone."""
from collections import defaultdict
import base64
from io import BytesIO
import json

from PIL import Image
import torch

from qwen_rs.data import Instructions, model_inputs
from qwen_rs.model import decode
from qwen_rs.runtime import open_checkpoint
from scripts.land_experiment import LAND, ROOT, VALID, KEYS, TRIALS
from scripts.mask_stress import ordered_labels, selection
from scripts.night import EVAL, atomic, checksum, check_val, parse, read, require
from scripts.review_cases import mask_uri


def choose():
    check_val(LAND/"diverse", VALID)
    check_val(EVAL["change"][0], EVAL["change"][1])
    land = Instructions(LAND/"diverse", "val", 768, native=True)
    from scripts.land_data import PILOT, EXTRA
    for k in KEYS:
        subset = PILOT if k in PILOT else EXTRA
        expected = {k, subset[(subset.index(k)+1) % len(subset)]}
        i = next(i for i in range(0, len(land), 2) if
                 {land.items[j][0]["foreground"] for j in (i, i+1)} == expected and
                 all(bool((land[j]["target"] > 0).any()) for j in (i, i+1)))
        for j in (i, i+1):
            yield land[j], f"图 {k} · "+land.items[j][0]["query"]
    data = Instructions(EVAL["change"][0], "val", 768, native=True)
    labels = ordered_labels(data.items, list(read(ROOT/"fixed/change/review.jsonl")))
    names = {"minor": "小变化", "large": "较大变化", "empty": "空标注"}
    n = defaultdict(int)
    for band, i, _ in selection(labels):
        if n[band] < 2:
            n[band] += 1
            yield data[i], names[band]+" "+str(n[band])


def jpeg(tensor):
    image = BytesIO()
    Image.fromarray(tensor.permute(1, 2, 0).numpy()).save(image, format="JPEG", quality=89)
    return "data:image/jpeg;base64," + base64.b64encode(image.getvalue()).decode("ascii")


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    samples = list(choose())
    require(len(samples) == 2*len(KEYS)+6, "Unexpected sample selection")
    items = []
    for s, label in samples:
        gt = s["target"][0, 0].numpy()
        record = dict(name=label, prompt=s["prompt"], size=s["size"], image=jpeg(s["native"][-1]),
                      truth=mask_uri((gt > 0)*255), task=s["task"])
        if s["task"] == "change":
            record["earlier"] = jpeg(s["native"][0])
        items.append(record)
    hashes = {}
    device = torch.device("cuda")
    for name in ("fixed", *TRIALS):
        folder = ROOT/name
        sha = checksum(folder/"final/rs.safetensors")
        require(parse(folder/"checked.json")["sha256"] == parse(folder/"broad/result.json")["weight"] == sha,
                "Model changed")
        hashes[name] = sha
        model, meta = open_checkpoint(folder/"final", device)
        require(not meta["smoke"] and meta["size"] == 768, "Unexpected gallery model")
        for (s, _), record in zip(samples, items):
            pred = model(**model_inputs(s, device), prompt=s["prompt"])
            record[name] = None
            if pred["task"] == s["task"]:
                mask = decode(pred, s["size"], .3).cpu().numpy()
                record[name] = mask_uri((mask & (s["target"][0, 0].numpy() >= 0))*255)
            del pred
        del model
        torch.cuda.empty_cache()
        print("private examples", name, len(items), flush=True)
    atomic(ROOT/"private-land.json", json.dumps(dict(manifest=VALID, models=hashes, items=items),
                                                ensure_ascii=False))


if __name__ == "__main__":
    run()
