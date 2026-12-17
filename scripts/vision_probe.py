"""Offline, counterbalanced A/B questions for the original Qwen3-VL-4B, without adapters."""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.night import EVAL, atomic, check_val, read, require


BASE = "/models/Qwen3-VL-4B-Instruct"
OUTPUT = Path("runs/native-v1/vision-probe.json")


def land_pairs(root):
    # Pair different dominant covers. For every question both answers occur once.
    labels = {}
    for r in read(root/"instructions_val.jsonl"):
        if str(r["dataset"]) == "3":
            labels.setdefault((r["mask"], r["images"][0]), {})[r["foreground"]] = r["query"]
    groups = defaultdict(list)
    for (mask, image), mapping in labels.items():
        with Image.open(root/mask) as im:
            pixels = np.array(im)
        counts = np.bincount(pixels.ravel(), minlength=256)
        top = sorted(((int(counts[k]), v) for k, v in mapping.items()), reverse=True)
        if len(top) < 2 or top[0][0] < .15*pixels.size or top[0][0]-top[1][0] < .10*pixels.size:
            continue
        groups[top[0][1]].append(root/image)
    rng = random.Random(42)
    for group in groups.values():
        rng.shuffle(group)
    while True:
        options = sorted([k for k in groups if groups[k]], key=lambda k: (-len(groups[k]), k))
        if len(options) < 2:
            break
        a, b = options[:2]
        yield (a, b), (groups[a].pop(), groups[b].pop())


def change_pairs(root):
    for r in read(root/"instructions_val.jsonl"):
        if str(r["dataset"]) == "cd":
            with Image.open(root/r["mask"]) as im:
                ratio = np.mean(np.asarray(im) == r["foreground"])
            band = "negative" if not ratio else "small" if ratio <= .01 else "large"
            yield [root/p for p in r["images"]], band


def batch(processor, paths, question):
    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(im.convert("RGB").resize((768, 768), Image.Resampling.BICUBIC))
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": question}]
    prompt = processor.apply_chat_template([dict(role="user", content=content)], tokenize=False,
                                           add_generation_prompt=True)
    inputs = processor(text=[prompt], images=images, return_tensors="pt")
    require(inputs["image_grid_thw"].tolist() == [[1, 48, 48]]*len(images), "Unexpected image grid")
    return inputs


def run():
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    require(torch.cuda.device_count() == 1, "Expected one GPU")
    torch.cuda.set_per_process_memory_fraction(.52)
    for phase in ("legacy", "pilot"):
        check_val(*EVAL[phase][:2])
    processor = AutoProcessor.from_pretrained(BASE, local_files_only=True)
    ids = [processor.tokenizer.encode(s, add_special_tokens=False) for s in ("A", "B")]
    require(all(len(v) == 1 for v in ids), "Need single-token letters")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        BASE, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").cuda().eval()

    @torch.inference_mode()
    def choose(paths, question, options):
        # Sum log-odds after reversing option order to reduce a fixed A or B prior.
        margins = []
        for a, b in (options, options[::-1]):
            text = f"{question}\nA. {a}\nB. {b}\n请只回答一个大写字母A或B。"
            inputs = batch(processor, paths, text).to("cuda")
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            margins.append(float(logits[ids[0][0]] - logits[ids[1][0]]))
        return margins[0]-margins[1], margins[0]*margins[1] < 0

    land, change = Counter(), defaultdict(Counter)
    for choices, images in land_pairs(EVAL["legacy"][0]):
        votes = [choose([p], "这幅俯视遥感图中，以下哪类地物覆盖的面积更大？", choices) for p in images]
        hits = [votes[0][0] > 0, votes[1][0] < 0]
        land.update(n=2, correct=sum(hits), both_correct=int(all(hits)),
                    consistent=sum(v[1] for v in votes), ties=sum(v[0] == 0 for v in votes))
    print("land", dict(land), flush=True)
    for i, (paths, band) in enumerate(change_pairs(EVAL["pilot"][0])):
        margin, consistent = choose(paths, "这两张图是同一区域不同时期的遥感影像。忽略光照和季节差异，地物是否发生变化？",
                                    ("发生变化", "没有变化"))
        change[band].update(n=1, correct=int(margin < 0 if band == "negative" else margin > 0),
                            consistent=int(consistent), ties=int(margin == 0))
        if (i+1) % 128 == 0:
            print("change", i+1, flush=True)
    require(land["n"] == 238 and change["negative"]["n"] == 256 and
            change["small"]["n"]+change["large"]["n"] == 256, "Probe inputs changed")
    return dict(model=BASE, size=768, seed=42, land=land, change=change)


if __name__ == "__main__":
    require(not OUTPUT.exists(), "Probe already exists")
    result = json.dumps(run(), indent=2)
    atomic(OUTPUT, result)
    print(result)
