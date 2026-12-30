"""Supervised instruction records. No teacher and no generated text labels."""
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .model import TASKS
from .landcover import SOURCES, check_schema, remap

# Last wording is held back for evaluation. Each tuple has its own spatial target.
REQUESTS = {
    "water": ("segment", [
        ("default", ["提取水体", "请分割图中的水域。", "把所有水体标成前景", "请勾出影像中的水体范围"]),
        ("inverse", ["提取非水体区域", "标出水体以外的部分。", "请分割所有非水域", "只选出不属于水体的像素"]),
    ]),
    "change": ("change", [
        ("default", ["检测两期影像的变化区域", "标出发生变化的区域。", "找出前后两张图的变化", "两期影像中哪些位置发生了变化？"]),
        ("inverse", ["标出未变化的区域", "提取两期保持不变的区域", "只选出没有发生变化的地方", "哪些像素在前后两期没有变化？"]),
    ]),
    "wind": ("detect", [
        ("default", ["框出所有风机", "请检测全部风力发电机，包括边缘截断的。", "定位图中所有风机", "为每台风机画一个框，含不完整的"]),
        ("intact", ["只框完整风机", "只检测未被图像边缘截断的风机。", "定位完整的风力发电机", "排除边缘截断的目标，框出剩下的风机"]),
    ]),
}


def read_inputs(paths, side, native=False):
    if side < 32 or side % 32 or len(paths) not in (1, 2):
        raise ValueError("Expected 1 or 2 images and --size divisible by 32")
    tensors, originals, size = [], [], None
    for path in paths:
        with Image.open(path) as im:
            if im.mode != "RGB" or (size and size != im.size):
                raise ValueError(f"Expected same-sized RGB inputs: {path}")
            size = im.size
            if native:
                originals.append(torch.from_numpy(np.array(im)).permute(2, 0, 1))
            shape = tuple(32*max(1, round(x*side/max(size)/32)) for x in size)
            a = np.array(im.resize(shape, Image.Resampling.BICUBIC))
            tensors.append(torch.from_numpy(a).permute(2, 0, 1).float()/127.5 - 1)
    inputs = dict(images=torch.stack(tensors))
    if native:
        inputs["native"] = torch.stack(originals)
    return inputs, size


def read_images(paths, side):
    inputs, size = read_inputs(paths, side)
    return inputs["images"], size


def model_inputs(sample, device):
    return {k: sample[k].to(device) for k in ("images", "native", "nir") if k in sample}


def read_nir(path, size):
    with Image.open(path) as im:
        if im.mode != "L" or im.size != tuple(size):
            raise ValueError("NIR must be a single-channel uint8 raster on the original RGB grid")
        return torch.from_numpy(np.array(im))[None, None]


def read_target(root, row, variant, size, *, joint=False):
    if joint:
        check_schema(row)
    if "boxes" in row:
        return [b["xyxy"] for b in row["boxes"] if variant != "intact" or not b["truncated"]]
    with Image.open(root/row["mask"]) as m:
        if m.size != size or m.mode != "L":
            raise ValueError("Mask must be aligned to the source image and single-channel")
        a = np.array(m)
    foreground = row["foreground"]
    classes = row.get("class_ids", [0, foreground])
    ignore = row.get("ignore_index")
    if foreground not in classes or ignore in classes:
        raise ValueError("Foreground must be a valid class and ignore_index must be distinct")
    allowed = classes if ignore is None else [*classes, ignore]
    if not np.isin(a, allowed).all():
        raise ValueError("Unexpected mask value. Declare the class IDs and ignored pixels")
    mask = a == foreground
    target = (~mask if variant == "inverse" else mask).astype(np.float32)
    if ignore is not None:
        if (a == ignore).all():
            raise ValueError("No labelled pixels in mask")
        target[a == ignore] = -1
    binary = torch.from_numpy(target)[None, None]
    if joint:
        full = remap(a) if str(row["dataset"])=="3" else a
        return binary, torch.from_numpy(full)[None, None]
    return binary


def records(root, split):
    custom = root / f"instructions_{split}.jsonl"
    paths = [custom] if custom.exists() else [root / f"{k}_{split}.jsonl" for k in REQUESTS]
    result = []
    for path in paths:
        for line in path.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row["split"] != split or not row.get("group"):
                raise ValueError(f"Missing group or incorrect split in {path}")
            if path == custom:
                task = row["task"]
                variants = [("default", [row["instruction"]])]
            else:
                task, variants = REQUESTS[row["task"]]
            if task not in TASKS or len(row["images"]) != (2 if task == "change" else 1):
                raise ValueError(f"Invalid task or image count in {path}")
            if (task == "detect") != ("boxes" in row):
                raise ValueError(f"Wrong target type in {path}")
            for variant, prompts in variants:
                # Never put the variant name or class ID into the model input.
                result.append((row, task, variant, prompts))
    return result


def source_key(row, task):
    return task, str(row.get("dataset", row["task"]))


def spatial_weights(items):
    """Soften task and dataset imbalance without dropping or repeating any query."""
    counts = Counter(source_key(row, task) for row, task, *_ in items)
    sources = Counter(task for task, _ in counts)
    raw = {key: (sources[key[0]] * count) ** -.5 for key, count in counts.items()}
    mean = sum(raw[key] * count for key, count in counts.items()) / len(items)
    return {key: value / mean for key, value in raw.items()}


class Instructions(Dataset):
    def __init__(self, root, split, side, native=False):
        self.root, self.split, self.side = Path(root), split, side
        self.native = native
        self.items = records(self.root, split)
        self.units = None
        self.nir_files = {}
        self.scales = ()
        self.joint_land = False
        if not self.items:
            raise ValueError(f"Empty {split} set")

    def pair_queries(self, seed, alignment=1):
        """Group labelled queries without repeating any training row or pairing across splits."""
        if self.split != "train" or alignment < 1:
            raise ValueError("Pairing requires training data and a positive alignment")
        buckets, singles, pairs = defaultdict(list), [], []
        for i, (row, task, variant, prompts) in enumerate(self.items):
            label = row.get("category", row.get("foreground"))
            if (task not in ("segment", "detect") or label is None or len(prompts) != 1
                    or variant != "default" or (task == "detect" and not row["boxes"])):
                singles.append((i,))
                continue
            # A repeated pass must not pair a query with a query from a different pass.
            key = (source_key(row, task), row["group"], tuple(row["images"]), row.get("pair_visit", 0))
            buckets[key].append((i, label, prompts[0]))
        rng = random.Random(seed)
        for group in buckets.values():
            rng.shuffle(group)
            while group:
                i, label, prompt = group.pop()
                j = next((j for j, (_, c, p) in enumerate(group) if c != label and p != prompt), None)
                if j is None:
                    singles.append((i,))
                else:
                    pairs.append((i, group.pop(j)[0]))
        # Split a few pairs back into singles to avoid distributed padding when possible.
        while pairs and (len(pairs) + len(singles)) % alignment:
            singles.extend((i,) for i in pairs.pop())
        if not pairs:
            raise ValueError("No eligible pairs. Supply distinct category queries for the same image")
        self.units = singles + pairs
        return len(pairs)

    def __len__(self):
        return len(self.items) if self.units is None else len(self.units)

    def enable_land(self):
        """Use a full raster once per training unit, never attach it to model inputs."""
        if self.split != "train" or not self.native:
            raise ValueError("Joint land supervision requires native training images")
        count = 0
        for i in range(len(self)):
            indices = (i,) if self.units is None else self.units[i]
            first = self.items[indices[0]][0]
            if str(first.get("dataset")) not in SOURCES:
                continue
            for j in indices:
                row = self.items[j][0]
                check_schema(row)
                if row["mask"] != first["mask"]:
                    raise ValueError("Different dense labels for paired prompts")
            count += 1
        if not count:
            raise ValueError("No verified multiclass supervision available")
        self.joint_land = True
        return count

    def enable_nir(self, index, *, dropout=False, seed=42):
        """Explicit opt-in only. Drop whole images, not individual queries on the same image."""
        if not self.native or (dropout and self.split != "train"):
            raise ValueError("NIR requires native inputs and dropout is for training only")
        index = Path(index)
        assets = json.loads(index.read_text(encoding="utf8"))
        inputs = {row["images"][0] for row, task, *_ in self.items if task == "segment"}
        if not assets or set(assets)-inputs:
            raise ValueError("NIR index must match this split's segmentation inputs")
        keys = sorted(assets)
        if dropout:
            random.Random(seed).shuffle(keys)
            keys = keys[:len(keys)//2]
        selected = {}
        for k in keys:
            entry = assets[k]
            path = index.parent/entry["path"]
            if (entry["image"] != k or not path.resolve().is_relative_to(index.parent.resolve())
                    or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha"]):
                raise ValueError("Inconsistent NIR asset")
            selected[k] = (path, entry["rgb"])
        self.nir_files = selected
        return len(selected)

    def train_sizes(self, sizes, seed):
        if (self.split != "train" or not sizes or len(set(sizes)) != len(sizes)
                or any(s < 32 or s % 32 for s in sizes)):
            raise ValueError("Expected distinct positive multiples of 32 on the training split")
        self.scales, self.scale_seed = tuple(sizes), seed

    def global_side(self, row):
        if not self.scales:
            return self.side
        # Stable across workers, restarts, image queries, both dates and data-parallel ranks.
        key = json.dumps([self.scale_seed, row["images"]]).encode()
        index = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % len(self.scales)
        return self.scales[index]

    def __getitem__(self, i):
        indices = (i,) if self.units is None else self.units[i]
        row, task, variant, prompts = self.items[indices[0]]
        inputs, size = read_inputs([self.root/p for p in row["images"]], self.global_side(row), self.native)
        if list(size) != row["size"]:
            raise ValueError(f"Incorrect image size for {row['id']}")
        prompt = random.choice(prompts[:-1]) if self.split == "train" and len(prompts)>1 else prompts[-1]
        joint = self.joint_land and str(row.get("dataset")) in SOURCES
        target = read_target(self.root, row, variant, size, joint=joint)
        sample = dict(**inputs, prompt=prompt, task=task, variant=variant, size=size, id=row["id"],
                      source=source_key(row, task)[1], target=target[0] if joint else target)
        if joint:
            sample["land_target"] = target[1]
        if task == "segment" and row["images"][0] in self.nir_files:
            path, expected = self.nir_files[row["images"][0]]
            rgb = inputs["native"][0].permute(1, 2, 0).numpy()
            if hashlib.sha256(rgb.tobytes()).hexdigest() != expected:
                raise ValueError("NIR and RGB identity mismatch")
            sample["nir"] = read_nir(path, size)
        if len(indices) == 2:
            other, _, mode, texts = self.items[indices[1]]
            if other["size"] != row["size"]:
                raise ValueError("Paired queries disagree on image size")
            sample.update(paired_prompt=texts[0], paired_target=read_target(self.root, other, mode, size))
        if getattr(self,"map_teacher",None) is not None:
            self.map_teacher.attach(sample,[self.items[j][0] for j in indices])
        if joint and row.get("dataset")=="land-cover-v2" and getattr(self,"semantic_readout",False):
            from .paraphrase import attach
            attach(sample,[self.items[j][0] for j in indices],self.synonyms)
        return sample


def datasets(root, side, native=False):
    files = [Path(root)/f"instructions_{s}.jsonl" for s in ("train", "val", "test")]
    custom = any(p.exists() for p in files)
    if custom and not all(p.exists() for p in files[:2]):
        raise ValueError("Provide both train and val instruction manifests")
    splits = ("train", "val") if custom and not files[2].exists() else ("train", "val", "test")
    parts = [Instructions(root, s, side, native) for s in splits]
    seen = set()
    for part in parts:
        keys = set()
        for row, *_ in part.items:
            keys.add(("group", row["group"]))
            keys.update(("image", (part.root/p).resolve()) for p in row["images"])
        if keys & seen:
            raise ValueError("Shared source group or image across train/val/test")
        seen.update(keys)
    if set(task for _, task, *_ in parts[0].items) != set(TASKS):
        raise ValueError("Training requires examples for each of the three routes")
    return parts if len(parts) == 3 else [*parts, None]
