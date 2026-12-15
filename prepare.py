"""Make a portable, small trial from three delivery ZIPs, without extracting them in place."""
import argparse
import csv
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ARCHIVES = {"wind": "wind.zip", "water": "water.zip", "change": "change.zip"}
SPLITS = ("train", "val", "test")
PROMPT = ('<image>请框出所有可见的风力发电机，包括被图像边缘截断的目标。只返回 JSON 数组，'
          '每项格式为 {"bbox_2d":[左,上,右,下],"label":"风机"}。坐标分别按图宽、图高归一化到 '
          '0–1000，按左上角从左到右排序。没有目标时返回 []。')


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def write_lines(path, rows):
    with path.open("w", encoding="utf8") as f:
        for row in rows:
            f.write(dump(row) + "\n")


def index_zip(z, task, group_csv):
    roles = {"wind": ("images", "annotations"), "water": ("images", "labels"),
             "change": ("A", "B", "label")}[task]
    parts = {role: {} for role in roles}
    for file in z.namelist():
        path = Path(file)
        role = path.parent.name
        if role not in parts or path.suffix.lower() not in (".tif", ".png", ".xml"):
            continue
        if not re.fullmatch(r"[\w.-]+", path.stem) or path.stem in parts[role]:
            raise ValueError(f"Invalid or duplicate ID: {file}")
        parts[role][path.stem] = file
    ids = sorted(parts[roles[0]])
    if not ids or any(set(p) != set(ids) for p in parts.values()):
        raise ValueError(f"Unpaired {task} archive")
    if task == "wind":
        csv_name, = [n for n in z.namelist() if Path(n).name == "groups.csv"]
        table = csv.DictReader(z.read(csv_name).decode("utf-8-sig").splitlines())
        groups = {Path(r["image"]).stem: r["source_group"] for r in table}
        method = "source_group"
    elif task == "water":
        groups = {k: re.sub(r"_\d+_\d+$", "", k) for k in ids}
        if any(k == v for k, v in groups.items()):
            raise ValueError("Water tile grid suffix not found")
        method = "inferred_scene_prefix"
    elif group_csv:
        with group_csv.open(encoding="utf-8-sig", newline="") as f:
            groups = {r["sample_id"]: r["source_group"] for r in csv.DictReader(f)}
        method = "source_group"
    else:
        groups = {k: k for k in ids}
        method = "sample_id_only_NOT_spatial"
    if set(groups) != set(ids) or not all(groups.values()):
        raise ValueError(f"Missing or unexpected {task} groups")
    return {k: [parts[r][k] for r in roles] for k in ids}, groups, method


def assign(groups):
    # Compute the split on the entire archive BEFORE selecting the trial subset.
    keys = sorted(set(groups.values()), key=lambda x: hashlib.sha256(x.encode()).digest())
    if len(keys) < 3:
        raise ValueError("Need at least three distinct groups")
    n = max(1, round(len(keys) / 10))
    split = {k: ("test" if i < n else "val" if i < 2*n else "train")
             for i, k in enumerate(keys)}
    return {k: split[g] for k, g in groups.items()}


def boxes(xml, name, size):
    doc = ET.fromstring(xml)
    if doc.findtext("filename") != name or tuple(int(doc.findtext("size/" + k))
            for k in ["width", "height"]) != size:
        raise ValueError(f"XML mismatch: {name}")
    result = []
    for obj in doc.findall("object"):
        coords = [float(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        l, t, r, b = coords
        if obj.findtext("name") != "wind_turbine" or not (0 <= l < r <= size[0] and 0 <= t < b <= size[1]):
            raise ValueError(f"Invalid box in {name}")
        result.append({"xyxy": coords, "truncated": obj.findtext("truncated") == "1"})
    return sorted(result, key=lambda b: b["xyxy"])


def swift_row(row, include_answer=True):
    msgs = [{"role": "user", "content": PROMPT}]
    if include_answer:
        targets = [{"bbox_2d": [round(x * 1000 / d) for x, d in zip(box["xyxy"], row["size"] * 2)],
                    "label": "风机"} for box in row["boxes"]]
        msgs.append({"role": "assistant", "content": dump(targets)})
    return {"images": row["images"], "messages": msgs}


def make_sample(z, directory, task, key, names):
    paths = []
    size = None
    for name in names[:-1]:
        payload = z.read(name)
        with Image.open(io.BytesIO(payload)) as im:
            im.load()
            if im.mode != "RGB" or (size and im.size != size):
                raise ValueError(f"Expected aligned RGB images: {name}")
            size = im.size
        local = Path(task) / Path(name).parent.name / Path(name).name
        (directory/local).parent.mkdir(exist_ok=True, parents=True)
        (directory/local).write_bytes(payload)
        paths.append(local.as_posix())
    row = dict(id=key, task=task, images=paths, size=list(size))
    label = z.read(names[-1])
    if task == "wind":
        row["boxes"] = boxes(label, Path(paths[0]).name, size)
    else:
        fg = 1 if task == "water" else 255
        with Image.open(io.BytesIO(label)) as m:
            if (m.size != size or m.mode != "L" or
                    any(n for v, n in enumerate(m.histogram()) if v not in (0, fg))):
                raise ValueError(f"Check mask values/size: {names[-1]}")
            row["foreground_pixels"] = m.histogram()[fg]
        local = Path(task) / "masks" / Path(names[-1]).name
        (directory/local).parent.mkdir(exist_ok=True, parents=True)
        (directory/local).write_bytes(label)
        row.update(mask=local.as_posix(), foreground=fg)
    return row


def build(args, task):
    out = args.out
    limit = getattr(args, task)
    if limit and limit < 3:
        raise ValueError("Use at least 3 samples or 0 for all")
    with ZipFile(args.root / args.archives[task], metadata_encoding="gbk") as z:
        items, groups, method = index_zip(z, task, args.change_groups)
        split = assign(groups)
        info = dict(source=args.archives[task], total=len(items), groups=len(set(groups.values())),
                    grouping=method, full_split=dict(Counter(split.values())), prepared={})
        for s in SPLITS:
            keys = [k for k in items if split[k] == s]
            if limit:
                # A lexical prefix of the water archive only covers one scene.
                if task == "water":
                    scenes = defaultdict(list)
                    for k in keys:
                        scenes[groups[k]].append(k)
                    keys = [k for batch in zip_longest(*scenes.values()) for k in batch if k]
                n = max(1, round(limit / 10))
                keys = keys[:limit-2*n if s == "train" else n]
            rows = []
            for k in keys:
                row = make_sample(z, out, task, k, items[k])
                row.update(group=groups[k], split=s, source="delivery_unverified")
                rows.append(row)
            write_lines(out / f"{task}_{s}.jsonl", rows)
            stats = dict(samples=len(rows), groups=len({r["group"] for r in rows}))
            if task == "wind":
                stats.update(empty=sum(not r["boxes"] for r in rows),
                             boxes=sum(len(r["boxes"]) for r in rows),
                             truncated=sum(b["truncated"] for r in rows for b in r["boxes"]))
                write_lines(out / f"swift_{s}.jsonl", (swift_row(r, s != "test") for r in rows))
            else:
                stats["positive"] = sum(r["foreground_pixels"] > 0 for r in rows)
            info["prepared"][s] = stats
            print(task, s, stats, flush=True)
        return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/demo"))
    p.add_argument("--tasks", nargs="+", choices=ARCHIVES, default=list(ARCHIVES))
    p.add_argument("--change-groups", type=Path, help="CSV with sample_id,source_group")
    for name, default in [("wind", 80), ("water", 20), ("change", 10)]:
        p.add_argument("--" + name, type=int, default=default, help="0 means full archive")
    args = p.parse_args()
    args.archives = ARCHIVES.copy()
    local_config = Path(__file__).with_name("archives.local.json")
    if local_config.is_file():
        args.archives.update(json.loads(local_config.read_text(encoding="utf8")))
    for task in args.tasks:
        if not (args.root / args.archives[task]).is_file():
            p.error(f"Archive not found for {task}: {args.archives[task]}")
    args.out.mkdir(parents=True, exist_ok=False)
    summary = {task: build(args, task) for task in args.tasks}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
