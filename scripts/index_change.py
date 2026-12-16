"""Audit paired TIFFs in a read-only mount. Restart only against the same frozen source."""
import argparse
import hashlib
import io
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image


def inventory(folder):
    names = [{p.name for p in (folder / side).iterdir() if p.suffix.lower() in (".tif", ".tiff")}
             for side in ("A", "B", "label")]
    if not names[0] or not names[0] == names[1] == names[2]:
        raise ValueError(f"Empty or unpaired data at {folder}, counts {list(map(len, names))}")
    return sorted(names[0], key=lambda x: hashlib.sha256(x.encode()).digest())


def decode(folder, name):
    hashes, files = [], []
    size = None
    for side in ("A", "B", "label"):
        raw = (folder / side / name).read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            # A TIFF may include reduced-resolution overviews. The training
            # reader uses the first image, never an overview or a second page.
            if size and size != im.size:
                raise ValueError("shape")
            size = im.size
            if side == "label":
                if im.mode != "L":
                    raise ValueError(f"label-{im.mode}")
                counts = im.histogram()
                if sum(counts[1:255]):
                    raise ValueError("nonbinary")
                buf = io.BytesIO()
                im.save(buf, format="PNG", compress_level=1)
                files.append(buf.getvalue())
            else:
                if im.mode != "RGB":
                    raise ValueError(f"input-{im.mode}")
                files.append(raw)
            hashes.append(hashlib.sha256(im.tobytes()).hexdigest())
    return dict(hashes=hashes[:2], label_hash=hashes[2], size=size, pixels=counts[255]), files


def inspect(args):
    folder, name, target, index = args
    row = dict(name=name, index=index)
    try:
        meta, files = decode(folder, name)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        return dict(row, error=str(exc)[:120])
    for suffix, raw in zip(("a.tif", "b.tif", "mask.png"), files):
        (target / f"{index}_{suffix}").write_bytes(raw)
    return dict(row, **meta)


def scan(folder, root, pool, names, begin, end):
    root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    stats = Counter()
    for offset in range(begin, min(end, len(names)), 256):
        block = root / f"{offset:06d}"
        dest = block / "rows.jsonl"
        order = names[offset:offset+256]
        if dest.is_file():
            rows = [json.loads(line) for line in dest.read_text(encoding="utf8").splitlines()]
            if [r["name"] for r in rows] != order:
                raise ValueError("Source changed, choose a new output directory")
            batch = [(folder, r["name"], block, r["index"]) for r in rows if "error" in r]
        else:
            block.mkdir(exist_ok=True)
            batch = [(folder, name, block, i) for i, name in enumerate(order, offset)]
            rows = [None] * len(batch)
        if batch:
            for row in pool.map(inspect, batch):
                rows[row["index"] - offset] = row
            temp = dest.with_suffix(".tmp")
            temp.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf8")
            temp.replace(dest)
        stats.update("bad" if "error" in r else "positive" if r["pixels"] else "negative" for r in rows)
        print(root.name, offset+len(rows), len(names), stats, round(time.monotonic()-start, 1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "val", "positive", "negative", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    folders = {k: getattr(args, k) for k in ("train", "val", "positive", "negative")}
    names = {k: inventory(p) for k, p in folders.items()}
    print({k: len(v) for k, v in names.items()}, flush=True)
    # Deterministic prefixes for a quick pipeline check. Always finish the validation
    # pool before releasing training data for a full experiment.
    with ProcessPoolExecutor(args.workers) as pool:
        for key, start, stop in [("val", 0, 1024), ("train", 0, 2048), ("positive", 0, 1024),
                                 ("negative", 0, 1024), ("val", 1024, len(names["val"])),
                                 ("positive", 1024, len(names["positive"])),
                                 ("negative", 1024, len(names["negative"])),
                                 ("train", 2048, len(names["train"]))]:
            scan(folders[key], args.out/key, pool, names[key], start, stop)
    (args.out / "complete.json").write_text(json.dumps({k: len(v) for k, v in names.items()}))


if __name__ == "__main__":
    main()
