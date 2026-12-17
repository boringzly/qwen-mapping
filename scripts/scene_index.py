"""Read-only GeoTIFF inventory and label alignment for the 112-to-30 scene collection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

from scripts.night import atomic, checksum, require

ROOT = Path("/data/seg-scenes-v1")
SIDE = 512

# Inclusive source intervals transcribed from the supplied class_number mapping.
RANGES = (
    (0, 0, 0), (1, 1, 2), (2, 2, 1), (3, 3, 2), (4, 7, 3), (8, 8, 4),
    (9, 10, 6), (11, 12, 5), (13, 16, 6), (17, 19, 7), (20, 20, 8), (21, 21, 9),
    (22, 25, 10), (26, 26, 11), (27, 27, 12), (28, 30, 13), (31, 31, 27),
    (32, 33, 14), (34, 34, 15), (35, 35, 16), (36, 41, 17), (42, 55, 18),
    (56, 57, 19), (58, 58, 20), (59, 61, 21), (62, 62, 22), (63, 63, 21),
    (64, 64, 23), (65, 72, 21), (73, 73, 24), (74, 78, 25), (79, 79, 26),
    (80, 81, 27), (82, 93, 28), (94, 99, 29), (100, 105, 27), (106, 109, 25), (110, 112, 30),
)


def lookup():
    indices = [n for lo, hi, _ in RANGES for n in range(lo, hi+1)]
    require(indices == list(range(113)), "Mapping must cover every source exactly once")
    values = np.array([v for lo, hi, v in RANGES for _ in range(lo, hi+1)], dtype=np.uint8)
    require(set(values) == set(range(31)), "Incomplete target classes")
    return values


def grid(image):
    return dict(crs=image.crs.to_string(), transform=list(image.transform)[:6],
                width=image.width, height=image.height, bounds=list(image.bounds),
                bands=image.count, nodata=image.nodata)


def aligned_mask(raw, labels, image):
    require(raw.ndim == 2 and raw.dtype == np.uint8 and raw.max() <= 112, "Unexpected label code")
    # Source 0 maps to 0. The supplied GeoTIFF separately declares 0 as NoData.
    classified = lookup()[raw]
    result = np.full((image.height, image.width), 255, np.uint8)
    reproject(classified, result, src_transform=labels.transform, src_crs=labels.crs,
              dst_transform=image.transform, dst_crs=image.crs, src_nodata=labels.nodata,
              dst_nodata=255, resampling=Resampling.nearest, num_threads=1)
    return result


def windows(mask, side=SIDE):
    rows = []
    for y in range(0, mask.shape[0]-side+1, side):
        for x in range(0, mask.shape[1]-side+1, side):
            tile = mask[y:y+side, x:x+side]
            hist = np.bincount(tile.ravel(), minlength=256)
            if hist[255] <= side**2//10:
                rows.append([x, y, hist[:31].tolist()])
    return rows


def index_one(args):
    image, label, out = args
    meta = out/"index"/(image.stem+".json")
    target = out/"labels"/image.name
    stat = [image.stat().st_size, image.stat().st_mtime_ns, label.stat().st_size, label.stat().st_mtime_ns]
    fingerprint = hashlib.sha256(lookup().tobytes()).hexdigest()
    if meta.exists():
        old = json.loads(meta.read_text())
        require(old["stat"] == stat and old["rule"] == fingerprint and checksum(target) == old["label_hash"],
                "Scene changed after indexing")
        return image.stem
    with rasterio.Env(GDAL_CACHEMAX=64000000, GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(image) as rgb, rasterio.open(label) as mask:
            require(rgb.dtypes == ("uint8",)*4 and mask.dtypes == ("uint8",), "Unexpected raster bands")
            require(rgb.crs == mask.crs and rgb.crs.to_epsg() == 4326 and mask.nodata in (0, None),
                    "Check CRS or NoData")
            a, b = grid(rgb), grid(mask)
            diff = [abs(x-y)/res for x, y, res in zip(rgb.bounds, mask.bounds, rgb.res*2)]
            require(max(diff) <= 3, "Check scene alignment: "+image.name)
            raw = mask.read(1)
            original = np.bincount(raw.ravel(), minlength=256)
            aligned = aligned_mask(raw, mask, rgb)
            del raw
            tmp = target.with_suffix(".part")
            with rasterio.open(tmp, "w", driver="GTiff", width=rgb.width, height=rgb.height,
                               count=1, dtype="uint8", tiled=True, compress="LZW", nodata=255,
                               transform=rgb.transform, crs=rgb.crs, blockxsize=256, blockysize=256) as ds:
                ds.write(aligned, 1)
            tmp.replace(target)
    mapped = np.bincount(aligned.ravel(), minlength=256)
    record = dict(scene=image.stem, stat=stat, rule=fingerprint, image=a, source=b,
                  shift=diff, raw_counts=original.tolist(), counts=mapped.tolist(),
                  label_hash=checksum(target), windows=windows(aligned))
    atomic(meta, json.dumps(record))
    return image.stem


def index(source, out, workers):
    for folder in ("index", "labels"):
        (out/folder).mkdir(exist_ok=True, parents=True)
    images, labels = [{p.name: p for p in (source/k).iterdir() if p.suffix.lower() in (".tif", ".tiff")}
                      for k in ("images", "label")]
    require(images and images.keys() == labels.keys(), "Unpaired imagery and labels")
    names = sorted(images)
    require(len({Path(n).stem for n in names}) == len(names), "Repeated scene ID")
    plan = out/"scenes.json"
    if plan.exists():
        require(json.loads(plan.read_text()) == names, "Changed input inventory. Use another output root.")
    else:
        atomic(plan, json.dumps(names))
    jobs = [(images[k], labels[k], out) for k in names]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(index_one, jobs), 1):
            if i % 10 == 0 or i == len(jobs):
                print("indexed", i, "/", len(jobs), flush=True)
    atomic(out/"indexed.json", json.dumps(dict(n=len(jobs), rule=hashlib.sha256(lookup().tobytes()).hexdigest())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("/source"))
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    index(args.source, args.out, args.workers)
