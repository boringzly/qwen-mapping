"""Extract the user-confirmed NIR band for frozen RGB crops, without changing the original manifests."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window

from scripts.land_data import SCENES
from scripts.land_experiment import LAND, SOURCE, DIGESTS, TRAIN, VAL, VALID
from scripts.night import atomic, check_val, checksum, parse, read, require
from scripts.scene_data import split_scenes
from scripts.scene_index import grid

ROOT = Path("/data/nir-v1")
DATA = LAND/"diverse"


def extract(job):
    meta, tiles = job
    path = Path("/source/images")/(meta["scene"]+".tif")
    require([path.stat().st_size, path.stat().st_mtime_ns] == meta["stat"][:2], "Original scene changed")
    output = []
    with rasterio.Env(GDAL_CACHEMAX=48000000, GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(path) as src:
            require(grid(src) == meta["image"] and src.dtypes == ("uint8",)*4, "Grid or bands changed")
            for t in tiles:
                b = src.read([3, 2, 1, 4], window=Window(t["x"], t["y"], 512, 512), masked=False)
                rgb, band = b[:3].transpose(1, 2, 0), b[3]
                require(hashlib.sha256(rgb.tobytes()).hexdigest() == t["sha256"], "RGB pixel mismatch")
                out = ROOT/t["split"]/(Path(t["image"]).stem+".png")
                Image.fromarray(band).save(out)
                output.append(dict(image=t["image"].replace("tiles/", "areas/"), rgb=t["sha256"],
                                   path=str(out.relative_to(ROOT)), sha=checksum(out),
                                   minimum=int(band.min()), maximum=int(band.max()), mean=float(band.mean()),
                                   sd=float(band.std()), distinct=int(len(np.unique(band))),
                                   equal_red=bool(np.array_equal(band, b[0]))))
    return output


def stage():
    require(not (ROOT/"audit.json").exists(), "NIR sidecars already staged")
    require(checksum(LAND/"land.json") == SOURCE and checksum(DATA/TRAIN) == DIGESTS["diverse"], "Split drift")
    check_val(DATA, VALID)
    records = [parse(p) for p in sorted((SCENES/"index").glob("*.json"))]
    require(len(records) == 186, "Original scene collection changed")
    groups = split_scenes(records)
    work = defaultdict(list)
    for part, entries in parse(LAND/"land.json").items():
        (ROOT/part).mkdir(parents=True, exist_ok=True)
        for batch in entries:
            for t in batch:
                require(groups[t["scene"]] == (part, t["group"]) and t["split"] == part, "Spatial split drift")
                work[t["scene"]].append(t)
    jobs = [(m, work[m["scene"]]) for m in records if m["scene"] in work]
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, batch in enumerate(pool.map(extract, jobs), 1):
            rows.extend(batch)
            if i % 20 == 0:
                print("scenes", i, "/", len(jobs), "crops", len(rows), flush=True)
    require(len(rows) == len({r["rgb"] for r in rows}) == 3300, "Unexpected number of crops")
    summary = {}
    for part, file, expected in (("train", TRAIN, 2800), ("val", VAL, 500)):
        items = {r["image"]: r for r in rows if r["path"].startswith(part+"/")}
        keys = [r["images"][0] for r in read(DATA/file) if r["dataset"] == "land-cover-v2"]
        require(set(items) == set(keys) and len(items) == expected and len(keys) == 2*expected,
                "Unexpected broad image set")
        index = ROOT/(part+".json")
        atomic(index, json.dumps(items, sort_keys=True))
        summary[part] = dict(n=len(items), sha=checksum(index), scenes=len({r["scene"] for job in jobs
                            for r in job[1] if r["split"] == part}),
                            constant=sum(r["minimum"] == r["maximum"] for r in items.values()),
                            binary=sum(r["distinct"] <= 2 for r in items.values()),
                            copied=sum(r["equal_red"] for r in items.values()),
                            median_sd=float(np.median([r["sd"] for r in items.values()])))
    print(summary, flush=True)
    require(all(s["binary"] == s["copied"] == 0 for s in summary.values()), "Inspect anomalous NIR images")
    atomic(ROOT/"audit.json", json.dumps(summary, indent=2))


def verify(part):
    require(part in ("train", "val"), "Bad NIR split")
    path = ROOT/(part+".json")
    require(checksum(path) == parse(ROOT/"audit.json")[part]["sha"], "Changed NIR index")
    assets = parse(path)
    for key, entry in assets.items():
        require(entry["image"] == key and Path(entry["path"]).parent == Path(part) and
                checksum(ROOT/entry["path"]) == entry["sha"], "Changed NIR asset")
        with Image.open(DATA/key) as im:
            require(hashlib.sha256(im.tobytes()).hexdigest() == entry["rgb"], "Changed RGB reference")
    print(part, "verified", len(assets), flush=True)


if __name__ == "__main__":
    if "verify" in sys.argv:
        verify("train")
        verify("val")
    else:
        stage()
