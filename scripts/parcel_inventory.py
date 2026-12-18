"""Read-only parcel-boundary audit and candidate spatial holdout. Does not train a model."""
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.windows import transform as window_transform

from scripts.night import atomic, checksum, parse, require

SOURCE = Path("/source")
OUT = Path("runs/parcel-pilot-v1")


def split(column):
    """Hold out the west strip and exclude its immediate neighbor from both sets."""
    return "val" if column < 8 else "buffer" if column==8 else "train"


def check(row, files, aligned):
    key=row["tile_id"]
    paths=[]
    for kind,folder in (("image","images"),("label","labels")):
        rel=row[kind]
        path=SOURCE/rel
        require(rel==f"{folder}/{key}.tif" and path.resolve().is_relative_to(SOURCE)
                and path.stat().st_size==files[rel]["bytes"] and checksum(path)==files[rel]["sha256"],
                "Unexpected or changed parcel asset")
        paths.append(path)
    y,x=int(row["source_row"]),int(row["source_col"])
    col,line=int(row["grid_col"]),int(row["grid_row"])
    w,h=int(row["source_width"]),int(row["source_height"])
    require(0<w<=512 and 0<h<=512,"Invalid size")
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_CACHEMAX=32000000):
        with rasterio.open(paths[0]) as rgb,rasterio.open(paths[1]) as truth:
            require(rgb.dtypes==("uint8",)*3 and truth.dtypes==("uint8",) and truth.nodata==255 and
                    rgb.shape==truth.shape==(512,512) and rgb.crs==truth.crs==aligned.crs and
                    rgb.transform==truth.transform and
                    truth.transform.almost_equals(window_transform(Window(x,y,w,h),aligned.transform), precision=1e-10),
                    "Misaligned parcel data")
            m=truth.read(1)
            a=rgb.read()
            require(np.array_equal(rgb.dataset_mask()>0,m!=255) and
                    np.array_equal(truth.dataset_mask()>0,m!=255) and
                    np.all(m[h:,:]==255) and np.all(m[:,w:]==255),"Invalid padding or NoData")
            hist=np.bincount(m.ravel(),minlength=256)
            require(not hist[2:255].any() and hist[0]+hist[1]>0 and
                    [hist[i] for i in (0,1,255)]==[int(row[k]) for k in
                    ("background_pixels","positive_pixels","ignore_pixels")],"Label encoding changed")
            return dict(key=key,x=x,y=y,row=line,col=col,split=split(col),
                        valid=int(hist[0]+hist[1]),boundary=int(hist[1]),
                        digest=hashlib.sha256(a.tobytes()).hexdigest())


def main():
    rows=list(csv.DictReader((SOURCE/"manifest.csv").open(encoding="utf-8-sig")))
    files=parse(SOURCE/"metadata/checksums.json")
    require(len(rows)==len({r["tile_id"] for r in rows})==695,"Unexpected tile inventory")
    report=parse(SOURCE/"metadata/report.json")
    require(report["line_width_pixels"]==1 and report["stride"]==512,"Expected one-pixel boundaries")
    main_label=next(SOURCE.glob("*_label_aligned.tif"))
    require(checksum(main_label)==files[main_label.name]["sha256"],"Aligned mask changed")
    with rasterio.open(main_label) as aligned:
        require(aligned.crs.to_epsg()==4326,"Unexpected CRS")
        with ThreadPoolExecutor(3) as pool:
            tiles=list(pool.map(lambda row: check(row,files,aligned),rows))
        bounds=aligned.bounds
    require(len({(t["x"]-512*t["col"],t["y"]-512*t["row"]) for t in tiles})==1 and
            len({(t["row"],t["col"]) for t in tiles})==len(tiles),"Overlapping windows")
    require(len({t["digest"] for t in tiles})==len(tiles),"Duplicate pixels")
    for directory in ("seg-scenes-v1/index","seg-1218-v1/satellite/index"):
        indices=list((Path("/data")/directory).glob("*.json"))
        require(len(indices)==(186 if directory.startswith("seg-scenes") else 500),"Incomplete satellite pool")
        for record in indices:
            geo=parse(record)["image"]
            x,y,r,b=geo["bounds"]
            require(geo["crs"]=="EPSG:4326" and
                    (max(x,bounds.left)>=min(r,bounds.right) or max(y,bounds.bottom)>=min(b,bounds.top)),
                    "Inspect satellite footprint overlap")
    summary={}
    for part in ("all","train","val","buffer"):
        selected=[t for t in tiles if part=="all" or t["split"]==part]
        summary[part]=dict(n=len(selected), positive=sum(t["boundary"]>0 for t in selected),
                           valid=sum(t["valid"] for t in selected), boundary=sum(t["boundary"] for t in selected),
                           full=sum(t["valid"]==512**2 for t in selected),
                           below_half=sum(t["valid"]<512**2//2 for t in selected))
    OUT.mkdir(exist_ok=True,parents=True)
    result=OUT/"candidate.json"
    payload=dict(summary=summary,tiles=tiles,manifest=checksum(SOURCE/"manifest.csv"))
    if result.exists():
        require(parse(result)==payload,"Different parcel source, choose a new version")
    else:
        atomic(result,json.dumps(payload,sort_keys=True))
    print(summary,flush=True)


if __name__=="__main__":
    main()
