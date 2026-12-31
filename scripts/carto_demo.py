"""Validate released 4B geometry on held-out images. Only aggregate checks may leave this host."""
import base64
from io import BytesIO
import json
from types import SimpleNamespace

from PIL import Image
import numpy as np
import torch

from qwen_rs.runtime import open_checkpoint
from qwen_rs.raster_predict import generate
from scripts.carto_pilot import ROOT,pilot,selection,score
from scripts.raster_cache import PROMPT
from scripts.map_data import checksum,write,require
from scripts.night import parse


def decode(uri):
    return Image.open(BytesIO(base64.b64decode(uri.split(",")[1])))


def compact(trial):
    summary=parse(trial/"summary.json")
    require(summary["counts"]==checksum(trial/"counts.json") and
            summary["gallery"]==checksum(trial/"private.json"),"Pilot files changed")
    gallery=parse(trial/"private.json")
    for k,arms in parse(trial/"counts.json").items():
        if not any(arms.values()):
            continue
        for n,rows in arms.items():
            require(score(rows)==summary["results"][k][n] and
                    rows==[r["counts"][n] for r in gallery if r["kind"]==k],"Pilot scores changed")
    for row in gallery:
        for i,src in enumerate(row["source"]):
            buf=BytesIO()
            decode(src).save(buf,"JPEG",quality=88)
            row["source"][i]="data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode()
    write(trial/"web.private.json",gallery)
    print("web",checksum(trial/"web.private.json"),flush=True)
    return gallery


def run():
    import sys
    roof="--roof" in sys.argv
    trial=ROOT/("roof" if roof else "dedicated" if "--dedicated" in sys.argv else "trial")
    gallery=compact(trial)
    torch.set_num_threads(2)
    device=torch.device("cpu")
    net,meta=open_checkpoint(trial/"final",device)
    torch.set_num_threads(16)
    import rasterio
    report={}
    for index in ((2,) if roof else (4,1,24,17)):
        record=gallery[index]
        if index<16:
            base,r=pilot()[16+(index if roof else index//2)]
        else:
            base,r,_=selection()[24+index-16]
        k=record["kind"]
        prompt=PROMPT if k=="land" else record["prompt"]
        a=SimpleNamespace(vector=True,map_steps=None,prompt=prompt,images=[base/p for p in r["images"]],out=trial/k)
        if not (a.out/"result.json").exists():
            generate(net,a,meta,768,device,{})
        data=parse(a.out/"result.json")
        with rasterio.open(a.out/"map.tif") as ds:
            pred=ds.read(1)==(6 if k=="land" else 1)
        mismatch=int((pred!=(np.array(decode(record["pred"]["shape"]))>0)).sum())
        vectors=data["vectors"]
        for layer in ("polygons","segments"):
            rec=vectors[layer]
            require(len(parse(a.out/rec["file"])["features"])==rec["count"],"Vector count differs")
        report[k]=dict(disagree=mismatch,lines=vectors["segments"]["count"],expected=len(record["lines"]),
                       polygons=vectors["polygons"]["count"])
        print("test",k,report[k],flush=True)
    write(trial/"replay.json",report)
    require(all(not d["disagree"] and d["lines"]==d["expected"] for d in report.values()),"Replay differs")


if __name__=="__main__":
    run()
