"""Re-score the small held-out set from saved weights and publish native-resolution previews locally."""
import base64
from io import BytesIO

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from qwen_rs.raster import RasterHead
from qwen_rs.raster_predict import LAND_COLORS,CHANGE_COLORS
from scripts.raster_cache import CACHE,SHA,PROMPT,selection
from scripts.raster_geometry import geometry,summarize
from scripts.raster_scores import aggregate,binary_counts,changes,counts
from scripts.map_data import checksum,key,require,rgb,write
from scripts.night import parse


def png(x):
    buf=BytesIO()
    Image.fromarray(x).save(buf,format="PNG",compress_level=3)
    return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()


def render(y,task):
    colors=LAND_COLORS if task=="segment" else CHANGE_COLORS
    table=np.zeros((256,3),np.uint8)
    table[:len(colors)]=colors
    table[255]=[91,66,97]
    return png(table[y.numpy().astype(np.uint8)])


@torch.no_grad()
def export():
    torch.set_num_threads(4)
    manifest=parse(CACHE/"manifest.json")
    require(manifest["parent"]==SHA and manifest["prompt"]==PROMPT,"Wrong feature capture")
    items=selection()
    cases=[]
    report={}
    for study,folder in (("plain",CACHE),("geometry",CACHE/"geometry"),("rollout",CACHE/"rollout")):
        meta=parse(folder/"summary.json")
        require(meta["parent"]==SHA and meta["manifest"]==checksum(CACHE/"manifest.json")
                and meta["counts"]==checksum(folder/"counts.json"),"Mismatched pilot")
        nets={}
        for k in ("onepass","categorical"):
            f=folder/(k+".safetensors")
            require(meta["models"][k]["sha"]==checksum(f),"Changed weights")
            net=RasterHead(k)
            net.load_state_dict(load_file(str(f)),strict=True)
            nets[k]=net.eval()
        totals={k:dict(land=[],cd=[],change=[],segment=[]) for k in meta["results"]}
        j=0
        for i,(root,r,band) in enumerate(items):
            if r["split"]!="val":
                continue
            f=CACHE/f"{i:02d}.safetensors"
            require(manifest["items"][i]==dict(split="val",task=r["task"],band=band,key=key(r),sha=checksum(f)),
                    "Holdout drift")
            cached=load_file(str(f))
            x=[cached[k] for k in ("prior","features","rgb")]
            c=nets["categorical"].condition(*x)
            end,first=nets["categorical"].sample(c)
            direct=nets["onepass"]
            pred=dict(expanded=c[1],onepass=direct.sample(direct.condition(*x))[0],first=first,categorical=end)
            task=r["task"]
            y=cached["truth"][0]
            if study=="plain":
                cases.append(dict(task=task,band=band,prompt=PROMPT if task=="segment" else r["instruction"],
                                  images=[png(im) for im in rgb(root,r)],truth=render(y,task),pred={}))
            for k,z in pred.items():
                p=z[0].argmax(0) if task=="segment" else (z[0,1]>=z[0,0]).long()
                if task=="segment":
                    totals[k]["land"].append(counts(y,p))
                else:
                    totals[k]["cd"].append(binary_counts(y,p))
                totals[k][task].append(geometry(y,p,task=="segment"))
                if k=="expanded" or study=="rollout" or k=="categorical":
                    name=study if k=="categorical" else k
                    cases[j]["pred"][name]=render(p,task)
            j+=1
        require(j==12,"Wrong panel")
        for k,v in totals.items():
            result=meta["results"][k]
            require(result["land"]==aggregate(v["land"]) and result["change"]==changes(v["cd"]),"Score drift")
            contours={t:summarize(v[t]) for t in ("change","segment")}
            require(result.get("geometry",contours)==contours,"Wrong boundaries")
            result["geometry"]=contours
        report[study]=meta
        print(study,"all 12 held-out cases checked",flush=True)
    dest=CACHE/"native.private.json"
    write(dest,cases)
    write(CACHE/"verified.json",dict(studies=report,gallery=checksum(dest)))
    print("Summary",checksum(CACHE/"verified.json"),flush=True)


if __name__=="__main__":
    export()
