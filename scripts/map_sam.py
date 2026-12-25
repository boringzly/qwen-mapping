"""Offline, training-only SAM 3.1 boundary agreement. Never rewrite class labels."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch

from scripts.map_data import DATA, DIGEST, ROOT, key, training, validation, rgb, target, save_png, write
from scripts.night import checksum, parse, require
from scripts.sam31 import Sam31, WEIGHT, normalized_box
from scripts.sam_refine import iou

DEST=ROOT/"teacher"
PARTS=6
COUNT=4096


def candidates(y):
    regions=[]
    for label in range(1,11):
        ids,_=ndi.label(y==label,structure=np.ones((3,3)))
        sizes=np.bincount(ids.ravel())
        for n,sl in enumerate(ndi.find_objects(ids),1):
            area=int(sizes[n])
            if 64<=area<=.60*y.size:
                regions.append((area,label,sl,n,ids))
    # Interleave classes before filling remaining slots with the largest components.
    seen=set()
    ranked=[]
    for area,label,sl,n,ids in sorted(regions,key=lambda v:-v[0]):
        ranked.append((label in seen,area,sl,n,ids))
        seen.add(label)
    for _,_,(a,b),n,ids in sorted(ranked,key=lambda v:(v[0],-v[1]))[:6]:
        h,w=y.shape
        yield ids==n,normalized_box((max(0,b.start-3),max(0,a.start-3),min(w,b.stop+3),min(h,a.stop+3)),w,h)


def band(mask):
    return ndi.maximum_filter(mask,3) & ~ndi.minimum_filter(mask,3)


def agreement(y,region,mask):
    safe=ndi.minimum_filter(y!=255,5)
    return safe & band(region) & ndi.maximum_filter(band(mask),5)


@torch.inference_mode()
def infer(net,image,y):
    items=list(candidates(y))
    result=np.zeros_like(y,bool)
    accept=0
    if items:
        with torch.autocast("cpu",dtype=torch.bfloat16):
            state=net.proc.set_image(Image.fromarray(image))
            for region,box in items:
                net.proc.reset_all_prompts(state)
                out=net.proc.add_geometric_prompt(box=box,label=True,state=state)
                masks,scores=net._read(out,y.shape)
                if not len(masks):
                    continue
                j=max(range(len(scores)),key=lambda i:iou(masks[i],region)*float(scores[i]))
                if scores[j]>=.65 and iou(region,masks[j])>=.55:
                    result |= agreement(y,region,masks[j])
                    accept+=1
    return result.astype(np.uint8),len(items),accept


def protocol():
    return dict(weights=WEIGHT,dataset=DIGEST,count=COUNT,parts=PARTS,
                code={f:checksum(Path(__file__).with_name(f+".py")) for f in ("map_sam","map_data","sam31")})


def run(part):
    tr=training("land")
    validation("land",tr)
    tr=tr[:COUNT]
    if part=="prepare":
        require(not DEST.exists(),"Existing teacher")
        DEST.mkdir(parents=True)
        write(DEST/"plan.json",protocol())
        return
    require(parse(DEST/"plan.json")==protocol(),"Different teacher")
    if part=="publish":
        records={}
        for j in range(PARTS):
            items=parse(DEST/f"worker{j}.json")
            require(set(items)=={key(r) for r in tr[j::PARTS]},"Incomplete teacher shard")
            records.update(items)
        require(len(records)==COUNT and all(checksum(DEST/(k+".png"))==v["sha"] for k,v in records.items()),
                "Evidence changed")
        summary={k:sum(x[k] for x in records.values()) for k in ("pixels","accepted","proposed")}
        summary["nonempty"]=sum(bool(x["pixels"]) for x in records.values())
        require(summary["nonempty"]>0,"No evidence")
        write(DEST/"index.json",records)
        write(DEST/"checked.json",dict(**summary,sha=checksum(DEST/"index.json"),plan=protocol()))
        print("Verified",summary,flush=True)
        return
    part=int(part)
    require(0<=part<PARTS and not (DEST/f"worker{part}.json").exists(),"Already finished")
    net=Sam31()
    records={}
    for r in tr[part::PARTS]:
        k=key(r)
        path=DEST/(k+".png")
        meta=path.with_suffix(".json")
        if not meta.exists():
            img=rgb(DATA,r)[0]
            y=target(DATA,r)
            a,n,h=infer(net,img,y)
            save_png(path,a)
            write(meta,dict(sha=checksum(path),pixels=int(a.sum()),proposed=n,accepted=h))
        record=parse(meta)
        require(record["sha"]==checksum(path),"Evidence hash mismatch")
        records[k]=record
        if len(records)==1 or len(records)%20==0:
            print("Verified",part,len(records),"with evidence",sum(x["pixels"]>0 for x in records.values()),flush=True)
    write(DEST/f"worker{part}.json",records)


if __name__=="__main__":
    run(sys.argv[1])
