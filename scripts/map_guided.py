"""20 fixed prompts. Edit Qwen's own mask, with no training example in the context."""
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from qwen_rs.diagnostics import scores
from qwen_rs.experts import land_query
from scripts.map_data import ROOT, save_png, write
from scripts.map_flux import FluxMaps, REVISION, NAMES
from scripts.map_panel import ORDER, SAM, PANEL, QWEN, load, stream, prior_path, evaluate, ratio
from scripts.night import checksum, require, parse

OUT=ROOT/"guided"
IDS=ORDER[:20]


def decode_binary(raw):
    require(raw.shape[-1]==3 and raw.dtype==np.uint8,"Expected a color image")
    return raw.mean(axis=-1)>=127.5,(raw.min(axis=-1)>=207)|(raw.max(axis=-1)<=48)


def edits(base,pred,y):
    ok=y>=0
    changed=ok & (base!=pred)
    right=pred==(y>0)
    return dict(corrected=int((changed&right).sum()),damaged=int((changed&~right).sum()),valid=int(ok.sum()))


@torch.inference_mode()
def refine(flux,rgb,base,label):
    prompt=("Image 1 is a satellite photo. Image 2 is its approximate binary segmentation mask for "
            +NAMES[label]+". Correct mask errors using the visible boundaries of "+NAMES[label]+
            " in Image 1. Preserve the exact pixel positions. Return only a binary mask registered to "
            "Image 1. Pure white for "+NAMES[label]+", pure black everywhere else. No legend, text or shading.")
    if label not in flux.prompts:
        flux.prompts[label]=flux.pipe.encode_prompt(prompt=prompt,device=flux.device)[0]
    images=[Image.fromarray(rgb),Image.fromarray(base.astype(np.uint8)*255).convert("RGB")]
    out=flux.pipe(image=images,prompt_embeds=flux.prompts[label],width=512,height=512,num_inference_steps=4,
                  guidance_scale=1.,generator=torch.Generator("cpu").manual_seed(1225))
    return np.asarray(out.images[0].convert("RGB"))


def score(i,s,raw):
    z,route=load(i,s)
    base=z>=0
    require(route=="segment" and z.shape==raw.shape[:2]==(512,512),"Different panel or output")
    label=land_query(s["prompt"])
    require(label==i//20+1,"Changed class order")
    pred,valid=decode_binary(raw)
    # The generated mask is scored in full. Also score edits restricted to uncertain logits.
    restricted=np.where(valid&(np.abs(z)<.75),pred,base)
    y=s["target"][0,0]
    masks=dict(base=base,guided=pred,restricted=restricted)
    counts=evaluate(masks,y,True)
    ref=parse(SAM/"cases"/f"{i}.counts.json")
    require(ref["prior"]==checksum(prior_path(i)) and ref["metrics"]["base"]==counts["base"],"Prior mismatch")
    effects={k:edits(base,m,y.numpy()) for k,m in masks.items()}
    for k,c in counts.items():
        require(c["fp"]+c["fn"]==counts["base"]["fp"]+counts["base"]["fn"]
                +effects[k]["damaged"]-effects[k]["corrected"],"Inconsistent edit counts")
    return dict(label=label,index=i,counts=counts,effects=effects)


def summary(rows):
    require([r["index"] for r in rows]==IDS and Counter(r["label"] for r in rows)==dict.fromkeys(range(1,11),2),
            "Unpaired pilot")
    results={}
    for name in ("base","guided","restricted"):
        cls=[]
        for j in range(1,11):
            c=Counter()
            for r in rows:
                if r["label"]==j:
                    c.update(r["counts"][name])
            cls.append((ratio(c),scores(c)["boundary_f1"]))
        result=sum((Counter(r["effects"][name]) for r in rows),Counter())
        results[name]=dict(seven=np.mean(cls[:7],axis=0).tolist(),ten=np.mean(cls,axis=0).tolist(),
                           corrected=result["corrected"],damaged=result["damaged"],valid=result["valid"])
    return results


def run():
    plan=dict(panel=PANEL,parent=QWEN,flux=REVISION,ids=IDS,code={f:checksum(Path(f))
              for f in ("scripts/map_guided.py","scripts/map_flux.py","scripts/map_panel.py","scripts/sam_panel.py")})
    manifest=OUT/"plan.json"
    if manifest.exists():
        require(parse(manifest)==plan,"Changed guided protocol")
    else:
        write(manifest,plan)
    result=OUT/"progress.json"
    if result.exists() and parse(result).get("rows"):
        return
    samples={}
    for i,s in stream():
        if i>max(IDS):
            break
        if i in IDS:
            samples[i]=s
    flux=None
    records={}
    for i in IDS:
        require(not (ROOT/"stop").exists(),"Paused")
        s=samples[i]
        path=OUT/f"{i}.png"
        mark=OUT/f"{i}.json"
        if not mark.exists():
            if flux is None:
                flux=FluxMaps()
            z,route=load(i,s)
            require(route=="segment" and z.shape==(512,512),"Unexpected inputs")
            rgb=s["native"][0].permute(1,2,0).contiguous().numpy()
            raw=refine(flux,rgb,z>=0,land_query(s["prompt"]))
            save_png(path,raw)
            write(mark,dict(sha=checksum(path),prior=checksum(prior_path(i))))
        records[i]=parse(mark)
        require(records[i]==dict(sha=checksum(path),prior=checksum(prior_path(i))),"Changed generation")
        write(result,dict(n=len(records),parent=QWEN,flux=REVISION,plan=checksum(manifest)))
        print("Checked",i,len(records),flush=True)
    rows=[]
    for i in IDS:
        path=OUT/f"{i}.png"
        require(records[i]["sha"]==checksum(path),"Changed output before scoring")
        rows.append(score(i,samples[i],np.asarray(Image.open(path))))
    write(OUT/"metrics.json",rows)
    data=dict(n=len(rows),parent=QWEN,flux=REVISION,plan=checksum(manifest),rows=summary(rows),
              metrics=checksum(OUT/"metrics.json"))
    write(result,data)
    print(data,flush=True)


if __name__=="__main__":
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
