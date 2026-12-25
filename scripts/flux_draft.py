"""Edit a predicted land map with FLUX.2, scoring only after all generations are sealed."""
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from qwen_rs.diagnostics import scores
from scripts import land_pyramid as pyramid, map_geometry as geometry, pyramid_predict as source
from scripts.land_detail_audit import checked
from scripts.map_data import ROOT, SAT, SAT_SHA, LABELS, training, validation, key, paint, rgb, target, write, save_png
from scripts.map_flux import FluxMaps, LEGEND, REVISION, colors
from scripts.night import checksum, parse, require
from scripts.sam_panel import evaluate, ratio, url

OUT = ROOT/"flux-draft"
ARCHIVE = ROOT/"flux"
OLD = "3749ae5da545f7f08c5d0587a049d37609f1fec38c53e0dc04b2e31dd492f0ef"
SHARDS = ("f2994a7af834099b10e011b9fefc3d543dcfb69c6fd3d720363abf29d949909a",
          "dbd47f55d0142e46327ac9a7aba9fb14b88eb5ee6817ae5ad1f39c22cfa72664")
RADIUS,SEED,THREADS = 4,1225,12
ARMS = ("edge","joint","local","raw","guarded")
PROMPT = ("Image 1 is a satellite photograph. Image 2 is a draft semantic map of that exact "
          "photograph. Return just the corrected map. Keep the same extent, orientation, scale "
          "and pixel grid as both inputs. Align land boundaries with Image 1. Preserve all "
          "already correct regions of Image 2. Use only these solid sRGB colors: "+LEGEND+
          ". No borders, symbols, text, shadows, shading or photographic texture.")


def guard():
    require(not torch.cuda.is_available() and shutil.disk_usage(ROOT).free>150*1024**3 and
            not any((d/"stop").exists() for d in (ROOT,OUT,ARCHIVE,pyramid.OUT)), "Paused or low disk")


def prepare():
    guard()
    _,rows = validation("land",training("land"))
    lookup = {(key(r),r["foreground"]):r for r in rows}
    require(len(lookup)==1000 and checksum(ARCHIVE/"summary.json")==OLD and
            checksum(pyramid.OUT/"audit.json")==source.AUDIT, "Changed panel")
    records = {}
    for j,sha in enumerate(SHARDS):
        path = ARCHIVE/f"worker{j}.json"
        require(checksum(path)==sha,"Changed archive index")
        for n,h in parse(path).items():
            i = int(n)
            path = ARCHIVE/f"{i}.counts.json"
            require(checksum(path)==h and i not in records,"Mismatched archived generation")
            rec = parse(path)
            require(i==rec["index"] and rec["label"]==i//20+1,"Changed class")
            records[i] = lookup[rec["tile"],rec["label"]]
    require(set(records)==set(range(200)),"Incomplete prompt list")
    # The order is fixed. The 22 extra instructions do not cause extra generations.
    items = defaultdict(list)
    for k in range(20):
        for i in range(k,200,20):
            items[key(records[i])].append((i,records[i]))
    require(len(items)==178,"Wrong image count")
    edge,_ = checked(pyramid,lambda _:pyramid.Pyramid(),pyramid.STEPS,source.PLAN)
    joint,_ = checked(pyramid.fusion,pyramid.fusion.Fusion,pyramid.fusion.STEPS,pyramid.PARENT_PLAN)
    config = dict(val=SAT_SHA,archive=OLD,shards=list(SHARDS),parent=source.AUDIT,flux=REVISION,
                  draft=source.WEIGHTS,prompt=PROMPT,seed=SEED,threads=THREADS,steps=4,arms=list(ARMS),
                  radius=RADIUS,palette_distance=48,unique=len(items),n=200,code={p:checksum(Path(p)) for p in (
                    "scripts/flux_draft.py","scripts/map_flux.py","scripts/map_geometry.py","scripts/map_data.py",
                    "scripts/sam_panel.py","qwen_rs/diagnostics.py")})
    path = OUT/"plan.json"
    if not path.exists():
        write(path,config)
    require(parse(path)==config,"Changed draft protocol")
    return items,edge,joint,checksum(path)


@torch.inference_mode()
def generate(model,image,draft):
    require(image.shape==(512,512,3) and image.dtype==np.uint8 and draft.shape==(512,512),
            "Expected native-size photo and draft")
    if PROMPT not in model.prompts:
        model.prompts[PROMPT] = model.pipe.encode_prompt(prompt=PROMPT,device=model.device)[0]
    result = model.pipe(image=[Image.fromarray(image),Image.fromarray(paint(draft))],
                        prompt_embeds=model.prompts[PROMPT],width=512,height=512,num_inference_steps=4,
                        guidance_scale=1.,generator=torch.Generator("cpu").manual_seed(SEED))
    out = np.array(result.images[0].convert("RGB"))
    require(out.shape==image.shape,"Generator changed resolution")
    return out


def variants(edge,joint,raw):
    """Matched no-generator control and a constrained, two-candidate choice at each pixel."""
    require(edge.shape==joint.shape==raw.shape[:2] and edge.dtype==joint.dtype==np.uint8 and
            edge.max()<=10 and joint.max()<=10,"Different draft grids")
    code,close = colors(raw)
    local = np.zeros_like(edge,bool)
    for label in np.unique(joint):
        local |= (joint==label) & ndimage.maximum_filter(edge==label,2*RADIUS+1,mode="constant")
    # If the generation disagrees with both experts or invents a distant object, retain the draft.
    choose = local & close & (code==joint)
    return dict(edge=edge,joint=joint,local=np.where(local,joint,edge),raw=code,
                guarded=np.where(choose,joint,edge)),close


def verify_raw(tile,plan):
    path = OUT/(tile+".png")
    meta = OUT/(tile+".json")
    require(parse(meta)==dict(plan=plan,tile=tile,sha=checksum(path)),"Unverified generation")
    with Image.open(path) as src:
        image = np.array(src)
    require(image.shape==(512,512,3) and image.dtype==np.uint8,"Wrong generation")
    return image


def render(items,edge,plan):
    model = None
    index = {}
    for tile,queries in items.items():
        guard()
        path = OUT/(tile+".png")
        meta = OUT/(tile+".json")
        if not meta.exists():
            require(not (OUT/"index.json").exists(),"Missing sealed output")
            if model is None:
                model = FluxMaps()
            image = rgb(SAT,queries[0][1])[0]
            save_png(path,generate(model,image,edge(tile)["edge"]))
            write(meta,dict(plan=plan,tile=tile,sha=checksum(path)))
        verify_raw(tile,plan)
        index[tile] = checksum(meta)
        write(OUT/"status.json",dict(plan=plan,n=len(index),total=len(items)))
        print("Checked generation",len(index),len(items),flush=True)
    if not (OUT/"index.json").exists():
        write(OUT/"index.json",index)
    require(index==parse(OUT/"index.json"),"Changed raw outputs")


def score(items,edge,joint,plan):
    torch.set_num_threads(2)
    path = OUT/"index.json"
    marks = parse(path)
    require(set(marks)==set(items) and len(marks)==178,"Incomplete cohort")
    for tile in items:
        require(marks[tile]==checksum(OUT/(tile+".json")),"Changed generation marker")
        verify_raw(tile,plan)
    counts = {k:defaultdict(Counter) for k in ARMS}
    matrices = {k:np.zeros((11,11),np.int64) for k in ARMS}
    edits = {k:Counter() for k in ARMS}
    geometry_counts = {k:Counter() for k in ARMS}
    shifts = {k:[Counter() for _ in geometry.OFFSETS] for k in ARMS}
    gallery = {}
    for tile,queries in items.items():
        guard()
        raw = verify_raw(tile,plan)
        draft = edge(tile)["edge"]
        preds,close = variants(draft,joint(tile)["joint"],raw)
        y = target(SAT,queries[0][1])
        valid = y!=255
        for k,p in preds.items():
            matrices[k] += np.bincount(y[valid].astype(int)*11+p[valid],minlength=121).reshape(11,11)
            change = valid & (draft!=p)
            edits[k].update(changed=int(change.sum()),corrected=int((change & (p==y)).sum()),
                            damaged=int((change & (draft==y)).sum()))
            values,grid = geometry.measure(p,y,close if k=="raw" else None)
            geometry_counts[k].update(values)
            for dst,src in zip(shifts[k],grid,strict=True):
                dst.update(src)
        for i,r in queries:
            c = r["foreground"]
            require(r["mask"]==queries[0][1]["mask"],"Different targets on one image")
            obs = evaluate({k:p==c for k,p in preds.items()},torch.from_numpy(np.where(valid,y==c,-1)),True)
            for k,values in obs.items():
                counts[k][c].update(values,n=1)
            if i%20==0:
                gallery[i] = dict(prompt=r["instruction"],image=url(rgb(SAT,r)[0]),truth=url(paint(y)),raw=url(raw),
                                  draft=url(paint(draft)),mapped=url(paint(preds["raw"])),
                                  guarded=url(paint(preds["guarded"])))
    report = {}
    for k in ARMS:
        stats = counts[k]
        require(all(stats[c]["n"]==20 for c in range(1,11)),"Wrong category total")
        cls = [[ratio(stats[c]),scores(stats[c])["boundary_f1"]] for c in range(1,11)]
        m = matrices[k]
        iou = np.diag(m)/np.maximum(1,m.sum(0)+m.sum(1)-np.diag(m))
        total = geometry_counts[k]
        require(total["wrong"]==geometry_counts["edge"]["wrong"]+edits[k]["damaged"]-edits[k]["corrected"]
                and total["wrong"]==m.sum()-np.trace(m),"Edit totals do not reconcile")
        report[k] = dict(seven=np.mean(cls[:7],axis=0).tolist(),ten=np.mean(cls,axis=0).tolist(),
                         classes=dict(zip(LABELS[1:],cls)),dense=float(iou[1:].mean()),matrix=m.tolist(),
                         geometry=total,offset_f1=[scores(v)["boundary_f1"] for v in shifts[k]],edits=edits[k])
    require(sorted(gallery)==list(range(0,200,20)),"Missing gallery")
    return dict(plan=plan,archive=OLD,val=SAT_SHA,index=checksum(path),n=200,unique=len(items),rows=report,
                offsets=[list(s) for s in geometry.OFFSETS]),[gallery[i] for i in sorted(gallery)]


def main(task):
    require(task in ("prepare","run","audit"),"Expected prepare, run or audit")
    torch.set_num_threads(THREADS)
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        items,edge,joint,plan = prepare()
        print("Verified input",plan,len(items),flush=True)
        if task=="prepare":
            return
        final = OUT/"audit.json"
        if task=="run" and not final.exists():
            render(items,edge,plan)
        summary,images = score(items,edge,joint,plan)
        gallery = OUT/"private-gallery.json"
        if task=="run" and not final.exists():
            write(gallery,images)
            write(final,dict(summary,gallery=checksum(gallery)))
        require(parse(gallery)==images and parse(final)==dict(summary,gallery=checksum(gallery)),
                "Different generated map summary")
        print("Verified report",checksum(final),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
