"""Fixed FLUX input-order and draft-latent controls on the existing 178-image cohort."""
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from qwen_rs.diagnostics import scores
from scripts import flux_draft as draft, flux_alignment as align, flux_guidance as guide
from scripts.extension_scores import FIELDS, paired_masks
from scripts.flux_guidance_smoke import OUT, guard, setup
from scripts.map_data import SAT, SAT_SHA, LABELS, paint, rgb, target, save_png, write
from scripts.map_flux import FluxMaps, colors
from scripts.night import checksum, parse, require
from scripts.sam_panel import evaluate, ratio, url


SOURCE = "7ca7a41016b0e4ebe1220da519cddcaf8a7c8419c687eb1e579e11d2bda57faa"
PARENT = "539af25bf3a2be66b7a7120e84524211ad3f01b0ec5e7bc49dbfb1717df2c62c"
CONTROLS = ("edge","local","raw","guarded")
ARMS = (*CONTROLS,*guide.ARMS,*(s+"_guard" for s in guide.ARMS),"rotated")
PAIRS = (("edge","vae"),("raw","first"),("first","anchored"),("vae","anchored"),
         ("edge","anchored"),("guarded","first_guard"),("first_guard","anchored_guard"),
         ("vae_guard","anchored_guard"),("edge","anchored_guard"),("local","anchored_guard"),
         ("rotated","anchored_guard"))


def plan():
    smoke = parse(OUT/"smoke.json")
    trace = smoke["results"]["anchored"]["trace"]
    require(smoke["spec"]["config"]==setup() and len(trace)==guide.STEPS and
            smoke["results"]["first"]["trace"]==trace,"Unverified generation pilot")
    require(checksum(align.OUT/"audit.json")==PARENT==parse(align.OUT/"verified.json")["audit"] and
            checksum(draft.OUT/"audit.json")==SOURCE==parse(align.OUT/"audit.json")["config"]["source"],
            "Unexpected previous studies")
    return dict(config=setup(),smoke=checksum(OUT/"smoke.json"),trace=trace,arms=list(ARMS),
                contrasts=[list(x) for x in PAIRS],val=SAT_SHA,n=200,unique=178,threads=12,
                source=SOURCE,alignment=PARENT,code={s:checksum(Path(s)) for s in (
                    "scripts/flux_guidance_trial.py","scripts/flux_alignment.py","scripts/flux_draft.py",
                    "scripts/map_flux.py","scripts/map_data.py","scripts/sam_panel.py",
                    "scripts/extension_scores.py","qwen_rs/diagnostics.py")})


def load(folder,tile,digest):
    path = folder/(tile+".png")
    meta = folder/(tile+".json")
    require(parse(meta)==dict(plan=digest,arm=folder.name,tile=tile,sha=checksum(path)),
            "Changed generation")
    with Image.open(path) as src:
        result = np.array(src)
    require(result.shape==(512,512,3) and result.dtype==np.uint8,"Invalid generated raster")
    return result


def render(items,edge,spec,digest,new):
    index = {}
    final = OUT/"index.json"
    model = None
    for arm in guide.ARMS:
        folder = OUT/arm
        if new:
            folder.mkdir(exist_ok=True)
        files = index[arm] = {}
        for tile,queries in items.items():
            guard()
            path,meta = folder/(tile+".png"),folder/(tile+".json")
            if not meta.exists():
                require(new and not final.exists(),"Missing sealed raster")
                if model is None:
                    model = FluxMaps()
                image = rgb(SAT,queries[0][1])[0]
                result,trace = guide.generate(model,arm,image,edge(tile)["edge"])
                require(trace==([] if arm=="vae" else spec["trace"]),"Flow schedule mismatch")
                save_png(path,result)
                write(meta,dict(plan=digest,arm=arm,tile=tile,sha=checksum(path)))
            load(folder,tile,digest)
            files[tile] = checksum(meta)
            if new and not final.exists():
                write(OUT/"status.json",dict(plan=digest,arm=arm,n=len(files),total=len(items)))
                if arm!="vae" or len(files)%20==0:
                    print("Checked",arm,len(files),len(items),flush=True)
    if new and not final.exists():
        write(final,index)
    require(parse(final)==index and all(len(t)==178 for t in index.values()),"Incomplete sealed maps")
    return index


def variants(base,raws):
    """Do not pass truth or a validity grid to this function."""
    edge,local = base["edge"],base["local"]
    result = {k:base[k] for k in CONTROLS}
    distance = {}
    for arm in guide.ARMS:
        code,near = colors(raws[arm])
        distance[arm] = near
        result[arm] = code
        result[arm+"_guard"] = np.where(near&(code==local),local,edge)
        if arm=="anchored":
            result["rotated"] = np.where(near[::-1,::-1]&(code[::-1,::-1]==local),local,edge)
    require(set(result)==set(ARMS) and all(v.dtype==np.uint8 and v.shape==edge.shape and v.max()<=10
            for v in result.values()),"Wrong experiment arms")
    return result,distance


def score(items,digest,index):
    torch.set_num_threads(2)
    previous = parse(draft.OUT/"audit.json")["rows"]
    old = parse(align.OUT/"audit.json")
    seal = parse(align.OUT/"index.json")
    require(checksum(align.OUT/"index.json")==old["index"] and set(seal)==set(items) and
            parse(OUT/"index.json")==index,"Changed source maps")
    matrices = {k:np.zeros((11,11),np.int64) for k in ARMS}
    edits = defaultdict(Counter)
    counts = {k:defaultdict(Counter) for k in ARMS}
    groups = {k:defaultdict(lambda:defaultdict(Counter)) for k in ARMS}
    views = {}
    for i,(tile,queries) in enumerate(items.items(),1):
        guard()
        meta = align.OUT/(tile+".json")
        f = align.OUT/(tile+".npz")
        require(checksum(meta)==seal[tile] and checksum(f)==parse(meta)["sha"],"Different control")
        with np.load(f,allow_pickle=False) as archive:
            base = {k:archive[k] for k in CONTROLS}
        raws = {k:load(OUT/k,tile,digest) for k in guide.ARMS}
        maps,close = variants(base,raws)
        row = queries[0][1]
        y = target(SAT,row)
        valid = y!=255
        edge = maps["edge"]
        for k,p in maps.items():
            matrices[k] += np.bincount(y[valid].astype(int)*11+p[valid],minlength=121).reshape(11,11)
            changed = valid&(p!=edge)
            edits[k].update(changed=int(changed.sum()),corrected=int((changed&(p==y)).sum()),
                            damaged=int((changed&(edge==y)).sum()))
            if k in close:
                near = close[k]&valid
                edits[k].update(close=int(near.sum()),close_wrong=int((near&(p!=y)).sum()))
        for j,r in queries:
            require(r["mask"]==row["mask"] and r["group"]==row["group"] and r["split"]=="val",
                    "Changed prompt cohort")
            c = r["foreground"]
            values = evaluate({k:p==c for k,p in maps.items()},torch.from_numpy(np.where(valid,y==c,-1)),True)
            for k,v in values.items():
                counts[k][c].update(v,n=1)
                groups[k][r["group"]][c].update(v)
            if j%20==0:
                views[j] = dict(prompt=r["instruction"],first=url(raws["first"]),
                                anchored=url(raws["anchored"]),mapped=url(paint(maps["anchored"])),
                                guarded=url(paint(maps["anchored_guard"])),vae=url(paint(maps["vae"])))
        if not i%20:
            print("Scored",i,flush=True)
    require(sorted(views)==list(range(0,200,20)) and len(groups["raw"])==75,"Cohort mismatch")
    rows = {}
    for k in ARMS:
        m,e,obs = matrices[k],edits[k],counts[k]
        require(m.sum()==46646104 and all(obs[c]["n"]==20 for c in range(1,11)),
                "Missing valid pixels or queries")
        cls = [[ratio(obs[c]),scores(obs[c])["boundary_f1"]] for c in range(1,11)]
        wrong = int(m.sum()-np.trace(m))
        require(wrong==old["rows"]["edge"]["wrong"]+e["damaged"]-e["corrected"],
                "Edit total mismatch")
        result = rows[k] = dict(seven=np.mean(cls[:7],0).tolist(),ten=np.mean(cls,0).tolist(),
                                classes=dict(zip(LABELS[1:],cls)),matrix=m.tolist(),wrong=wrong,edits=e)
        if k in CONTROLS:
            require(all(result[f]==previous[k][f] for f in ("seven","ten","classes","matrix","edits")),
                    "Original score mismatch")
    cube = {k:{g:{c:[v[f] for f in FIELDS] for c,v in classes.items()} for g,classes in obs.items()}
            for k,obs in groups.items()}
    effects = paired_masks(cube,list(range(1,8)),names=ARMS,contrasts=PAIRS)
    for a,b in PAIRS:
        require(all(abs(effects[b+" − "+a][field][0]-100*(rows[b]["seven"][j]-rows[a]["seven"][j]))<1e-7
                    for j,field in enumerate(("macro","edge"))),"Wrong comparison")
    return dict(plan=digest,source=SOURCE,val=SAT_SHA,n=200,unique=178,groups=75,rows=rows,
                effects=effects,index=checksum(OUT/"index.json")),[views[j] for j in sorted(views)]


def main(task):
    require(task in ("prepare","render","score","audit"),"Unknown task")
    guard()
    with (OUT/"trial.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan()
        path = OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Changed plan")
        digest = checksum(path)
        print("Plan",digest,flush=True)
        if task=="prepare":
            return
        items,edge,_,parent = draft.prepare()
        require(parent==align.PARENT and align.sealed(items)[1]==SOURCE,"Different inputs")
        torch.set_num_threads(cfg["threads"])
        index = render(items,edge,cfg,digest,task=="render")
        if task=="render":
            return
        data,views = score(items,digest,index)
        gallery = OUT/"private-gallery.json"
        dest = OUT/"audit.json"
        if task=="score" and not dest.exists():
            write(gallery,views)
            write(dest,dict(data,gallery=checksum(gallery)))
        require(parse(gallery)==views and parse(dest)==dict(data,gallery=checksum(gallery)),
                "Different score or illustration")
        if task=="audit":
            mark = OUT/"verified.json"
            info = dict(plan=digest,audit=checksum(dest),gallery=checksum(gallery),index=data["index"])
            if not mark.exists():
                write(mark,info)
            require(parse(mark)==info,"Changed verification")
        print("Verified",checksum(dest),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
