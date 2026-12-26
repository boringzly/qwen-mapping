"""Post-process only the sealed FLUX.2 same-image outputs. No training or generation."""
from collections import Counter,defaultdict
import fcntl
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy import ndimage
import torch

from qwen_rs import map_alignment as alignment
from qwen_rs.diagnostics import scores
from scripts import flux_draft as draft
from scripts.extension_scores import FIELDS,paired_masks
from scripts.map_data import ROOT, SAT, SAT_SHA, LABELS, PALETTE, write, target, paint
from scripts.night import checksum, parse, require
from scripts.sam_panel import evaluate, ratio, url


OUT = ROOT/"flux-alignment"
PARENT = "2498383ecbc774c2347be2e908bfa3e0133c92acd85df47697bac910c4ef0e4d"
CONTROLS = ("edge","local","raw","guarded")
ARMS = (*CONTROLS,"registered","recolor","semantic","shift_guard","corrected","rotated")
PAIRS = (("raw","registered"),("registered","recolor"),("recolor","semantic"),("raw","semantic"),
         ("guarded","shift_guard"),("shift_guard","corrected"),("guarded","corrected"),
         ("local","corrected"),("edge","corrected"),("rotated","corrected"))


def guard():
    draft.guard()
    require(not (OUT/"stop").exists(),"Stopped alignment study")


def spec():
    require(checksum(draft.OUT/"plan.json")==PARENT,"Unexpected draft plan")
    return dict(val=SAT_SHA,n=200,unique=178,parent=PARENT,
                arms=list(ARMS),contrasts=[list(x) for x in PAIRS],scipy=scipy.__version__,
                settings={k:getattr(alignment,k) for k in ("RADIUS","MIN_MASS","MIN_GAIN","MIN_MATCH",
                                                            "COLOR_RADIUS","MIN_SUPPORT")},
                code={k:checksum(Path(k)) for k in ("qwen_rs/map_alignment.py","scripts/flux_alignment.py",
                        "scripts/flux_draft.py","scripts/map_geometry.py","scripts/extension_scores.py",
                        "scripts/map_data.py","scripts/map_flux.py","qwen_rs/diagnostics.py","scripts/sam_panel.py")})


def sealed(items):
    path = draft.OUT/"audit.json"
    a = parse(path)
    require(a["plan"]==PARENT and a["archive"]==draft.OLD and a["val"]==SAT_SHA and
            a["unique"]==len(items)==178 and a["n"]==200 and
            a["index"]==checksum(draft.OUT/"index.json") and
            a["gallery"]==checksum(draft.OUT/"private-gallery.json"),"Unverified parent results")
    markers = parse(draft.OUT/"index.json")
    require(set(markers)==set(items),"Unexpected tile set")
    for tile in items:
        require(checksum(draft.OUT/(tile+".json"))==markers[tile],"Raw output descriptor changed")
    return a,checksum(path)


def predict(tile,edge,joint):
    # This stage does not receive rows, instructions, valid masks or ground truth.
    raw = draft.verify_raw(tile,PARENT)
    e = edge(tile)["edge"]
    j = joint(tile)["joint"]
    orig,close = draft.variants(e,j,raw)
    code,near = alignment.nearest(raw,PALETTE)
    require(np.array_equal(code,orig["raw"]) and np.array_equal(near,close),"Changed palette")
    maps,stats = alignment.variants(e,j,orig["local"],raw,PALETTE)
    result = {**{k:orig[k] for k in CONTROLS},**maps}
    require(tuple(result)==ARMS and all(x.dtype==np.uint8 and x.shape==(512,512) and x.max()<=10
                                      for x in result.values()),"Invalid correction")
    return result,stats


def encode(items,edge,joint,config,write_new):
    index = {}
    seal = OUT/"index.json"
    for i,tile in enumerate(items,1):
        guard()
        path = OUT/(tile+".npz")
        record = OUT/(tile+".json")
        if not record.exists() or not write_new:
            maps,stats = predict(tile,edge,joint)
            if not write_new:
                require(stats==parse(record)["stats"],"Different transform")
                with np.load(path,allow_pickle=False) as prior:
                    require(all(np.array_equal(v,prior[k]) for k,v in maps.items()),"Different registered images")
            else:
                require(not seal.exists(),"Missing sealed prediction")
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f,**maps)
                tmp.replace(path)
                write(record,dict(config=config,tile=tile,stats=stats,sha=checksum(path)))
        meta = parse(record)
        require(meta["config"]==config and meta["tile"]==tile and meta["sha"]==checksum(path),
                "Unmatched transformed map")
        index[tile] = checksum(record)
        if write_new and not seal.exists():
            write(OUT/"status.json",dict(config=config,n=i,total=len(items)))
        if i%20==0:
            print("Registered",i,flush=True)
    if write_new and not seal.exists():
        write(seal,index)
    require(parse(seal)==index,"Changed registration index")
    return index


def score(items,ref,config,index):
    require(parse(OUT/"index.json")==index and len(index)==len(items)==178,"Seal all maps before scoring")
    groups = {k:defaultdict(lambda:defaultdict(Counter)) for k in ARMS}
    matrices = {k:np.zeros((11,11),np.int64) for k in ARMS}
    counts = {k:defaultdict(Counter) for k in ARMS}
    edits = {k:Counter() for k in ARMS}
    stats = Counter()
    views = {}
    for i,(tile,queries) in enumerate(items.items(),1):
        guard()
        rec = OUT/(tile+".json")
        path = OUT/(tile+".npz")
        require(index[tile]==checksum(rec) and parse(rec)["sha"]==checksum(path),"Changed prediction")
        info = parse(rec)["stats"]
        dy,dx = info["shift"]
        stats.update(moved=int(bool(dx or dy)),distance=abs(dx)+abs(dy),swatched=int(info["swatches"]>0),
                     exchanged=int(info["swaps"]>0),**{k:v for k,v in info.items() if k!="shift"})
        with np.load(path,allow_pickle=False) as f:
            maps = dict(f)
        require(set(maps)==set(ARMS),"Missing variant")
        row = queries[0][1]
        y = target(SAT,row)
        valid = y!=255
        diff = draft.geometry.edges(y,valid)
        core = ~ndimage.maximum_filter(diff|~valid,17,mode="constant",cval=1)
        for k,p in maps.items():
            matrices[k] += np.bincount(y[valid].astype(int)*11+p[valid],minlength=121).reshape(11,11)
            change = valid&(maps["edge"]!=p)
            edits[k].update(changed=int(change.sum()),corrected=int((change&(p==y)).sum()),
                            damaged=int((change&(maps["edge"]==y)).sum()),
                            interior=int(core.sum()),interior_wrong=int((core&(p!=y)).sum()))
        for j,r in queries:
            require(r["mask"]==row["mask"] and r["group"]==row["group"] and r["split"]=="val",
                    "Wrong validation target")
            c = r["foreground"]
            values = evaluate({k:p==c for k,p in maps.items()},torch.from_numpy(np.where(valid,y==c,-1)),True)
            for k,v in values.items():
                counts[k][c].update(v,n=1)
                groups[k][r["group"]][c].update(v)
            if j%20==0:
                views[j] = dict(prompt=r["instruction"],shift=[dy,dx],swaps=info["swaps"],
                                **{k:url(paint(maps[k])) for k in ("registered","semantic","corrected")})
        if i%20==0:
            print("Scored",i,flush=True)
    require(sorted(views)==list(range(0,200,20)) and stats["overlap"]+stats["outside"]==178*512**2,
            "Unmatched examples or grid")
    results = {}
    for k in ARMS:
        m,obs = matrices[k],counts[k]
        require(all(obs[c]["n"]==20 for c in range(1,11)),"Missing query")
        cls = [[ratio(obs[c]),scores(obs[c])["boundary_f1"]] for c in range(1,11)]
        e = edits[k]
        wrong = int(m.sum()-np.trace(m))
        first = matrices["edge"]
        require(wrong==int(first.sum()-np.trace(first))-e["corrected"]+e["damaged"],"Wrong edit counts")
        result = results[k] = dict(seven=np.mean(cls[:7],axis=0).tolist(),ten=np.mean(cls,axis=0).tolist(),
                                   classes=dict(zip(LABELS[1:],cls)),matrix=m.tolist(),edits=e,wrong=wrong)
        if k in CONTROLS:
            old = ref["rows"][k]
            require(all(result[f]==old[f] for f in ("seven","ten","classes","matrix")) and
                    all(e[f]==v for f,v in old["edits"].items()) and
                    all(e[f]==old["geometry"][f] for f in ("interior","interior_wrong")),"Original scores changed")
    cube = {k:{g:{c:[v[f] for f in FIELDS] for c,v in labels.items()} for g,labels in series.items()}
            for k,series in groups.items()}
    effects = paired_masks(cube,list(range(1,8)),names=ARMS,contrasts=PAIRS)
    for a,b in PAIRS:
        values = effects[b+" − "+a]
        require(max(abs(values[f][0]-100*(results[b]["seven"][j]-results[a]["seven"][j]))
                    for j,f in enumerate(("macro","edge")))<1e-7,"Unmatched paired estimate")
    return dict(config=config,val=SAT_SHA,n=200,unique=178,groups=len(cube["raw"]),rows=results,stats=stats,
                effects=effects,index=checksum(OUT/"index.json")),[views[i] for i in sorted(views)]


def main(task):
    require(__debug__ and task in ("prepare","run","audit"),"Expected alignment task")
    torch.set_num_threads(2)
    guard()
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan = OUT/"plan.json"
        cfg = spec()
        if task=="prepare" and not plan.exists():
            write(plan,cfg)
        require(parse(plan)==cfg,"Plan drift")
        print("Plan",checksum(plan),flush=True)
        if task=="prepare":
            return
        items,edge,joint,parent = draft.prepare()
        require(parent==PARENT,"Different source panel")
        ref,digest = sealed(items)
        config = dict(plan=checksum(plan),source=digest)
        index = encode(items,edge,joint,config,task=="run")
        report,views = score(items,ref,config,index)
        final = OUT/"audit.json"
        gallery = OUT/"private-gallery.json"
        if task=="run" and not final.exists():
            write(gallery,views)
            write(final,dict(report,gallery=checksum(gallery)))
        require(parse(gallery)==views and parse(final)==dict(report,gallery=checksum(gallery)),
                "Different audit replay")
        if task=="audit":
            marker = OUT/"verified.json"
            info = dict(config=config,audit=checksum(final),index=checksum(OUT/"index.json"),
                        gallery=checksum(gallery))
            if marker.exists():
                require(parse(marker)==info,"Changed verified file")
            else:
                write(marker,info)
        print("Verified",checksum(final),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
