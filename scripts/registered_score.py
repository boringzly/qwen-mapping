"""Compare Qwen, SAM 3.1 and spatially registered class-map experts on all satellite prompts."""
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
import torch

from qwen_rs.experts import consensus, land_query
from qwen_rs.landcover import LABELS
from scripts import atlas, map_aligned as aligned, sam31_panel as sam, sam_prior as prior
from scripts.extension_eval import protocol, verify
from scripts.extension_scores import FIELDS, masks, paired_masks
from scripts.map_data import SAT, SAT_SHA, key, target, write
from scripts.map_specialist import score_land
from scripts.night import checksum, parse, require
from scripts.overnight import FOCUS
from scripts.registered_panel import OUT, N, guard, read_prediction, request
from scripts.sam_panel import evaluate

MODES = ("base","sam","rgb","rgb_vae","weak_rgb","weak_rgb_vae","joint_rgb","joint_rgb_vae")
PAIRS = [("base",k) for k in MODES[1:]]+[
    ("rgb","rgb_vae"),("weak_rgb","weak_rgb_vae"),("joint_rgb","joint_rgb_vae"),
    ("sam","joint_rgb_vae"),("weak_rgb_vae","joint_rgb_vae")]


def variants(z,edge,route,prompt,maps):
    label = land_query(prompt)
    base = z>=0
    require(z.ndim==2 and edge.shape==z.shape and edge.dtype==bool and np.isfinite(z).all()
            and set(maps)==set(aligned.ARMS), "Mismatched experts")
    ok = route=="segment"
    blank = np.zeros_like(base)
    result = dict(base=base if ok else blank,sam=edge if ok else blank)
    for k,code in maps.items():
        require(code.shape==z.shape and code.dtype==np.uint8 and code.max()<len(LABELS), "Invalid class map")
        # The map-only controls have a fixed task. All Qwen modes retain free routing.
        result[k] = code==label
        result["weak_"+k] = np.where(np.abs(z)<.75,result[k],base) if ok else blank
        result["joint_"+k] = consensus(z,edge,code,np.ones_like(base),label)[0] if ok else blank
    return result


def map_index():
    root = aligned.OUT
    state = parse(root/"status.json")
    scores = parse(root/"scores.json")
    require(state["stage"]=="complete" and state["scores"]==checksum(root/"scores.json") and
            scores["weights"]==checksum(root/"epoch.pt") and scores["plan"]==checksum(root/"plan.json")
            and scores["index"]==checksum(root/"predictions.json") and scores["rows"]==state["rows"]
            and scores["n"]==N and scores["unique"]==500, "Incomplete map validation")
    require(parse(root/"inference.json")==dict(weights=scores["weights"],plan=scores["plan"]),
            "Unverified map weights")
    index = parse(root/"predictions.json")
    require(len(index)==N, "Wrong map count")
    return index,scores["rows"]


def maps_for(tile,index):
    marker = parse(aligned.OUT/(tile+".json"))
    require(marker["config"]==checksum(aligned.OUT/"inference.json"), "Wrong aligned model")
    out = {}
    for k in aligned.ARMS:
        path = aligned.OUT/k/(tile+".png")
        require(checksum(path)==index[k+tile]==marker["sha"][k], "Changed map")
        with Image.open(path) as image:
            out[k] = np.array(image)
    return out


def reference():
    path = atlas.ROOT/"scores/tiles/satellite.json"
    require(parse(path.with_suffix(".checked.json"))["result"]==checksum(path), "Missing GPU comparison")
    report = parse(path)
    verify(report,protocol(prior.WEIGHT,"satellite"))
    return masks(report,LABELS[1:])


def score(rows,cached,digest):
    index,controls = map_index()
    ref,_,truth = reference()
    group_ids = {g:str(j) for j,g in enumerate(sorted({r["group"] for r in rows}))}
    items = defaultdict(list)
    for j,r in enumerate(rows):
        items[key(r)].append(j)
    require(len(group_ids)==79 and len(items)==500 and all(len(v)==2 for v in items.values()),
            "Invalid geography or requests")
    stats = {m:defaultdict(Counter) for m in MODES}
    groups = {m:defaultdict(lambda:defaultdict(Counter)) for m in MODES}
    edits = {m:Counter() for m in MODES}
    observed = defaultdict(Counter)
    matched = routed = 0
    for i,(tile,ids) in enumerate(items.items(),1):
        guard()
        a,b = [rows[j] for j in ids]
        require(a["mask"]==b["mask"] and a["group"]==b["group"] and a["foreground"]!=b["foreground"],
                "Different targets or repeated instruction")
        maps = maps_for(tile,index)
        predictions = []
        for j in ids:
            z,edge,route = read_prediction(j,rows[j],digest)
            routed += int(route=="segment")
            predictions.append(variants(z,edge,route,request(rows[j])["prompt"],maps))
        # Both requests and all methods are frozen before reading this tile's annotations.
        y = target(SAT,a)
        valid = y!=255
        for m in MODES:
            edits[m]["conflict"] += int((predictions[0][m]&predictions[1][m]&valid).sum())
        for j,out in zip(ids,predictions,strict=True):
            r = rows[j]
            label = r["foreground"]
            name = LABELS[label]
            group = group_ids[r["group"]]
            require(land_query(r["instruction"])==label, "Unrecognized category")
            g = y==label
            empty = not g.any()
            t = torch.from_numpy(np.where(valid,g.astype(np.int8),-1))
            metrics = evaluate(out,t,True)
            if str(j) in cached:
                prev = parse(sam.ROOT/"cases"/f"{cached[str(j)]['i']}.counts.json")
                require(prev["metrics"]["base"]==metrics["base"], "Old Qwen reference changed")
                matched += int(prev["metrics"]["edge"]==metrics["sam"])
            observed[f"segment/default/{label}@{group}"].update(n=1,empty=int(empty),
                empty_pixels=int(valid.sum()) if empty else 0,truth=int(g.sum()),edges=metrics["base"]["gold_edges"])
            for m,c in metrics.items():
                stats[m][label].update(c)
                stats[m][label].update(n=1,empty=int(empty))
                groups[m][group][name].update(c)
                changed = (out[m]!=out["base"]) & valid
                good = int((changed & (out[m]==g)).sum())
                bad = int(changed.sum())-good
                require(bad-good==c["fp"]+c["fn"]-metrics["base"]["fp"]-metrics["base"]["fn"],
                        "Invalid corrections")
                edits[m].update(corrected=good,damaged=bad,empty_fp=c["fp"] if empty else 0,
                                better=int(good>bad),worse=int(good<bad),equal=int(good==bad))
        if i%50==0:
            print("Scored",2*i,flush=True)
    require({k:tuple(c[f] for f in ("n","empty","empty_pixels","truth","edges"))
             for k,c in observed.items()}==truth, "Different GPU population")
    scores = {m:score_land(v) for m,v in stats.items()}
    for arm in aligned.ARMS:
        require(controls[arm]==scores[arm] and not edits[arm]["conflict"], "Map control drift")
    data = {m:{group:{name:[c[f] for f in FIELDS] for name,c in classes.items()}
               for group,classes in gg.items()} for m,gg in groups.items()}
    effects = paired_masks(data,FOCUS,names=MODES,contrasts=PAIRS)
    gpu = [float(np.mean([ref["classes"][k][f] for k in FOCUS])) for f in ("iou","edge")]
    result = dict(plan=digest,index=checksum(OUT/"index.json"),weight=prior.WEIGHT,val=SAT_SHA,
                  maps=checksum(aligned.OUT/"scores.json"),n=N,unique=len(items),groups=len(group_ids),
                  gpu=gpu,routed=routed,reused=len(cached),same_sam_counts=matched,
                  rows=scores,edits=edits,effects=effects)
    write(OUT/"summary.json",result)
    print("Published",N,checksum(OUT/"summary.json"),flush=True)
