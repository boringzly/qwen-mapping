"""Reconcile the three completed diagnostic panels. Export aggregate counts only."""
from collections import Counter
import hashlib
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch

from qwen_rs.diagnostics import boundaries
from scripts import flow_panel as flow, map_panel as maps, map_guided_review as review
from scripts.map_data import ROOT, write
from scripts.night import checksum, parse, require


def change():
    dest = flow.DEST
    plan = dest/"plan.json"
    digest = checksum(plan)
    require(digest=="b7498b4c6fb80917e4500999f60b9b4a4fb3d202cf6a472021ae9b2ee8b9d6c0", "Unexpected panel")
    ds = flow.Instructions(flow.CD,"val",768,True)
    cases = flow.select(ds)
    require(parse(plan)==dict(spec=flow.protocol(),cases=cases), "Changed selection")
    records = [None]*len(cases)
    for part in range(flow.PARTS):
        hashes = parse(dest/f"worker{part}.json")
        require(set(hashes)=={str(i) for i in range(part,flow.SIZE,flow.PARTS)}, "Incomplete flow shard")
        for k,h in hashes.items():
            i = int(k)
            path = dest/f"{i:04}.json"
            r = records[i] = parse(path)
            require(checksum(path)==h and r["plan"]==digest and r["j"]==i and
                    r["key"]==flow.signature(ds[cases[i]["index"]]) and set(r["counts"])==set(flow.MODES),
                    "Changed flow counts")
    exact = sum(r["counts"]["final"]==c["gpu"] for c,r in zip(cases,records,strict=True))
    result = flow.summarize(cases,records)
    require(sum(r["routed"] for r in records)==len(records)==544 and
            parse(dest/"summary.json")==dict(weight=flow.WEIGHT,plan=digest,n=544,routed=544,
                gpu_exact_counts=exact,results=result), "Incorrect flow report")
    gpu = flow.summarize(cases,[dict(counts=dict.fromkeys(flow.MODES,c["gpu"])) for c in cases])
    for group in result:
        result[group]["gpu"] = gpu[group]["final"]
    return dict(weight=flow.WEIGHT,plan=digest,n=544,exact=exact,rows=result,sha=checksum(dest/"summary.json"))


def generated():
    dest = maps.OUT
    require(parse(dest/"plan.json")==maps.protocol(), "Unexpected generation protocol")
    for j in range(maps.PARTS):
        require(parse(dest/f"worker{j}.json")=={str(i):checksum(dest/f"{i}.counts.json")
                for i in maps.ORDER[j::maps.PARTS]}, "Changed generation shard")
    # Keep the published report and gallery read-only throughout recomputation.
    with tempfile.TemporaryDirectory() as tmp:
        try:
            maps.OUT = Path(tmp)
            for path in [*dest.glob("*.counts.json"),*(dest/f"gallery{i}.json" for i in range(0,200,20))]:
                (maps.OUT/path.name).symlink_to(path.resolve())
            maps.summary(maps.ORDER)
            for name in ("summary.json","gallery.json"):
                require(checksum(maps.OUT/name)==checksum(dest/name), "Changed generated results")
        finally:
            maps.OUT = dest
    return parse(dest/"summary.json")


def check_edits(i,sample,totals):
    path = review.OUT/f"{i}.png"
    require(parse(review.OUT/f"{i}.json")==dict(sha=checksum(path),prior=checksum(review.prior_path(i))),
            "Changed binary generation")
    raw = np.asarray(Image.open(path))
    z,_ = review.load(i,sample)
    extra = review.boundary_edits(z,raw)
    row = review.pilot.score(i,sample,raw)
    y = sample["target"][0,0]
    row["counts"].update(review.evaluate(extra,y,True))
    row["effects"].update({k:review.pilot.edits(z>=0,v,y.numpy()) for k,v in extra.items()})
    binary,valid = review.pilot.decode_binary(raw)
    restricted = np.where(valid&(np.abs(z)<.75),binary,z>=0)
    gold = boundaries(y>0,y>=0)
    near = torch.nn.functional.max_pool2d(gold.float()[None],5,1,2)[0].bool().numpy()
    for name,pred in dict(guided=binary,restricted=restricted,**extra).items():
        for label,band in (("near",near),("far",~near)):
            edited = band & (y.numpy()>=0) & (pred!=(z>=0))
            right = pred==(y.numpy()>0)
            totals[name][label+"_correct"] += int((edited&right).sum())
            totals[name][label+"_wrong"] += int((edited&~right).sum())
    return row


def land():
    rep = generated()
    cfg = parse(review.pilot.OUT/"plan.json")
    require(cfg["parent"]==maps.QWEN and cfg["panel"]==maps.PANEL and cfg["flux"]==review.REVISION
            and cfg["ids"]==review.pilot.IDS and all(checksum(Path(k))==v for k,v in cfg["code"].items()),
            "Changed pilot")
    state = parse(review.OUT/"progress.json")
    require(state["plan"]==checksum(review.OUT/"plan.json") and state["parent"]==maps.QWEN and
            state["flux"]==review.REVISION and state["metrics"]==checksum(review.OUT/"metrics.json") and
            parse(review.OUT/"plan.json")==dict(implementation=checksum(Path(review.__file__)),
                 pilot=checksum(review.pilot.OUT/"plan.json"),ids=review.IDS), "Changed guided study")
    vals = {r["id"]:r for r in maps.validation("land",maps.training("land"))[1]}
    hashes,rows,keys = {},{},set()
    mats = {k:np.zeros((11,11),np.int64) for k in ("plain","example")}
    distance = {k:Counter() for k in review.MODES[1:]}
    drift = Counter()
    for i,s in maps.stream():
        if i>=200:
            break
        x = parse(maps.OUT/f"{i}.counts.json")
        ref = parse(maps.SAM/"cases"/f"{i}.counts.json")
        cls = x["label"]
        require(cls==maps.land_query(s["prompt"])==i//20+1 and x["tile"]==maps.key(vals[s["id"]])
                and ref["prior"]==checksum(maps.prior_path(i)) and x["counts"]["base"]==ref["metrics"]["base"],
                "Mismatched source or prior")
        a,b = x["counts"]["sam"],ref["metrics"]["edge"]
        drift["different"] += int(a!=b)
        for k in ("tp","fp","fn"):
            drift[k] += abs(a[k]-b[k])
        hashes[i] = hashlib.sha256(s["native"][0].contiguous().numpy().tobytes()).digest()
        y = maps.target(maps.SAT,vals[s["id"]])
        ct = np.bincount(y[y!=255].astype(int),minlength=11)
        for m in mats:
            mat = np.array(x["dense"][m])
            c = x["counts"][m]
            require(np.array_equal(ct,mat.sum(1)) and c["tp"]==mat[cls,cls] and
                    c["tp"]+c["fp"]==mat[:,cls].sum() and c["fn"]+c["tp"]==ct[cls], "Map or class drift")
            if x["tile"] not in keys:
                mats[m] += mat
        keys.add(x["tile"])
        if i in review.IDS:
            rows[i] = check_edits(i,s,distance)
    ordered = [rows[i] for i in review.IDS]
    unique = {hashes[i] for i in review.IDS}
    require(len(keys)==rep["unique"] and len(unique)==state["unique"] and
            state["reused"]==len(unique&{hashes[i] for i in review.pilot.IDS}) and
            ordered==parse(review.OUT/"metrics.json") and review.summary(ordered)==state["rows"],
            "Changed guided predictions")
    for m,t in distance.items():
        r = state["rows"][m]
        require(t["near_correct"]+t["far_correct"]==r["corrected"] and
                t["near_wrong"]+t["far_wrong"]==r["damaged"], "Missing edited pixels")
    return dict(n=rep["n"],unique=rep["unique"],summary=checksum(maps.OUT/"summary.json"),
                parent=maps.QWEN,metrics=state["metrics"],sam_difference=drift,distance=distance,
                labels=list(maps.LABELS),matrices={m:a.tolist() for m,a in mats.items()})


if __name__=="__main__":
    torch.set_num_threads(2)
    result = dict(land=land(),change=change())
    path = ROOT/"diagnostic-panels.json"
    write(path,result)
    print(checksum(path),result["land"]["distance"],flush=True)
