"""Attribute missed pairs and excess area to fixed change strata. Aggregate output only."""
import argparse
import json

import numpy as np

from scripts import atlas, query, rescue, scale
from scripts.atlas_report import read_job
from scripts.map_data import CD, CD_SHA
from scripts.map_specialist import score_change
from scripts.night import check_val, require
from scripts.night_analysis import load_cases, paired_iou


def partition(current, base, positive, area):
    t,f,n = current.T
    small = (positive>0)&(100*positive<=area)
    large = 100*positive>area
    empty = positive==0
    missed = small&(t==0)
    gained = small&(t>0)&(base[:,0]==0)
    lost = missed&(base[:,0]>0)
    u = t+f+n
    extra = int(f[large].sum())
    out = score_change(np.column_stack([current,positive,area]))
    require(out["fp"]==out["empty_fp"]+out["small_fp"]+extra, "Unassigned FP pixels")
    out.update(blank=int((missed&(f==0)).sum()),disjoint=int((missed&(f>0)).sum()),
               lost=int(lost.sum()),lost_blank=int((lost&(f==0)).sum()),
               gained=int(gained.sum()),usable=int((gained&(t*10>=u)).sum()),
               reached=int((small&(t*10>=u)).sum()),half=int((small&(t*2>=u)).sum()),
               extensive_empty=int((empty&(f*10>=area)).sum()),
               larger_fp=extra,larger_tp=int(t[large].sum()),small_tp=int(t[small].sum()))
    for key,sel in (("delta",np.ones(len(t),bool)),("small_delta",small)):
        hits = np.column_stack([base[:,0],t])
        union = np.column_stack([base.sum(1),u])
        out[key] = [float(v[1]) for v in paired_iou(hits[sel],union[sel])]
    return out


def run(names):
    check_val(CD,CD_SHA)
    cache,results,folders = {},{},{}
    require(names[0]=="tiles" and len(set(names))==len(names), "Expected tiles and unique A-batch names")
    for k in names:
        study = atlas if k=="tiles" else query if k in query.JOBS else scale
        require((study.ROOT/f"{k}.legacy.done").exists(), "Wait for completed validations")
        folders[k] = study.ROOT/k
        results[k] = read_job(k,cache,study=study)
    counts,positive,area = load_cases(names,folders=folders)
    rows = {}
    for i,k in enumerate(names):
        r = results[k]
        q = partition(counts[:,i],counts[:,0],positive,area)
        require(r["state"]=="complete" and all(abs(q[f]-r[f])<1e-10 for f in ("cd","small","small_miss"))
                and q["blank"]+q["disjoint"]==q["small_miss"]==875+q["lost"]-q["gained"], "Score mismatch")
        rows[k] = dict(q,weight=r["sha256"],det=r["det"])
    require(tuple(rows["tiles"][k] for k in rescue.LIMITS)==rescue.BASELINE, "Reference mismatch")
    return dict(val=CD_SHA,n=len(positive),rows=rows)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models",nargs="+",choices=["tiles","semantic","transport","direct","flow",*scale.JOBS],
                     default=["tiles","direct","semantic","flow","transport"])
    print(json.dumps(run(cli.parse_args().models),sort_keys=True,allow_nan=False,indent=2))
