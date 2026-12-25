"""Area bounds for confusions in the fixed, class-absent satellite prompts.
Only aggregate training support and validation scores. No sample IDs are published.
"""
from collections import Counter, defaultdict
import argparse
import json
import numpy as np

from scripts import atlas, query, scale, zoom
from scripts.map_data import DATA, DIGEST, LABELS, SAT_SHA, TRAIN, key, target, training, validation
from scripts.night import parse, read, require, checksum
from scripts.extension_eval import protocol, verify
from scripts.extension_scores import masks, paired_masks
from scripts.overnight import FOCUS


def bounds(hist, predicted):
    """Per-class marginal overlap bounds. Allow every placement consistent with the counts."""
    total=sum(hist)
    require(min(hist)>=0 and 0<=predicted<=total,"Impossible empty-mask totals")
    return [(max(0,predicted+c-total),min(c,predicted)) for c in hist]


def empty_bins(base,val):
    order={g:i for i,g in enumerate(sorted({r["group"] for r in val}))}
    out=defaultdict(lambda:Counter())
    for r in val:
        label=r["foreground"]
        y=target(base,r)
        if (y==label).any():
            continue
        idx=(label,order[r["group"]])
        hist=np.bincount(y.ravel(),minlength=256)[:11]
        out[idx].update(dict(enumerate(map(int,hist))))
        out[idx].update(n=1)
    require(len(order)==79 and all(sum(c["n"] for (j,_),c in out.items() if i==j)==20
            for i in range(1,11)),"Unbalanced validation")
    return out


def measure(sources,bins):
    result={}
    for i,label in enumerate(LABELS[1:],1):
        intervals=np.zeros((11,2),dtype=np.int64)
        valid=fp=groups=0
        for (j,g),c in bins.items():
            if j!=i:
                continue
            counts=sources[f"segment/default/{j}@{g}"]
            hist=[c[k] for k in range(11)]
            n=counts["empty_pixels"]
            v=counts.get("empty_fp",0)
            require(n==sum(hist) and hist[j]==0 and counts["empty"]==c["n"],"Different reference masks")
            intervals+=bounds(hist,v)
            valid+=n
            fp+=v
            groups+=1
        hits=Counter()
        for k,c in sources.items():
            if k.startswith(f"segment/default/{i}@"):
                hits.update({f:c.get(f,0) for f in ("tp","fp","fn","empty","empty_fp","empty_pixels")})
        require(hits["empty"]==20 and hits["empty_pixels"]==valid and hits["empty_fp"]==fp,
                "Incomplete empty labels")
        result[label]=dict(groups=groups,pixels=valid,fp=fp,positive_fp=hits["fp"]-fp,
                           tp=hits["tp"],fn=hits["fn"],bounds=dict(zip(LABELS,intervals.tolist())))
    return result


def train_support():
    # Audit all available tiles as well as the instructions actually selected.
    src,digest=zoom.data("fresh")
    require(checksum(src/TRAIN)==digest and checksum(DATA/TRAIN)==DIGEST,"Unexpected training cohort")
    def group(rows):
        pairs=defaultdict(list)
        for r in rows:
            if r.get("dataset")=="land-cover-v2":
                require(r["split"]=="train" and r["query"]==LABELS[r["foreground"]],"Wrong split or category")
                pairs[key(r)].append(r)
        require(all(len(v)==2 and v[0]["mask"]==v[1]["mask"] and v[0]["foreground"]!=v[1]["foreground"]
                    for v in pairs.values()),"Broken pairs")
        return pairs
    a,b=group(read(src/TRAIN)),group(read(DATA/TRAIN))
    require(len(a)==2800 and len(b)==9100 and all(b[k]==rows for k,rows in a.items()),"Different base instructions")
    result={name:{c:Counter() for c in LABELS[1:]} for name in ("original","expanded")}
    for k,rs in b.items():
        y=target(DATA,rs[0])
        hist=np.bincount(y.ravel(),minlength=256)[:11]
        require(hist.sum()>0,"Empty valid area")
        selected={r["foreground"] for r in rs}
        dominant=int(hist.argmax())
        majority=bool(2*hist[dominant]>=hist.sum())
        for tag in (("original","expanded") if k in a else ("expanded",)):
            for i,c in enumerate(LABELS[1:],1):
                stats=result[tag][c]
                if hist[i]:
                    stats["positives"]+=int(i in selected)
                    continue
                stats["available"]+=1
                stats["negatives"]+=int(i in selected)
                if majority:
                    stats["available_"+LABELS[dominant]]+=1
                    stats["negative_"+LABELS[dominant]]+=int(i in selected)
    return result


def run(names):
    base,val=validation("land",training("land"))
    require(all(r["instruction"]==f'请勾出这张影像中的{r["query"]}范围' for r in val),"Changed prompt set")
    bins=empty_bins(base,val)
    gold=None
    groups={}
    reports={}
    for name in names:
        study=atlas if name=="tiles" else query if name in query.JOBS else scale
        root=study.ROOT
        require((root/f"{name}.segment.done").exists() and (root/f"{name}.train.done").exists(),"Wait for segmentation")
        folder=root/name
        record=parse(folder/"checked.json")
        require(study.verified(name)==record and checksum(folder/"final/rs.safetensors")==record["sha256"],"Weight mismatch")
        for phase in ("satellite","satellite_alt"):
            path=root/"scores"/name/(phase+".json")
            require(parse(path.with_suffix(".checked.json"))["result"]==checksum(path),"Unverified result")
            report=parse(path)
            verify(report,protocol(record["sha256"],phase))
            require(report["manifest"]==SAT_SHA,"Other validation split")
            tag=name+("_alt" if phase.endswith("_alt") else "")
            scores,groups[tag],truth=masks(report,LABELS[1:])
            if gold is None:
                gold=truth
            require(gold==truth and scores["n"]==1000 and scores["groups"]==79,"Pair mismatch")
            detail=measure(report["by_source"],bins)
            for c,x in detail.items():
                a=x["tp"]/(x["tp"]+x["positive_fp"]+x["fp"]+x["fn"])
                require(abs(x["fp"]/x["pixels"]-scores["classes"][c]["empty_area"])<1e-10
                        and abs(a-scores["classes"][c]["iou"])<1e-10,"Area mismatch")
            reports[tag]=dict(seven=[float(np.mean([scores["classes"][c][q] for c in FOCUS]))
                                     for q in ("iou","edge")],empty=detail,weight=record["sha256"])
    pairs=[(a+s,b+s) for i,a in enumerate(names) for b in names[i+1:] for s in ("","_alt")]
    pairs.extend((k,k+"_alt") for k in names)
    comparison=paired_masks(groups,FOCUS,names=list(groups),contrasts=pairs)
    return dict(satellite=SAT_SHA,train=DIGEST,rows=reports,comparison=comparison)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models",nargs="+",default=["tiles","semantic","transport"],
                     choices=["tiles",*query.JOBS,*scale.JOBS])
    cli.add_argument("--support",action="store_true")
    args=cli.parse_args()
    require(len(set(args.models))==len(args.models),"Duplicate model")
    data=run(args.models)
    if args.support:
        data.update(support=train_support())
    print(json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True))
