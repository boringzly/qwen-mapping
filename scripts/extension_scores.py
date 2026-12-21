"""Area-stratified change and class-balanced mask statistics with paired spatial resampling."""
from collections import Counter
import numpy as np

from qwen_rs.diagnostics import scores
from scripts.extension_eval import LABELS
from scripts.night import require
from scripts.night_analysis import paired_iou

NAMES = ("prior", "A", "B", "C")
CONTRASTS = (("prior","A"), ("prior","B"), ("prior","C"), ("A","B"), ("B","C"))
FIELDS = ("tp","fp","fn","pred_hit","pred_edges","gold_hit","gold_edges")


def masks(report,labels):
    detail, groups, gold = {}, {}, {}
    for i,label in enumerate(labels,1):
        items = {k:v for k,v in report["by_source"].items() if k.startswith(f"segment/default/{i}@")}
        totals=Counter()
        for k,v in items.items():
            edge=report["spatial_diagnostics"][k]
            counts=Counter({f:v.get(f,0) for f in ("n","routed","tp","fp","fn","empty","empty_fp","empty_pixels")})
            counts.update({f:edge[f] for f in FIELDS[3:]})
            totals.update(counts)
            g=k.split("@")[1]
            groups.setdefault(g, {})[label]=[counts[f] for f in FIELDS]
            gold[k]=(counts["n"],counts["empty"],counts["empty_pixels"],counts["tp"]+counts["fn"],counts["gold_edges"])
        t,f,n=(totals[k] for k in FIELDS[:3])
        require(t+n>0 and totals["gold_edges"]>0, "Missing foreground or boundary")
        detail[label]=dict(iou=t/(t+f+n), edge=scores(totals)["boundary_f1"], recall=t/(t+n),
                           precision=t/max(t+f,1), empty_area=totals["empty_fp"]/max(1,totals["empty_pixels"]),
                           n=totals["n"], empty=totals["empty"], routed=totals["routed"])
    m=report["metrics"]["segment/default"]
    require(sum(v["n"] for v in detail.values())==m["n"],"Class counts changed")
    summary=dict(classes=detail, macro=sum(v["iou"] for v in detail.values())/len(detail),
                 edge=sum(v["edge"] for v in detail.values())/len(detail), iou=m["foreground_iou"],
                 empty_area=m["empty_false_pixel_rate"], routed=m["routed"], n=m["n"], groups=len(groups))
    return summary,groups,gold


def paired_masks(data, labels, repeats=2000, *, names=NAMES, contrasts=CONTRASTS):
    """Use a shared draw over source groups, preserving all prompt/label correlations."""
    ids=sorted(data[names[0]])
    require(all(sorted(data[n])==ids for n in names), "Unmatched spatial groups")
    cube=np.array([[[data[n][g].get(label,[0]*len(FIELDS)) for label in labels] for n in names] for g in ids],
                  dtype=np.float64)
    rng=np.random.default_rng(42)
    total=len(ids)
    require(total>1,"Insufficient regions")
    draw=rng.multinomial(total, [1/total]*total, size=repeats)
    # Include the full sample first for the exact estimate, then all leave-one-group-out draws.
    weights=np.vstack([np.ones(total), 1-np.eye(total), draw])
    t,f,n,p_hit,p,g_hit,g=np.moveaxis(np.tensordot(weights,cube,axes=1),-1,0)
    valid=((t+n>0)&(g>0)).all(axis=(1,2))
    require(valid[0] and valid[1+total:].sum()>=repeats//2,"Unstable bootstrap coverage")
    iou=t/np.maximum(1,t+f+n)
    precision=p_hit/np.maximum(1,p)
    recall=g_hit/np.maximum(1,g)
    edge=2*precision*recall/np.maximum(1e-12,precision+recall)
    output={}
    for a,b in contrasts:
        row={}
        for key,field in (("macro",iou),("edge",edge)):
            means=field.mean(axis=-1)
            delta=100*(means[:,names.index(b)]-means[:,names.index(a)])
            resampled=delta[1+total:][valid[1+total:]]
            row[key]=[float(v) for v in (delta[0], *np.percentile(resampled,[2.5,97.5]))]
            if total<=10:
                loo=delta[1:1+total][valid[1:1+total]]
                row[key+"_omissions"]=[float(x) for x in loo]
        output[b+" − "+a]=row
    return output


def changes(counts, positive, pixels, repeats=2000):
    tp,fp,fn=counts.transpose(2,0,1)
    require(np.all(tp+fn==positive[:,None]),"Changed reference mask areas")
    union=tp+fp+fn
    empty=positive==0
    small=(positive>0)&(positive*100<=pixels)
    tiny=(positive>0)&(positive*1000<=pixels)
    require((len(positive),empty.sum(),small.sum(),tiny.sum())==(22248,12603,3964,803),"Area counts changed")
    summary, effects = {}, {b+" − "+a:{} for a,b in CONTRASTS}
    for i,name in enumerate(NAMES):
        t, f, missed = counts[:,i].sum(0)
        summary[name]=dict(iou=float(t/(t+f+missed)),recall=float(t/(t+missed)),precision=float(t/max(1,t+f)),
                           empty_area=float(fp[empty,i].sum()/pixels[empty].sum()),
                           large_empty=int((fp[empty,i]*100>=pixels[empty]).sum()))
        for label,mask in (("small",small),("tiny",tiny),("mid",small&~tiny),("large",positive*100>pixels)):
            u=union[mask,i].sum()
            summary[name][label]=float(tp[mask,i].sum()/max(u,1))
            summary[name][label+"_miss"]=int((tp[mask,i]==0).sum())
            summary[name][label+"_recall"]=float(tp[mask,i].sum()/positive[mask].sum())
            total_predicted=(tp[mask,i]+fp[mask,i]).sum()
            summary[name][label+"_precision"]=float(tp[mask,i].sum()/max(1,total_predicted))
    for a,b in CONTRASTS:
        ix=[NAMES.index(a),NAMES.index(b)]
        row=effects[b+" − "+a]
        for k,mask in (("iou",np.ones(len(positive),dtype=bool)), ("small",small),("tiny",tiny)):
            ci=paired_iou(tp[mask][:,ix],union[mask][:,ix],repeats=repeats)
            row[k]=[float(v[1]) for v in ci]
        for k,mask in (("small",small),("tiny",tiny)):
            first,second=tp[mask][:,ix].T
            row[k+"_found"]=int(((first==0)&(second>0)).sum())
            row[k+"_lost"]=int(((first>0)&(second==0)).sum())
            require(row[k+"_found"]-row[k+"_lost"]==summary[a][k+"_miss"]-summary[b][k+"_miss"],
                    "Detection transitions inconsistent")
    return summary,effects
