"""Cross-check full 4B change and detection results by case ID before publishing aggregates."""
from itertools import combinations
import sys

import numpy as np

from scripts import atlas, change_recovery as recovery, query, rescue, scale, shared_errors
from scripts.map_data import CD_SHA, ROOT, training, validation, write
from scripts.night import parse, read, checksum, require
from scripts.night_analysis import paired_iou
from scripts.weekend_report import read_phase

STUDIES = {"adapt":("adapt","adapt_query"),"coverage":("expanded","uniform")}
STUDIES["full"] = STUDIES["coverage"]+STUDIES["adapt"]


def counts_by_id(folder):
    rows = {}
    for v in read(folder/"change/review.jsonl"):
        t,f,g = (v[k] for k in ("tp","fp","fn"))
        require(v["routed"] and t+g==v["positive"] and t+f+g<=v["pixels"] and min(t,f,g)>=0
                and v["id"] not in rows,"Wrong routing or change mask")
        rows[v["id"]] = (t,f,g,v["positive"],v["pixels"])
    raw = parse(folder/"change/result.json")["metrics"]["change/default"]
    require(len(rows)==raw["n"]==raw["routed"]==22248 and all(sum(v[i] for v in rows.values())==raw[k]
            for i,k in enumerate(("tp","fp","fn"))),"Unmatched change results")
    return rows


def detection(folder,expected):
    r = parse(folder/"legacy/result.json")
    src = {k.split("/")[-1]:v for k,v in r["by_source"].items() if k.startswith("detect/default/")}
    overall = r["metrics"]["detect/default"]
    require(r["threshold"]==.3 and len(src)==8 and overall["routed"]==overall["n"]==2784
            and all(sum(s[k] for s in src.values())==overall[k] for k in ("tp","fp","fn","n","routed")),
            "Invalid detection validation")
    def totals(s):
        t,f,g = (s[k] for k in ("tp","fp","fn"))
        return dict(tp=t,fp=f,fn=g,n=s["n"],f1=2*t/(2*t+f+g),precision=t/max(t+f,1),recall=t/(t+g))
    out = totals(overall)
    require(out["tp"]+out["fn"]==3736 and abs(out["f1"]-expected)<1e-12,"Wrong detector regression")
    out["sources"] = {k:totals(v) for k,v in src.items()}
    return out


def breakdown(counts):
    t,f,g = counts.T
    tp,fp,fn = map(int,counts.sum(0))
    u = t+f+g
    return dict(n=len(t),tp=tp,fp=fp,fn=fn,iou=tp/(tp+fp+fn),precision=tp/(tp+fp),recall=tp/(tp+fn),
                miss=int((t==0).sum()),reached=int((10*t>=u).sum()),half=int((2*t>=u).sum()))


def transitions(a,b):
    x,y = a[:,0],b[:,0]
    gain,loss = (x==0)&(y>0),(x>0)&(y==0)
    def quality(v,mask):
        t = v[mask,0]
        u = v[mask].sum(1)
        return [len(t),*(int((k*t>=u).sum()) for k in (10,4,2))]
    return dict(gain=quality(b,gain),loss=quality(a,loss),both_missed=int(((x==0)&(y==0)).sum()))


def audit(tag):
    names = ("tiles",*STUDIES[tag])
    scale.validate()
    _,val = validation("change",training("change"))
    truth = {v["id"]:int(np.prod(v["size"])) for v in val}
    require(len(truth)==22248,"Validation key collision")
    runs = {k:(atlas.ROOT if k=="tiles" else scale.ROOT) for k in names}
    live = parse(scale.ROOT/"summary.json")
    digests,verified = {},{}
    for name in names[1:]:
        path = recovery.OUT/(name+".json")
        doc = parse(path)
        require(doc["val"]==CD_SHA and doc["reference"]==recovery.visible.REFERENCE
                and doc["contrast"]==recovery.VISIBILITY and doc["n"]==22248 and doc["job"]==name
                and doc["rows"]["tiles"]==verified.setdefault("tiles",doc["rows"]["tiles"]),"Changed baseline")
        verified[name] = doc["rows"][name]
        digests[name] = checksum(path)
    raw = counts_by_id(atlas.ROOT/"tiles")
    ids = list(raw)
    require(set(ids)==set(truth) and all(raw[i][4]==truth[i] for i in ids),"Changed image size")
    p,n = np.array(list(raw.values()),np.int64)[:,3:].T
    small = (p>0)&(p*100<=n)
    tiny = small&(p*1000<=n)
    empty = p==0
    large = p*100>n
    require((int(small.sum()),int(tiny.sum()),int(empty.sum()),int(large.sum()))==(3964,803,12603,5681),
            "Different area strata")
    missed = {i for i,r in raw.items() if r[3] and 100*r[3]<=r[4] and not r[0]}
    blank = set(missed)
    cohort = shared_errors.cohort(query)
    for folder in cohort.values():
        records = counts_by_id(folder)
        require(records.keys()==raw.keys() and all(records[i][3:]==raw[i][3:] for i in ids),"Different targets")
        missed.intersection_update(i for i,r in records.items() if not r[0])
        blank.intersection_update(i for i,r in records.items() if not r[0] and not r[1])
    require((len(cohort),len(missed),len(blank))==(31,707,293),"Different shared failure sets")
    common = np.array([i in missed for i in ids])
    prev_empty = np.array([i in blank for i in ids])
    rows,arrays,contrasts = {},{},{}
    for k,root in runs.items():
        ref = verified[k]
        require(all((root/f"{k}.{s}.done").is_file() for s in ("train","segment","change","legacy")),
                "Missing completion marker")
        folder = root/k
        rec = parse(folder/"checked.json")
        require(rec["sha256"]==checksum(folder/"final/rs.safetensors")==ref["weight"]
                and (k=="tiles" or rec==scale.verified(k)),"Unexpected weights")
        if k!="tiles":
            require(live["rows"][k]["state"]=="complete" and live["rows"][k]["sha256"]==ref["weight"],
                    "Incomplete report")
        det = read_phase(k,"legacy",ref["weight"],root=root)["det"]
        stats = read_phase(k,"change",ref["weight"],root=root)
        data = counts_by_id(folder)
        require(data.keys()==raw.keys() and all(data[i][3:]==raw[i][3:] for i in ids),"Changed truth")
        a = arrays[k] = np.array([data[i][:3] for i in ids],np.int64)
        fields = {l:breakdown(a[m]) for l,m in (("large",large),("tiny",tiny),("mid",small&~tiny),("small",small))}
        b = a[empty,1]
        errors = [int((b>0).sum()),int((b*1000>=n[empty]).sum()),int((b*100>=n[empty]).sum()),
                  int(b.sum()),int(a[small,1].sum()),int(a[:,1].sum())]
        t,f,g = map(int,a.sum(0))
        verdict = fields["small"]["miss"]<875 and all(u<=v for u,v in zip(errors,rescue.BASELINE,strict=True))
        require(errors==[ref[h] for h in rescue.LIMITS] and
                (k=="tiles" or verdict==live["checks"][k]["passed"]),"FP mismatch")
        require(ref["small_miss"]==fields["small"]["miss"]==stats["small_miss"] and
                fields["small"]["reached"]==ref["reached"] and fields["tiny"]["miss"]==ref["tiny_miss"]
                and ref["cd"]==stats["cd"]==t/(t+f+g) and ref["small"]==fields["small"]["iou"]
                and ref["det"]==det and ref["common"]["common"]==recovery.profile(a,common)
                and ref["common"]["previously_blank"]==recovery.profile(a,prev_empty),"Recovery mismatch")
        rows[k] = dict(recovery=ref,detector=detection(folder,det),areas=fields,precision=t/(t+f),
                       recall=t/(t+g),passed=verdict,sha=checksum(folder/"change/result.json"),
                       legacy=checksum(folder/"legacy/result.json"))
    for x,y in combinations(names,2):
        pair = np.stack((arrays[x],arrays[y]),axis=1)
        result = contrasts[y+" - "+x] = {}
        for label,mask in (("all",np.ones(len(p),bool)),("small",small),("large",large)):
            result[label] = [float(v[1]) for v in paired_iou(pair[mask,:,0],pair[mask].sum(-1))]
        result["transitions"] = transitions(arrays[x][small],arrays[y][small])
        if x=="tiles":
            ref = verified[y]
            change = result["transitions"]
            require(ref["delta"]==result["all"] and ref["small_delta"]==result["small"] and
                    change["gain"][:2]==[ref["gained"],ref["usable"]] and change["loss"][0]==ref["lost"],
                    "Paired disagreement")
    if tag=="full":
        for part in ("adapt","coverage"):
            prior = ROOT/("scale-change-"+part+".json")
            if prior.exists():
                old = parse(prior)
                require(old["job"]==part and old["val"]==CD_SHA and
                        all(rows[k]==row for k,row in old["rows"].items()) and
                        all(contrasts[k]==pair for k,pair in old["contrasts"].items()) and
                        all(digests[k]==sha for k,sha in old["sources"].items()),"Earlier results changed")
    return dict(job=tag,train_scale=scale.DIGEST,n=len(ids),val=CD_SHA,sources=digests,
                rows=rows,contrasts=contrasts,common_still_missed=int((common &
                np.logical_and.reduce([a[:,0]==0 for a in arrays.values()])).sum()))


if __name__=="__main__":
    tag = sys.argv[1]
    data = audit(tag)
    output = ROOT/("scale-change-"+tag+".json")
    if output.exists():
        require(parse(output)==data,"Different previous report")
    else:
        write(output,data)
    print("Verified",checksum(output))
