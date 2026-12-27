"""Evaluation-only upper bounds for whole-mask choice on fixed validation predictions.

No sample decisions, labels, or routable scores are saved. This is not an inference policy.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import generated_reader, land_contrast, land_error_distance as dist
from scripts import land_overlap, map_registration, region_presence, temporal_audit, vision_routes as routes
from scripts.land_detail_audit import checked
from scripts.map_data import DIGEST, SAT_SHA, CD_SHA, ROOT, LABELS, key, target, training, validation, write
from scripts.night import checksum, parse, require
from scripts.scale_change_audit import counts_by_id


OUT = ROOT/"mask-limits"
MODELS = {
    map_registration: "b312ff749f45892cfaad1d1c2d749355cd4fe3ae3997e0057772f02b8f6baacc",
    generated_reader: "54df06677ad53c450bb0b714eb4f42a460717bd897fd70db0aa3531893c9ab1d",
    land_contrast: "83f47f44adf11b4a12e74d8c632a0147b3214c915bdc7ee53ae04c001d466275",
    region_presence: "99522a01527b0edae8f74a25c7b2ba99d910a83895563c3ab5185dafdab4d7c0",
    land_overlap: "270c09f64c1b16b42becd21fe4eb8939a18c25e5f1cad282c1d94e18eb2434be",
}
GROUPS = ("base", "generated", "all")
CURRENT = ("p_visual_kd", "q_visual_kd", "p_light", "q_light", "p_both", "q_both")
WEIGHTS = {
    "p_light":"021f9f92a6b9afe628498a0f0de53ad63e22d310fa22455d4146c37d4dd874a6",
    "q_light":"bed772ff10068f26c93e42ffbf80d97653ad5663dceae9045b6964286232192e",
}
DISPATCH = {
    "weight-routes/light":"5a1dda9ae6b6c97121ad12e2586ac33fbf04e67c6d34a0b31f12246691423434",
    "vision-routes/visual_kd":"fd78d947cb26b8e113bc38cc35d4cfef6fb00bd873a15553c5aaa99631dcaa59",
}
PRIOR = "817c4a7d60666cbd9715fe47d3ff098f0131ec3de6eaf8718f519b9550c6807a"


def bound(tp, fp, positive):
    """Exact max of summed TP / summed (gold + FP), including empty tiles.

    For a trial ratio a/b, each row can independently maximize b*TP-a*FP.
    A zero total residual certifies optimality. Only totals leave this function.
    """
    t, f, g = map(np.asarray, (tp, fp, positive))
    require(t.ndim==2 and t.shape==f.shape and min(t.shape)>0 and g.shape==(len(t),)
            and all(x.dtype.kind=="i" and 0<=x.min() and x.max()<=2**20 for x in (t,f,g))
            and len(t)<=22248 and np.all(t<=g[:,None]) and g.any(), "Invalid mask counts")
    t, f = t.astype(np.int64), f.astype(np.int64)
    gold = int(g.sum(dtype=np.int64))
    a,b = 0,1
    for _ in range(100):
        choice = (b*t-a*f).argmax(1)
        row = np.arange(len(t))
        x,y = int(t[row,choice].sum()), gold+int(f[row,choice].sum())
        residual = b*x-a*y
        require(residual>=0, "Non-monotone ratio")
        if residual==0:
            require(sum(map(int,(y*t-x*f).max(1))) == x*gold, "Uncertified optimum")
            return x/y
        a,b = x,y
    raise ValueError("No certificate")


def limits(counts):
    t,f,n = np.moveaxis(counts,2,0)
    gold = t+n
    require(np.array_equal(gold, np.broadcast_to(gold[:,:1],gold.shape)) and (n>=0).all(),
            "Mismatched reference pixels")
    g = gold[:,0]
    s = bound(t,f,g)
    blank = np.zeros((len(g),1),dtype=np.int64)
    allow = bound(np.hstack((t,blank)),np.hstack((f,blank)),g)
    solo = t.sum(0)/(f.sum(0)+g.sum())
    require(solo.max()<=s<=allow<=1, "Invalid mask ceiling")
    return dict(best=float(solo.max()), mask=s, with_empty=allow,
                common_misses=int(((g>0)&(t.max(1)==0)).sum()),
                can_half=int(((g>0)&(2*t>=g[:,None]+f).any(1)).sum()),
                common_false_images=int(((g==0)&(f.min(1)>0)).sum()))


def land_counts(maps, y, label):
    g = y==label
    valid = y!=255
    p = (maps==label) & valid
    t = (p & g).sum((1,2))
    fp = p.sum((1,2))-t
    miss = g.sum()-t
    # If even a perfect pixel selector could only choose an existing prediction,
    # common omissions and common false positives would remain.
    return (np.stack((t,fp,miss),1), int((g & ~p.any(0)).sum()), int((~g & p.all(0)).sum()))


def plan():
    routes.guard(OUT)
    dist.guard()
    cfg = dist.plan()
    require(parse(dist.OUT/"plan.json")==cfg and checksum(dist.OUT/"audit.json")==PRIOR, "Wrong map archive")
    models = {}
    for m,h in MODELS.items():
        require(checksum(m.OUT/"audit.json")==h and parse(m.OUT/"plan.json")==m.plan(), "Changed study")
        models[m.OUT.name] = dict(audit=h, plan=checksum(m.OUT/"plan.json"))
    for name,h in DISPATCH.items():
        folder = ROOT/name
        require(checksum(folder/"audit.json")==h and parse(folder/"checked.json")==
                dict(sha=h,plan=checksum(folder/"plan.json")), "Dispatch reference changed")
    transfer = routes.plan("visual_kd")
    sources = {**transfer["sources"],**WEIGHTS}
    require(set(sources)==set(CURRENT) and all(checksum(routes.trial.OUT/(k+".json"))==v
            for k,v in sources.items()), "Missing 4B control")
    files = ("scripts/mask_limits.py","scripts/vision_routes.py","scripts/land_detail_audit.py",
             "scripts/temporal_audit.py","scripts/land_error_distance.py","scripts/scale_change_audit.py")
    return dict(train=DIGEST, val=SAT_SHA, cd=CD_SHA, models=models, dispatch=DISPATCH, base=PRIOR, sources=sources,
                temporal={k:temporal_audit.SOURCE[k] for k in ("inference","validation")},
                code={p:checksum(Path(p)) for p in files}, diagnostic=True)


def land(cfg):
    tr = training("land")
    root,rows = validation("land",tr)
    grouped = defaultdict(list)
    for r in rows:
        grouped[key(r)].append(r)
    source = dist.palette.source.OUT
    index = parse(source/"index.json")
    require(len(rows)==1000 and len(grouped)==500 and set(grouped)==set(index) and
            set(grouped).isdisjoint(map(key,tr)) and len({r["group"] for r in rows})==79,
            "Different land panel")
    readers = {}
    base = parse(source/"audit.json")["rows"]
    reference = {k:base[k] for k in dist.BASE}
    for m in MODELS:
        readers[m] = checked(m,m.build,m.STEPS,cfg["models"][m.OUT.name]["plan"])[0]
        scores = parse(m.OUT/"audit.json")
        require(scores["val"]==SAT_SHA and scores["labels"]==list(LABELS), "Wrong validation schema")
        for name in m.ARMS:
            if m!=land_contrast or name=="line_pair":
                reference[name] = scores["rows"][name]
    arms = list(reference)
    require(len(arms)==15 and arms[2]=="to_center_boundary" and arms[9]=="line_pair", "Wrong families")

    def one(tile):
        routes.guard(OUT)
        f = source/(tile+".npz")
        require(checksum(f)==index[tile], "Changed base maps")
        with np.load(f,allow_pickle=False) as data:
            maps = {k:data[k] for k in dist.BASE}
        for read in readers.values():
            maps.update(read(tile))
        x = np.stack([maps[k] for k in arms])
        require(x.shape==(15,512,512) and x.dtype==np.uint8 and x.max()<=10, "Invalid source maps")
        a,b = grouped[tile]
        require(a["mask"]==b["mask"] and a["group"]==b["group"] and a["foreground"]!=b["foreground"],
                "Unmatched image")
        y = target(root,a)
        return {r["foreground"]:land_counts(x,y,r["foreground"]) for r in (a,b)}

    counts = defaultdict(list)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,sample in enumerate(pool.map(one,grouped),1):
            for j,v in sample.items():
                counts[j].append(v)
            if i%100==0:
                print("Land count",i,flush=True)
    result = {}
    for j,label in enumerate(LABELS[1:],1):
        mats,fn,fp = zip(*counts[j])
        values = np.stack(mats)
        g = values[:,0,0]+values[:,0,2]
        require(len(g)==100 and (g==0).sum()==20, "Unexpected support")
        for i,k in enumerate(arms):
            ref = reference[k]["counts"][label]
            require(list(values[:,i].sum(0))==[ref[x] for x in ("tp","fp","fn")] and
                    values[g==0,i,1].sum()==ref["empty_fp"], "Reference pixel count mismatch")
        row = {k:limits(values[:,:n]) for k,n in zip(GROUPS,(3,9,15),strict=True)}
        gold = int(g.sum())
        row.update(gold=gold,shared_fn=sum(fn),shared_fp=sum(fp),pixel=(gold-sum(fn))/(gold+sum(fp)))
        require(row["base"]["mask"]<=row["generated"]["mask"]<=row["all"]["mask"]<=row["pixel"],
                "Nested bounds disagree")
        result[label] = row

    def macro(key, field=None):
        return sum(result[k][key][field] if field else result[k][key] for k in LABELS[1:8])/7
    return dict(rows=result,arms=arms,seven={k:macro(k,"mask") for k in GROUPS},
                blank=macro("all","with_empty"),pixel=macro("pixel"),baseline=reference[arms[2]]["seven"][0])

def change(cfg):
    panel = temporal_audit.panel()
    data = temporal_audit.read_pairs(panel,cfg["temporal"])
    require(len(panel)==22248 and len({r["id"] for r in panel})==22248, "Incomplete validation")
    experts = [data["joint"],data["match"]]
    g,n = experts[0][:,3:].T
    small = (g>0)&(100*g<=n)
    require((g==0).sum()==12603 and small.sum()==3964 and (g*100>n).sum()==5681, "Different panel")
    refs = {}
    for name in DISPATCH:
        record = parse(ROOT/name/"audit.json")
        require(record["train"]==DIGEST and record["val"]==CD_SHA and record["policy"]=="compact",
                "Different dispatch protocol")
        for k,r in record["rows"].items():
            require(refs.setdefault(k,r["change"])==r["change"] and record["sources"][k]==cfg["sources"][k],
                    "Reference dispatch scores changed")

    def group(candidates):
        values = np.stack(candidates,1)
        require(np.all(values[:,:,3:]==values[:,:1,3:]) and
                np.all(values[:,:,:3].sum(2)<=n[:,None]) and
                np.all(values[:,:,0]+values[:,:,2]==g[:,None]), "Mismatched truths")
        return dict(all=limits(values[:,:,:3]),small=limits(values[small,:,:3]))

    rows,all_q = {},[]
    for job in CURRENT:
        routes.guard(OUT)
        verified = parse(routes.trial.OUT/(job+".json"))["rows"][job]
        raw = counts_by_id(routes.trial.map_joint.ROOT/job)
        q = np.array([raw[row["id"]] for row in panel],np.int64)
        dispatched,uses = routes.route(q,*experts)
        ref = refs[job]
        require(routes.trial.change(q)==verified["change"] and routes.trial.change(dispatched)==ref
                and sum(uses)==22248, "Changed compact scores")
        result = group([q,*experts])
        require(result["all"]["mask"]>=ref["cd"] and result["small"]["mask"]>=ref["small"]
                and result["small"]["common_misses"]<=ref["small_miss"]
                and result["small"]["can_half"]>=ref["areas"]["small"]["half"], "Invalid dispatch limit")
        rows[job] = dict(**result,cd=ref["cd"],small_iou=ref["small"],miss=ref["small_miss"])
        all_q.append(q)
    pool = group([*all_q,*experts])
    require(all(pool[v]["mask"]>=r[v]["mask"] for r in rows.values() for v in ("all","small")),
            "Adding options lowered the bound")
    return dict(n=len(panel),rows=rows,pool=pool)


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("prepare","score","check"), "CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path,audit = OUT/"plan.json",OUT/"audit.json"
        cfg = plan()
        if action=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg, "Plan changed")
        print("Plan",checksum(path),flush=True)
        if action=="prepare":
            return
        report = dict(plan=checksum(path),land=land(cfg),change=change(cfg),**cfg)
        if action=="score" and not audit.exists():
            write(audit,report)
        require(report==parse(audit) and plan()==cfg, "Replay mismatch")
        if action=="check":
            write(OUT/"checked.json",dict(plan=checksum(path),sha=checksum(audit)))
        print(action,checksum(audit),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
