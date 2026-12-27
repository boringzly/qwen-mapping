"""Fixed temporal majority vs compact dispatch. Bounds are aggregate diagnostics only."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import change_consensus as prev
from scripts.map_data import ROOT, target, training, validation, write
from scripts.mask_limits import limits
from scripts.night import checksum, parse, require


S = prev.SRC
OUT = ROOT/"cd-overlap"
BASE = "05a40977f3ea3a1d5a1340a76e286b26a051c46e882181d181fd7694776ef7a7"
SEAL = "11a349ba0063f33348d50ba50deeaf81e680bc23e3383a963919d167768291b6"
MODELS = ("joint","control","equal","sparse","local")
JOB = "p_visual_kd"


def guard():
    prev.guard()
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    guard()
    require(S.ev.MODELS==MODELS and checksum(prev.OUT/"audit.json")==BASE and
            checksum(prev.OUT/"verified.sha256")==SEAL and parse(prev.OUT/"plan.json")==prev.plan(),
            "Changed consensus reference")
    require(checksum(S.ev.OUT/"audit.json")==S.parent.previous.ANCHOR,"Changed five experts")
    files = ("scripts/change_overlap.py","scripts/mask_limits.py","scripts/change_consensus.py",
             "scripts/transfer_audit.py","scripts/change_islands.py","scripts/temporal_balance_eval.py")
    return dict(train=S.DIGEST,val=S.CD_SHA,n=22248,job=JOB,source=BASE,models=list(MODELS),
                original=S.parent.previous.ANCHOR,threshold=.5,small=.01,seed=42,repeats=2000,
                primary="fixed compact routing, replace only joint with three-of-five majority",
                code={p:checksum(Path(p)) for p in files})


def ballots(a):
    """Packed bytes. Sorting network across masks, independently for every bit."""
    if a.dtype!=np.uint8 or a.ndim!=3 or len(a)!=5 or not a.size:
        raise ValueError("Expect five aligned packed masks")
    x = list(a)
    for i,j in ((0,1),(3,4),(2,4),(2,3),(1,4),(0,3),(0,2),(1,3),(1,2)):
        x[i],x[j] = x[i]|x[j],x[i]&x[j]
    return np.stack(x)  # >=1 through >=5, without looking at the annotation


def tally(a,ranked,y):
    gold = np.packbits(y,axis=1)
    require(y.shape==(a.shape[1],8*a.shape[2]) and a.shape==ranked.shape,"Grid mismatch")
    def mass(m):
        return S.BITS[m].sum((1,2),dtype=np.int64)
    positive = int(S.BITS[gold].sum())
    v = np.concatenate([a,ranked])
    tp = mass(v & gold)
    fp = mass(v)-tp
    return np.stack([tp,fp,positive-tp,np.full_like(tp,positive),np.full_like(tp,y.size)],1)


def ceiling(any_mask,all_mask,extras=()):
    """Five exact masks, optionally plus candidates known only by per-image counts.

    Optimistically assign extra TP to uncovered positives and extra TN to shared
    false positives first. This relaxes location, never creates a prediction.
    """
    t,_,_,p,n = any_mask.T
    f = all_mask[:,1]
    for extra in extras:
        require(np.array_equal(extra[:,3:],any_mask[:,3:]),"Different annotation totals")
        t = np.minimum(p,t+extra[:,0])
        f = np.maximum(0,f-(n-p-extra[:,1]))
    total = int(p.sum())
    require(total>0 and np.all((t>=0)&(t<=p)&(f>=0)&(f<=n-p)), "Invalid overlap counts")
    return dict(tp=int(t.sum()),fp=int(f.sum()),fn=int((p-t).sum()),positive=total,
                miss=int(((t==0)&(p>0)).sum()),half=int(((2*t>=p+f)&(p>0)).sum()),
                iou=int(t.sum())/(total+int(f.sum())),recall=int(t.sum())/total)


def summarize(tab,extra,selector):
    x = tab[selector]
    a = [v[selector] for v in extra]
    direct = limits(x[:,:5,:3])
    full = limits(np.concatenate([x[:,:5,:3],np.stack(a,1)[:,:,:3]],1))
    exact = ceiling(x[:,5],x[:,9])
    loose = ceiling(x[:,5],x[:,9],a)
    require(direct["mask"]<=exact["iou"]<=loose["iou"] and direct["mask"]<=full["mask"]<=loose["iou"]
            and direct["common_misses"]==exact["miss"] and full["common_misses"]==loose["miss"]
            and direct["can_half"]<=exact["half"]<=loose["half"], "Inconsistent ceilings")
    counts = x[:,5:,:2].sum(axis=0)
    by_votes = np.vstack((counts[:-1]-counts[1:],counts[-1]))
    require(np.all(by_votes>=0) and np.array_equal(by_votes.T@np.arange(1,6),x[:,:5,:2].sum((0,1))),
            "Unbalanced vote counts")
    return dict(n=len(x),masks=direct,expanded=full,pixels=exact,relaxed=loose,votes=by_votes.tolist())


def score():
    root,rows = validation("change",training("change"))
    require(rows==S.temporal.panel() and len(rows)==22248 and len({r["id"] for r in rows})==22248,
            "Different validation cases")
    data = S.temporal.read_pairs(rows,{k:S.temporal.SOURCE[k] for k in ("inference","validation")})
    parent = S.parent.ref.parent_report()
    logs = S.records()
    tab = np.empty((len(rows),10,5),np.int64)

    def one(i):
        row = rows[i]
        a = S.packed(row,i,logs)
        ranked = ballots(a)
        return tally(a,ranked,target(root,row))

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(rows),256):
            guard()
            ids = range(start,min(start+256,len(rows)))
            tab[start:start+len(ids)] = list(pool.map(one,ids))
            if start%4096==0:
                print("Recounted",start+len(ids),len(rows),flush=True)
    joint,match = data["joint"],data["match"]
    require(np.array_equal(tab[:,0],joint) and np.all(np.diff(tab[:,5:,:2],axis=1)<=0),
            "Mismatched joint or cumulative votes")
    for i,name in enumerate(MODELS):
        require(S.trial.change(tab[:,i])==parent["rows"][name]["change"],"Changed expert score")
    reference = parse(prev.OUT/"audit.json")["rows"][JOB]
    meta = S.trial.verify(JOB)
    raw = S.counts_by_id(S.trial.map_joint.ROOT/JOB)
    q = np.array([raw[r["id"]] for r in rows],np.int64)
    prior = meta["rows"][JOB]
    require(meta==parse(S.trial.OUT/(JOB+".json")) and S.trial.change(q)==prior["change"] and
            prior["weights"]==reference["weights"] and prior["detector"]["f1"]==reference["det"],
            "Wrong Qwen checkpoint")
    selection = S.choices(S.areas(q),S.areas(joint),S.areas(match),q[:,4])["compact"]
    base = np.stack([q,joint,match],1)[np.arange(len(q)),selection]
    require(S.trial.change(base)==reference["baseline"],"Inconsistent compact routing")
    majority = tab[:,7]
    routed = np.where((selection==1)[:,None],majority,base)
    p,n = q[:,3:].T
    buckets = dict(all=n>0,small=(p>0)&(100*p<=n),large=100*p>n)
    require([int(b.sum()) for b in buckets.values()]==[22248,3964,5681],"Wrong area strata")
    summary = {k:summarize(tab,[q,match],m) for k,m in buckets.items()}
    return dict(rows=summary,selection=np.bincount(selection,minlength=3).tolist(),
                weights=prior["weights"],det=reference["det"],baseline=reference["baseline"],
                majority=prev.regime.effects(joint,majority),routed=prev.regime.effects(base,routed))


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("prepare","score","check"),"CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan()
        path,audit = OUT/"plan.json",OUT/"audit.json"
        if action=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Changed protocol")
        digest = checksum(path)
        print("plan",digest,flush=True)
        if action=="prepare":
            return
        report = dict(plan=digest,**cfg,**score())
        require(cfg==plan(),"Sources changed")
        if action=="score" and not audit.exists():
            write(audit,report)
        require(report==parse(audit),"Recount differs")
        sha = checksum(audit)
        if action=="check":
            write(OUT/"checked.json",dict(plan=digest,sha=sha))
        print(action,sha,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
