"""Frozen pixel vs connected-component review on the whole binary change panel."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.auto_experts import TEMPORAL, decide
from qwen_rs.change_components import proposals, gate, VARIANTS
from scripts import temporal_balance_eval as ev, vision_routes as vision
from scripts.map_data import ROOT, CD_SHA, DIGEST, key, target, training, validation, write
from scripts.night import checksum, parse, require
from scripts.scale_change_audit import counts_by_id
from scripts.transfer_controls import localization

OUT = ROOT/"cd-components"
study,trial = ev.study,ev.trial
FROZEN = dict(plan="d8b785f39681ecfbc38faa598e0896e2652c5a6bb4468846a3034b139dd429a7",
              inference="da92d8fb380118fb342e8a1c95b8aded5379593a0aefb744268b2901f17de330")
SOURCES = {"q_vision":"880e2a1c80cce2544273085fd1e72a55476a57a1d11ce73d2e3aedbf993fb82b",
           "p_all":"97873a889c2adc7b631d86ce145afe37f11f79c449627376c74d5c7ea88d6448"}
VISION = ROOT/"vision-routes"/"vision"
CHALLENGERS = ("control","equal",*VARIANTS)
ARMS = (*ev.MODELS,*VARIANTS)
N = 22248


def guard():
    study.guard()
    vision.guard(VISION)
    require(not (OUT/"stop").exists(),"Paused review")


def plan():
    guard()
    require(parse(ev.OUT/"plan.json")==study.plan() and
            all(checksum(ev.OUT/(k+".json"))==v for k,v in FROZEN.items()) and
            parse(ev.OUT/"inference.json")==dict(plan=FROZEN["plan"],steps=3300,weights=checksum(ev.OUT/"step.pt")),
            "Different parent")
    require(checksum(VISION/"audit.json")=="633f9b5f2b55b2861b38e625957ac8e4d674ee5c8fbfaf5e7ecd08bb05227583" and
            checksum(VISION/"checked.json")=="c09e5f8c3b5a8b0700ba178346bd5a6afb13276c33430d364dd4fa606e252f18" and
            parse(VISION/"plan.json")==vision.plan("vision") and
            all(checksum(trial.OUT/(k+".json"))==v for k,v in SOURCES.items()),"Different sources")
    files = ("scripts/change_components.py","scripts/run_change_components.sh","qwen_rs/change_components.py",
             "scripts/vision_routes.py","scripts/temporal_balance_eval.py","scripts/transfer_audit.py",
             "scripts/transfer_controls.py","scripts/night_analysis.py","scripts/scale_change_audit.py")
    return dict(train=DIGEST,val=CD_SHA,n=N,frozen=FROZEN,vision=checksum(VISION/"audit.json"),
                compact=vision.REF,models=SOURCES,experts=list(ARMS),modes=list(CHALLENGERS),
                primary="q_vision regional vs compact",matched="regional vs control",connectivity=8,
                threshold=.5,small=.01,seed=42,repeats=2000,code={f:checksum(Path(f)) for f in files})


def inspect_masks(masks):
    variants = proposals(masks["control"],masks["equal"])
    require(tuple(variants)==VARIANTS and
            not np.any(variants["intersection"] & ~variants["regional"]) and
            not np.any(variants["regional"] & ~variants["linked"]) and
            not np.any(variants["regional"] & ~variants["keep_small"]) and
            not np.any((variants["linked"]|variants["keep_small"]) & ~masks["control"]),
            "Inconsistent mask subsets")
    return {**masks,**variants}


def smoke():
    rows = training("change")
    require(len(rows)==13200 and all(r["split"]=="train" for r in rows),"Training only")
    nets,binding = study.frozen(rows,FROZEN["plan"])
    require(binding==FROZEN["inference"],"Unexpected model")
    parent = study.parent
    index = parent.checked(rows)[0]
    for side in (512,1024):
        row = next(r for r in rows if r["size"]==[side,side])
        ident = key(row)
        x = np.stack(parent.rgb(parent.DATA,row))
        z = parent.base.cache.load(row,index[0][ident])
        v = parent.vision.load(row,index[1][ident])
        masks = ev.predict(nets,*[torch.from_numpy(a)[None] for a in (x,z,v)])
        decoded = dict(zip(ev.MODELS,ev.unpack(ev.packed(masks),row["size"]),strict=True))
        first,second = inspect_masks(masks),inspect_masks(decoded)
        require(tuple(first)==ARMS and all(first[k].shape==(side,side) and
                np.array_equal(first[k],second[k]) for k in ARMS),"Training smoke mismatch")
    print("Verified packed and native training predictions at both sizes",flush=True)


def parent_report():
    names = ["plan","smoke","inference","train","audit",*(f"worker{i}" for i in range(study.PARTS))]
    proofs = [checksum(ev.OUT/(n+".json"))+"  "+n+".json" for n in names]
    require((ev.OUT/"verified.sha256").read_text().splitlines()==proofs,"Incomplete or changed parent")
    r = parse(ev.OUT/"audit.json")
    require(r["config"]==FROZEN and r["val"]==CD_SHA and r["train"]==DIGEST and r["n"]==N
            and r["anchor_differences"]==0 and r["shards"]==[s[:64] for s in proofs[5:]],
            "Investigate changed original predictions")
    return r


def tally(root,rows,action):
    result = {k:np.empty((N,5),dtype=np.int64) for k in ARMS}
    records = {}
    for part in range(study.PARTS):
        worker = parse(ev.OUT/f"worker{part}.json")
        require(len(worker)==N//study.PARTS and not set(records).intersection(worker)
                and parse(ev.OUT/f"progress{part}.json")==dict(config=FROZEN,n=N//8,total=N//8),
                "Overlapping or unfinished worker")
        records.update(worker)
    require(len(records)==len(rows)==N,"Missing masks")

    def one(i):
        row = rows[i]
        mask,meta = ev.OUT/f"pair-{i:05}.npy",ev.OUT/f"pair-{i:05}.json"
        require(checksum(meta)==records[meta.name] and parse(meta)==dict(config=FROZEN,i=i,
                key=key(row),sha=checksum(mask)),"Invalid mask or validation row")
        arr = ev.unpack(np.load(mask,allow_pickle=False),row["size"])
        preds = inspect_masks(dict(zip(ev.MODELS,arr,strict=True)))
        digest = hashlib.sha256(np.packbits(np.stack([preds[k] for k in VARIANTS]),axis=2)).digest()
        # The post-processor has seen only binary predictions. Open the reference now.
        y = target(root,row).astype(bool)
        pos = int(np.count_nonzero(y))
        def count(m):
            t = int(np.count_nonzero(m & y))
            return t,int(np.count_nonzero(m))-t,pos-t,pos,y.size
        return digest,{k:count(m) for k,m in preds.items()}

    checksum_masks = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,N,100):
            guard()
            end = min(N,start+100)
            for i,(sha,counts) in enumerate(pool.map(one,range(start,end)),start):
                checksum_masks.update(sha)
                for k,x in counts.items():
                    result[k][i] = x
            write(OUT/"status.json",dict(stage=action,n=end,total=N,plan=checksum(OUT/"plan.json")))
            if end%2000==0 or end==N:
                print(action,end,N,flush=True)
    return result,checksum_masks.hexdigest()


def compare(z,q,baseline):
    return dict(change=trial.change(z),vs_control=trial.paired_change(baseline,z),
                vs_qwen=trial.paired_change(q,z),localization=localization(baseline,z))


def route(candidates,q,match,ref):
    baseline,routes = vision.route(q,candidates["joint"],match)
    require(ref["routes"]==routes and ref["change"]==trial.change(baseline),"Changed compact routing")
    use = gate(q[:,:2].sum(1),q[:,4])
    routed = {k:np.where(use[:,None],candidates[k],baseline) for k in CHALLENGERS}
    require(all(np.array_equal(a[~use],baseline[~use]) for a in routed.values()),"Small gate changed")
    result = {k:compare(a,q,baseline) for k,a in routed.items()}
    for k in VARIANTS:
        result[k]["vs_matched"] = trial.paired_change(routed["control"],routed[k])
    return dict(large=int(use.sum()),baseline=ref["change"],routes=routes,det=ref["det"],
                weights=ref["weights"],modes=result)


def score(action):
    anchor = parent_report()
    rows = study.audit.panel()
    root,val = validation("change",training("change"))
    require(rows==val and len(val)==N and
            all(decide("change",r["instruction"],[r["size"][::-1]]*len(r["images"]))[0]==TEMPORAL
                for r in val),"Change route drift")
    old = study.audit.read_pairs(rows,{k:study.audit.SOURCE[k] for k in ("inference","validation")})
    compact = parse(vision.compact.OUT/"audit.json")
    verified = parse(VISION/"audit.json")
    require(compact["segment"]==verified["segment"],"Unmatched maps")
    reference = dict(q_vision=verified["rows"]["q_vision"],p_all=compact["rows"]["p_all"])
    cases = {}
    for job in SOURCES:
        report = trial.verify(job)
        require(report==parse(trial.OUT/(job+".json")),"Different 4B reference")
        v = report["rows"][job]
        require(v["weights"]==reference[job]["weights"] and v["detector"]["f1"]==reference[job]["det"]
                and v["detector"]["n"]==2784 and all(v[k]["routed"]==1000 for k in trial.VIEWS),
                "Wrong detection or land dispatch")
        raw = counts_by_id(trial.map_joint.ROOT/job)
        cases[job] = np.array([raw[r["id"]] for r in rows],np.int64)
        require(trial.change(cases[job])==v["change"],"Different 4B counts")
    data,digest = tally(root,rows,action)
    require(np.array_equal(data["joint"],old["joint"]),"Changed original per-pair results")
    require(all(trial.change(data[k])==anchor["rows"][k]["change"] for k in ev.MODELS),
            "Parent score mismatch")
    independent = {k:dict(change=trial.change(data[k]),vs_control=trial.paired_change(data["control"],data[k]))
                   for k in CHALLENGERS}
    paired = {}
    for job,z in cases.items():
        guard()
        paired[job] = route(data,z,old["match"],reference[job])
    require(parent_report()==anchor,"Changed parent audit")
    return dict(plan=checksum(OUT/"plan.json"),parent=checksum(ev.OUT/"audit.json"),masks=digest,
                n=N,train=DIGEST,val=CD_SHA,segment=verified["segment"],independent=independent,rows=paired)


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("prepare","score","check"),"CPU only")
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    with (OUT/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan()
        path = OUT/"plan.json"
        if action=="prepare" and not path.exists():
            write(path,cfg)
        require(cfg==parse(path),"Different study")
        name = checksum(path)
        print("Plan",name,flush=True)
        pilot = OUT/"smoke.json"
        test = dict(plan=name,sizes=[512,1024],count=2)
        if action=="prepare" and not pilot.exists():
            smoke()
            write(pilot,test)
        require(parse(pilot)==test,"Verify training pilot")
        if action=="prepare":
            return
        path = OUT/"audit.json"
        result = score(action)
        if action=="score" and not path.exists():
            write(path,result)
        require(cfg==plan() and parse(path)==result,"Recount drift")
        print(action,checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
