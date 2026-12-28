"""CPU replay of verified RGB adapters with the same deployable expert router.

Uses only predicted areas to choose a mask. If the original mask survives we
reuse its verified counts, so no pixel geometry is inferred from those counts.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import sys

import numpy as np
import torch

from qwen_rs.auto_experts import decide, TEMPORAL
from qwen_rs.temporal_review import choices
from qwen_rs.change_presence import select
from scripts import change_islands as src, consensus_dispatch as policy
from scripts import refinement_job as job, transfer_audit as audit
from scripts.map_data import DIGEST, CD_SHA, SAT_SHA, training, validation, rgb, target, write
from scripts.night import checksum, parse, require
from scripts.transfer_controls import localization

OUT = job.ROOT/"expert"
REF = "2ecce40ce032fb48c8d5a1f0a011736a1a10d01dd1cb22d52e95aa38617ed26c"


def source(k):
    if k in job.REPORTS:
        path = job.old.MAP/"evidence-audit"/(k+".json")
        root,digest = job.old.ROOT,job.REPORTS[k]
    else:
        require(k in job.JOBS,"Unknown study")
        path = job.ROOT/(k+".audit.json")
        meta = parse(job.ROOT/(k+".verified.json"))
        require(meta["plan"]==checksum(job.ROOT/"ready.json"),"Unverified new model")
        root,digest = job.ROOT,meta["sha"]
    require(checksum(path)==digest,"Changed validation audit")
    row = parse(path)["rows"][k]
    folder = root/k
    require(checksum(folder/"final/rs.safetensors")==row["weights"] and
            checksum(folder/"change/review.jsonl")==row["records"] and
            checksum(folder/"change/result.json")==row["sha"] and
            row["detector"]["n"]==2784 and all(row[v]["routed"]==1000 for v in audit.VIEWS),
            "Unmatched model or routing")
    return row,folder,digest


def evaluate(keys):
    root,rows = validation("change",training("change"))
    require(len(rows)==22248 and rows==src.temporal.panel() and
            all(decide("change",r["instruction"],[r["size"][::-1]]*2)[0]==TEMPORAL for r in rows),
            "Changed change queries")
    src.guard()
    require(checksum(policy.OUT/"audit.json")==REF and parse(policy.OUT/"checked.json")["sha"]==REF,
            "Unknown deployment baseline")
    reference = parse(policy.OUT/"audit.json")
    maps,_ = policy.prior.dispatched_land()
    require(reference["segment"]==maps,"Map dispatch drift")
    print("Map verified",maps["seven"],flush=True)
    logs = src.records()
    models = src.temporal.read_pairs(rows,{k:src.temporal.SOURCE[k] for k in ("inference","validation")})
    joint,match = models["joint"],models["match"]
    roster = parse(src.OUT/"private-roster.json")
    require(src.stamp(roster)==parse(src.OUT/"prepared.json"),"Changed match roster")
    binding = checksum(src.OUT/"prepared.json")
    files = {}
    sealed = parse(src.OUT/"audit.json")
    require(checksum(src.OUT/"audit.json")==policy.study.regime.REFERENCE,"Unverified match subsets")
    for j,digest in enumerate(sealed["workers"]):
        f = src.OUT/f"worker{j}.json"
        require(checksum(f)==digest,"Changed match cache")
        files.update(parse(f))
    tasks = {}
    for k in keys:
        row,folder,digest = source(k)
        counts = audit.counts_by_id(folder)
        q = np.array([counts[r["id"]] for r in rows],np.int64)
        require(audit.change(q)==row["change"] and np.array_equal(q[:,3:],joint[:,3:]),
                "Changed per-image metrics")
        idx = choices(src.areas(q),src.areas(joint),src.areas(match),q[:,4])["compact"]
        direct = np.where((idx==1)[:,None],joint,np.where((idx==2)[:,None],match,q))
        tasks[k] = dict(row=row,digest=digest,q=q,idx=idx,direct=direct,
                        vote=direct.copy(),rescue=direct.copy())
    # Every queried area here is tp + fp, i.e. the size of the prediction.
    active = np.flatnonzero(np.logical_or.reduce([src.areas(v["q"])>v["q"][:,4]//100
                                                for v in tasks.values()]))
    empty = np.flatnonzero(np.logical_or.reduce([src.areas(v["q"])==0 for v in tasks.values()]))
    indices = np.union1d(active,empty)
    print("Replay",len(active),"large,",len(empty),"empty",flush=True)

    def one(i):
        row = rows[i]
        data = src.packed(row,i,logs)
        masks = dict(zip(src.ev.MODELS,src.ev.unpack(data,row["size"]),strict=True))
        control,equal = masks["control"],masks["equal"]
        j = masks["joint"]
        require(j.sum()==src.areas(joint[i:i+1])[0],"Different joint area")
        out = {}
        for k,v in tasks.items():
            n = j.size
            qa = int(v["q"][i,:2].sum())
            if qa==0:
                # Secondary diagnostic. Only add a small component supported by all three votes.
                add = j & control & equal
                if 0<int(add.sum())<=n//100:
                    out[k] = ("empty",add)
            if qa<=n//100:
                continue
            idx = int(v["idx"][i])
            require(idx in (1,2),"Unexpected expert")
            area = int(v["direct"][i,:2].sum())
            candidate = int(select(qa,area,int(control.sum()),int(equal.sum()),n)["shrink"])
            if not candidate or (control if candidate==1 else equal).sum()<=n//100:
                continue
            initial = j
            if idx==2:
                if str(i) not in files:
                    return i,None
                require(checksum(src.OUT/f"{i}.json")==files[str(i)],"Match drift")
                initial = src.load_mask(i,row,roster,binding)
            mask,ch = policy.expert.review(qa,initial,control,equal)
            require(ch==candidate and initial.sum()==area,"Changed vote gate")
            out[k] = ("large",mask)
        if not out:
            return i,{}
        y = target(root,row)
        return i,{k:(kind,src.temporal.study.base.count(mask,y)) for k,(kind,mask) in out.items()}

    missing = []
    def update(i,out):
        if out is None:
            missing.append(i)
            return
        for k,(kind,counts) in out.items():
            if kind=="large":
                tasks[k]["vote"][i] = counts
            tasks[k]["rescue"][i] = counts
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0,len(indices),512):
            src.guard()
            for i,out in pool.map(one,indices[start:start+512]):
                update(i,out)
            if start%2048==0:
                print("Processed",start,"missing",len(missing),flush=True)
    if missing:
        # Newly large predictions can require uncached match masks. Recompute with the exact frozen encoders.
        study = src.temporal.study
        nets,mark = study.frozen(training("change"))
        require(mark==src.temporal.SOURCE["inference"],"Changed match weights")
        encoders = study.base.cache.aligned.encoder(),study.vision.visual.encoder()
        for i in missing.copy():
            r = rows[i]
            replay = src.temporal.ev.predict(nets,encoders,rgb(root,r))
            source_mask = src.packed(r,i,logs)[src.ev.MODELS.index("joint")]
            require(np.array_equal(np.packbits(replay["joint"],axis=1),source_mask),"Replay drift")
            packed = src.packed(r,i,logs)
            masks = dict(zip(src.ev.MODELS,src.ev.unpack(packed,r["size"]),strict=True))
            for k,v in tasks.items():
                qa = int(v["q"][i,:2].sum())
                seed = (None,masks["joint"],replay["match"])[int(v["idx"][i])]
                if qa>masks["joint"].size//100:
                    require(seed.sum()==v["direct"][i,:2].sum(),"Match shape drift")
                    result,_ = policy.expert.review(qa,seed,masks["control"],masks["equal"])
                    update(i,{k:("large",src.temporal.study.base.count(result,target(root,r)))})
                elif qa==0:
                    add = masks["joint"] & masks["control"] & masks["equal"]
                    if 0<int(add.sum())<=add.size//100:
                        update(i,{k:("empty",src.temporal.study.base.count(add,target(root,r)))})
    for k,v in tasks.items():
        def compare(u):
            a,b = v["q"],v[u]
            return dict(change=audit.change(b),effects=audit.paired_change(a,b),localization=localization(a,b))
        res = dict(job=k,source=v["digest"],weights=v["row"]["weights"],train=DIGEST,cd=CD_SHA,sat=SAT_SHA,
                   reference=REF,policy="auto-consensus",segment=maps,detector=v["row"]["detector"],
                   routes=np.bincount(v["idx"],minlength=3).tolist(),direct=compare("direct"),
                   vote=compare("vote"),rescue=compare("rescue"),code=checksum(Path(__file__)))
        yield k,res


if __name__=="__main__":
    require(not torch.cuda.is_available() and sys.argv[1] in ("score","check"),"CPU-only replay")
    # Replaying the temporal cache needs the same CPU reductions as temporal_eval.
    torch.set_num_threads(8)
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for k,v in evaluate(sys.argv[2:]):
            f = OUT/(k+".json")
            if sys.argv[1]=="score" and not f.exists():
                write(f,v)
            require(parse(f)==v,"Unreproducible expert results")
            if sys.argv[1]=="check":
                write(OUT/(k+".verified.json"),dict(sha=checksum(f)))
            print(k,checksum(f),flush=True)
