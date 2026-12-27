"""Preserve old connected components of a live two-expert dispatch. No training or label tuning."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.auto_experts import TEMPORAL, decide
from qwen_rs.change_islands import MODES, preserve
from qwen_rs.change_presence import select
from qwen_rs.temporal_review import choices
from scripts import change_presence as parent, temporal_audit as temporal
from scripts.map_data import ROOT, DIGEST, CD_SHA, training, validation, rgb, target, key, write
from scripts.night import checksum, parse, require
from scripts.scale_change_audit import counts_by_id


OUT = ROOT/"cd-islands"
REFERENCE = "e76a297766e0f5abbb793308b66bad0100dcf1498b82ed78e24a67fd089edafc"
PARENT = "e3106c61464472002ec095d2360890490e83ac186bf6e000a4082988572159e8"
CHECK = "6785f29db4143abad924458509d862325d6e368177b9a653b355746300dcb7c3"
N,PARTS = 22248,8
ev,trial = parent.ref.ev,parent.trial
JOBS = tuple(parent.previous.SOURCES)
BITS = np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1,dtype=np.uint8)


def guard():
    parent.guard()
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    guard()
    require(checksum(parent.OUT/"audit.json")==REFERENCE and checksum(parent.OUT/"plan.json")==PARENT
            and parse(parent.OUT/"plan.json")==parent.plan() and checksum(parent.OUT/"checked.json")==CHECK
            and parse(parent.OUT/"checked.json")==dict(plan=PARENT,sha=REFERENCE), "Changed original comparison")
    files = ("scripts/change_islands.py","qwen_rs/change_islands.py","scripts/run_change_islands.sh",
             "scripts/temporal_eval.py","scripts/temporal_train.py","scripts/temporal_audit.py",
             "qwen_rs/temporal_review.py","scripts/change_presence.py","scripts/map_data.py")
    return dict(train=DIGEST,val=CD_SHA,n=N,reference=REFERENCE,parent=PARENT,
                modes=list(MODES),jobs=list(JOBS),primary="p_visual_kd bounded - compact",
                matched="bounded - shrink",connectivity=8,small=.01,threshold=.5,parts=PARTS,
                repeats=2000,seed=42,code={p:checksum(Path(p)) for p in files})


def records():
    parent.ref.parent_report()
    logs = {}
    for i in range(ev.study.PARTS):
        block = parse(ev.OUT/f"worker{i}.json")
        require(len(block)==N//ev.study.PARTS and not set(logs).intersection(block),"Duplicate masks")
        logs.update(block)
    require(len(logs)==N,"Missing mask index")
    return logs


def packed(row,i,logs):
    data,meta = ev.OUT/f"pair-{i:05}.npy",ev.OUT/f"pair-{i:05}.json"
    require(checksum(meta)==logs[meta.name] and parse(meta)==dict(config=parent.ref.FROZEN,i=i,
            key=key(row),sha=checksum(data)), "Mismatched temporal prediction")
    arr = np.load(data,allow_pickle=False)
    w,h = row["size"]
    require(arr.shape==(len(ev.MODELS),h,w//8) and arr.dtype==np.uint8,"Invalid packed masks")
    return arr


def areas(counts):
    return counts[:,0]+counts[:,1]


def decisions(rows,logs):
    original = parse(parent.OUT/"audit.json")
    masks = temporal.read_pairs(rows,{k:temporal.SOURCE[k] for k in ("inference","validation")})
    joint,match = masks["joint"],masks["match"]
    ja,ma,pixels = areas(joint),areas(match),joint[:,4]

    def read(i):
        if i%512==0:
            guard()
        a = packed(rows[i],i,logs)
        return [int(BITS[a[ev.MODELS.index(k)]].sum()) for k in ("joint","control","equal")]

    with ThreadPoolExecutor(max_workers=4) as pool:
        seen,control,equal = np.array(list(pool.map(read,range(N))),np.int64).T
    require(np.array_equal(seen,ja),"Joint area drift")
    result = {}
    for job in JOBS:
        src = trial.verify(job)
        require(src==parse(trial.OUT/(job+".json")),"Different joint model")
        prior = original["rows"][job]
        info = src["rows"][job]
        raw = counts_by_id(trial.map_joint.ROOT/job)
        q = np.array([raw[r["id"]] for r in rows],np.int64)
        b,_ = parent.vision.route(q,joint,match)
        require(info["weights"]==prior["weights"] and info["detector"]["n"]==2784
                and info["detector"]["f1"]==prior["det"] and all(info[k]["routed"]==1000 for k in trial.VIEWS)
                and trial.change(q)==info["change"] and trial.change(b)==prior["baseline"],"Unmatched dispatch")
        old = choices(areas(q),ja,ma,pixels)["compact"]
        new = select(areas(q),areas(b),control,equal,pixels)["shrink"]
        require(np.bincount(new,minlength=3).tolist()==prior["modes"]["shrink"]["routes"]
                and (old[new>0]>0).all(),"Wrong proposal gate")
        result[job] = old,new,b
    # For a large Qwen mask, selection depends only on expert areas, not which Qwen produced it.
    a = np.zeros((N,2),np.uint8)
    for old,new,_ in result.values():
        active = new>0
        both = active&(a[:,1]>0)
        require(np.array_equal(old[both],a[both,0]) and np.array_equal(new[both],a[both,1]),
                "Incompatible experts on the same pair")
        a[active] = np.stack([old[active],new[active]],1)
    slots = np.flatnonzero(a[:,0]==2)
    roster = {str(i):dict(tile=key(rows[i]),area=int(ma[i])) for i in slots}
    require(len(slots)>=PARTS and all(x["area"] for x in roster.values()),"Unexpected match subset")
    return roster,result,a,joint,match


def inputs():
    rows = temporal.panel()
    root,val = validation("change",training("change"))
    require(rows==val and len(rows)==N and all(decide("change",r["instruction"],
            [r["size"][::-1]]*len(r["images"]))[0]==TEMPORAL for r in rows),"Different validation panel")
    logs = records()
    return (root,rows,logs,*decisions(rows,logs))


def stamp(roster):
    return dict(plan=checksum(OUT/"plan.json"),index=checksum(OUT/"private-roster.json"),
                n=len(roster),parts=PARTS)


def parts(roster,part):
    return sorted(map(int,roster))[part::PARTS]


def load_mask(i,row,roster,stamp_id):
    path = OUT/f"{i}.npy"
    w,h = row["size"]
    record = OUT/f"{i}.json"
    require(parse(record)==dict(binding=stamp_id,i=i,key=key(row),sha=checksum(path)),
            "Wrong match record")
    mask = np.load(path,allow_pickle=False)
    require(mask.shape==(h,w//8) and mask.dtype==np.uint8 and
            roster[str(i)]==dict(tile=key(row),area=int(BITS[mask].sum())),"Mismatched match area")
    return np.unpackbits(mask,axis=1).astype(bool)


def worker(part,roster):
    guard()
    root,rows = validation("change",training("change"))
    logs = records()
    nets,binding = temporal.study.frozen(training("change"))
    require(binding==temporal.SOURCE["inference"],"Changed match weights")
    stamp_id = checksum(OUT/"prepared.json")
    ids = parts(roster,part)
    marker = OUT/f"worker{part}.json"
    encoders = None
    files = {}
    for n,i in enumerate(ids,1):
        guard()
        row = rows[i]
        require(key(row)==roster[str(i)]["tile"] and row["split"]=="val","Wrong input")
        data,meta = OUT/f"{i}.npy",OUT/f"{i}.json"
        if not meta.exists():
            require(not marker.exists(),"Cannot replace a published prediction")
            if encoders is None:
                encoders = temporal.study.base.cache.aligned.encoder(),temporal.study.vision.visual.encoder()
            replay = temporal.ev.predict(nets,encoders,rgb(root,row))
            reference = packed(row,i,logs)[ev.MODELS.index("joint")]
            require(np.array_equal(np.packbits(replay["joint"],axis=1),reference),
                    "Replayed encoder does not match the original")
            tmp = data.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f,np.packbits(replay["match"],axis=1),allow_pickle=False)
            tmp.replace(data)
            write(meta,dict(binding=stamp_id,i=i,key=key(row),sha=checksum(data)))
        load_mask(i,row,roster,stamp_id)
        files[str(i)] = checksum(meta)
        if n==1 or n%10==0 or n==len(ids):
            write(OUT/f"progress{part}.json",dict(binding=stamp_id,n=n,total=len(ids)))
            print("match",part,n,len(ids),flush=True)
    if not marker.exists():
        write(marker,files)
    require(parse(marker)==files,"Changed worker")

def score(action,prepared):
    root,rows,logs,roster,selection,active,joint,match = inputs()
    require(roster==prepared, "Changed match cohort")
    stamp_id = checksum(OUT/"prepared.json")
    files = {}
    workers = []
    for part in range(PARTS):
        block = OUT/f"worker{part}.json"
        ids = parts(roster,part)
        require(parse(OUT/f"progress{part}.json")==dict(binding=stamp_id,n=len(ids),total=len(ids))
                and set(parse(block))==set(map(str,ids)), "Incomplete match worker")
        files.update(parse(block))
        workers.append(checksum(block))
    require(set(files)==set(roster),"Missing match masks")
    counts = {k:np.zeros((N,5),np.int64) for k in MODES}
    changed = {k:np.zeros(N,bool) for k in MODES}
    overflow = {k:np.zeros(N,bool) for k in ("bounded","small_bounded")}
    indices = np.flatnonzero(active[:,1]).tolist()

    def one(i):
        r = rows[i]
        old,idx = active[i]
        arr = ev.unpack(packed(r,i,logs),r["size"])
        masks = dict(zip(ev.MODELS,arr,strict=True))
        if old==2:
            require(files[str(i)]==checksum(OUT/f"{i}.json"),"Changed private record")
            before = load_mask(i,r,roster,stamp_id)
        else:
            before = masks["joint"]
        new = masks[("control","equal")[idx-1]]
        options = preserve(before,new)
        require(tuple(options)==MODES and not np.any(new&~options["detached"]) and
                not np.any(options["detached"]&~options["small"]),"Inconsistent proposals")
        grown = {k:bool((m!=new).any()) for k,m in options.items()}
        over = {k:bool(options[ref].sum()>before.sum()) for k,ref in
                (("bounded","detached"),("small_bounded","small"))}
        digest = hashlib.sha256(np.packbits(np.stack(list(options.values())),axis=2)).digest()
        # Only after the masks and their digest are fixed, open this pair's validation annotation.
        y = target(root,r)
        def count(m):
            return temporal.study.base.count(m,y)
        require(count(masks["joint"])==joint[i].tolist() and
                count(before)==(joint if old==1 else match)[i].tolist(),"Original mask count drift")
        return i,digest,{k:count(v) for k,v in options.items()},grown,over

    h = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(indices),100):
            guard()
            batch = indices[start:start+100]
            for i,digest,values,diff,over in pool.map(one,batch):
                h.update(i.to_bytes(4,"little")+digest)
                for k,v in values.items():
                    counts[k][i] = v
                    changed[k][i] = diff[k]
                for k,v in over.items():
                    overflow[k][i] = v
            n = start+len(batch)
            write(OUT/"status.json",dict(binding=stamp_id,stage=action,n=n,total=len(indices)))
            if n%2000==0 or n==len(indices):
                print(action,n,len(indices),flush=True)
    baseline = parse(parent.OUT/"audit.json")
    reports = {}
    for job,(old,new,b) in selection.items():
        guard()
        use = new>0
        item = baseline["rows"][job]
        routed = {k:np.where(use[:,None],v,b) for k,v in counts.items()}
        anchor = routed["shrink"]
        modes = {}
        for k,z in routed.items():
            effect = trial.paired_change(b,z)
            score = trial.change(z)
            local = parent.vision.controls.localization(b,z)
            delta = parent.transitions(b,z)
            require(np.array_equal(areas(b)>0,areas(z)>0) and
                    not effect["empty"]["added"] and not effect["empty"]["removed"],"Presence drift")
            if k=="shrink":
                ref = item["modes"][k]
                require(score==ref["change"] and effect==ref["vs_base"] and local==ref["localization"]
                        and delta==ref["transitions"],"Unmatched starting point")
            if k in overflow:
                require((areas(z)<=areas(b)).all() and all(effect["fp_delta"][f]<=0 for f in
                        ("any_empty","medium_empty","large_empty","empty_fp")),"Area budget violation")
            modes[k] = dict(change=score,vs_base=effect,vs_shrink=trial.paired_change(anchor,z),
                            localization=local,transitions=delta,modified=int((use&changed[k]).sum()),
                            restored=int((use&overflow[k]).sum()) if k in overflow else 0)
        reports[job] = dict(weights=item["weights"],det=item["det"],baseline=item["baseline"],modes=modes,
                            joint=int((use&(old==1)).sum()),match=int((use&(old==2)).sum()))
    return dict(rows=reports,segment=baseline["segment"],workers=workers,predictions=h.hexdigest(),
                prepared=stamp_id,matched=len(roster),active=len(indices))


def smoke():
    rows = training("change")
    require(len(rows)==13200 and all(r["split"]=="train" for r in rows),"Need training fixtures")
    nets,binding = ev.study.frozen(rows,parent.ref.FROZEN["plan"])
    require(binding==parent.ref.FROZEN["inference"],"Unexpected model")
    base = ev.study.parent
    index = base.checked(rows)[0]
    for side in (512,1024):
        r = next(r for r in rows if r["size"]==[side,side] and target(base.DATA,r).any())
        tile = key(r)
        x = np.stack(rgb(base.DATA,r))
        z = base.base.cache.load(r,index[0][tile])
        v = base.vision.load(r,index[1][tile])
        masks = ev.predict(nets,*[torch.from_numpy(a)[None] for a in (x,z,v)])
        packed_maps = ev.packed(masks)
        require(np.array_equal(BITS[packed_maps].sum((1,2)),[m.sum() for m in masks.values()]),
                "Different packed areas")
        original = target(base.DATA,r).astype(bool)
        test = original.copy()
        test.reshape(-1)[np.flatnonzero(original)[1::2]] = False
        variants = preserve(original,test)
        require(all(v.shape==(side,side) and v.dtype==np.bool_ for v in variants.values()),
                "Training geometry failed")
    print("Verified training grids, native and packed areas",flush=True)


def main(action):
    require(__debug__ and not torch.cuda.is_available() and
            action in ("prepare","score","check",*map(str,range(PARTS))),"Use the CPU image")
    torch.set_num_threads(8)
    OUT.mkdir(exist_ok=True)
    lock = "part"+action if action.isdigit() else "audit"
    with (OUT/(lock+".lock")).open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan()
        p,index,ready = OUT/"plan.json",OUT/"private-roster.json",OUT/"prepared.json"
        if action=="prepare" and not p.exists():
            write(p,cfg)
        from scripts.island_report import verify_plan, assemble
        saved = parse(p)
        verify_plan(action,checksum(p),saved,cfg)
        print("Plan",checksum(p),flush=True)
        if action=="prepare" and not ready.exists():
            smoke()
            roster = inputs()[3]
            if not index.exists():
                write(index,roster)
            require(parse(index)==roster,"Different cohort")
            write(ready,stamp(roster))
        roster = parse(index)
        require(parse(ready)==stamp(roster),"Changed deployment")
        if action=="prepare":
            print("Match masks to replay",len(roster),flush=True)
        elif action.isdigit():
            worker(int(action),roster)
        else:
            path = OUT/"audit.json"
            report = assemble(checksum(p),saved,score(action,roster),cfg["code"])
            if action=="score" and not path.exists():
                write(path,report)
            require(report==parse(path) and cfg==plan(),"Replay mismatch")
            print(action,checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
