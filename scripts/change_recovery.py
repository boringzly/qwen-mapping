"""Check recovery on fixed shared misses against the full validation population and FP budget."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import sys

import numpy as np

from scripts import atlas, change_expert as expert, detail, query, rescue, scale, shared_errors
from scripts import change_visibility as visible
from scripts.atlas_report import read_job
from scripts.change_strata import partition
from scripts.map_data import CD_SHA, ROOT, training, validation, write
from scripts.night import checksum, parse, read, require
from scripts.night_analysis import load_cases

OUT = ROOT/"change-recovery"
BATCH = {"tiles77":detail,"semantic77":query,"transport77":query}
VISIBILITY = "d1a637fe009d6efe5d64aa71e765fc0de0fd70a5b0233ceedfd8f7ebde8e421b"


def profile(counts,selected):
    t,f,g = counts[selected].T
    require(len(t)>0 and (t+g>0).all() and (counts[selected]>=0).all(),"Invalid positive subset")
    union = t+f+g
    return dict(n=len(t),hit=int((t>0).sum()),blank=int((t+f==0).sum()),
                disjoint=int(((t==0)&(f>0)).sum()),reached=int((10*t>=union).sum()),
                half=int((2*t>=union).sum()),fp=int(f.sum()),iou=float(t.sum()/union.sum()))


def expert_counts(train,rows,ids):
    root = expert.OUT
    plan = checksum(root/"plan.json")
    require(plan=="1170f5d5050a05fdd6abb9cae9619b28ea3d3216b5cfef2a1e765049251e5cc8" and
            parse(root/"plan.json")==expert.protocol(), "Wrong change expert plan")
    nets,digest = expert.frozen(train)
    summary = parse(root/"scores.json")
    require(summary["plan"]==plan and summary["inference"]==digest and summary["val"]==CD_SHA and
            summary["train"]==visible.DIGEST and summary["n"]==len(rows)==22248, "Not fully evaluated")
    records = {}
    for part in range(expert.PARTS):
        hashes = {}
        for path,idx in expert.chunks(rows,part):
            data = parse(path)
            expert.validate_chunk(data,idx,rows,digest)
            hashes[path.name] = checksum(path)
            for r in data["records"]:
                name = rows[r["i"]]["id"]
                require(name not in records,"Repeated validation pair")
                records[name] = r["counts"]
        marker = root/f"worker{part}.json"
        require(hashes==parse(marker) and checksum(marker)==summary["shards"][part],"Changed prediction chunk")
    require(set(records)==set(ids) and set(nets)==set(summary["rows"])==set(expert.ARMS),"Missing records")
    outputs = {k:np.asarray([records[j][k] for j in ids],np.int64) for k in expert.ARMS}
    for k,c in outputs.items():
        require(expert.score_change(c)==summary["rows"][k],"Changed specialist score")
    return outputs,{k:dict(summary["rows"][k],sha256=digest,det=None) for k in expert.ARMS}


def subsets(root,lookup,ids,p,n,cohort):
    path = visible.OUT/"summary.json"
    require(checksum(path)==VISIBILITY, "Changed contrast study")
    cells = parse(path)["val"]
    small = (p>0)&(100*p<=n)
    failed = small & (cohort[:,:,0]==0).all(1)
    blank = failed & (cohort[:,:,1]==0).all(1)
    require(failed.sum()==707 and blank.sum()==293 and small.sum()==3964,"Different common failures")
    bands = {k:np.zeros(len(p),bool) for k in cells}
    def one(i):
        r = lookup[ids[i]]
        require(np.prod(r["size"])==n[i],"Wrong image size")
        return "_".join(visible.measure(root,r,p[i]))
    with ThreadPoolExecutor(max_workers=4) as pool:
        idx = np.flatnonzero(small)
        for i,name in zip(idx,pool.map(one,idx),strict=True):
            bands[name][i] = True
    for k,mask in bands.items():
        require(mask.sum()==cells[k]["n"] and (mask&failed).sum()==cells[k]["missed"]
                and (mask&blank).sum()==cells[k]["blank"],"Different contrast groups")
    masks = dict(common=failed,previously_blank=blank,previously_disjoint=failed&~blank)
    masks.update({k:mask&failed for k,mask in bands.items()})
    return masks,bands


def compare(job):
    train = training("change")
    root,rows = validation("change",train)
    original = query.ROOT/"summary.json"
    require(checksum(original)==visible.REFERENCE,"Different reference report")
    folders = shared_errors.cohort(query)
    names = list(folders)
    baseline = names.index(atlas.ROOT.name+"/tiles")
    require(len(names)==31, "Missing A-batch models")
    studies = BATCH if job=="batch_b" else {} if job=="experts" else {job:scale}
    reports = {}
    for k,study in {"tiles":atlas,**studies}.items():
        require(all((study.ROOT/f"{k}.{s}.done").is_file() for s in ("train","segment","change","legacy")),
                "Wait for complete validations")
        reports[k] = read_job(k,{},study=study)
        require(reports[k]["state"]=="complete", "Unverified 4B run")
        if k!="tiles":
            folders[k] = study.ROOT/k
    records,p,n = load_cases(list(folders),folders=folders)
    cohort = records[:,:31]
    require(shared_errors.persistent(cohort,p,n)==parse(original)["shared"]["change"],"Changed reference counts")
    ids = [r["id"] for r in read(folders[names[0]]/"change/review.jsonl")]
    lookup = {r["id"]:r for r in rows}
    require(set(ids)==set(lookup) and len(lookup)==len(ids)==22248, "Different validation set")
    base = cohort[:,baseline]
    predictions = dict(tiles=base)
    if job=="experts":
        data,extra = expert_counts(train,rows,ids)
        reports.update(extra)
        for k,values in data.items():
            require((values[:,3]==p).all() and (values[:,4]==n).all(),"Different reference geometry")
            predictions[k] = values[:,:3]
    else:
        predictions.update({k:records[:,31+i] for i,k in enumerate(studies)})
    masks,bands = subsets(root,lookup,ids,p,n,cohort)
    table = {}
    for k,c in predictions.items():
        row = partition(c,base,p,n)
        require(all(abs(row[f]-reports[k][f])<1e-10 for f in ("cd","small","small_miss","tiny_miss"))
                and row["small_miss"]==875+row["lost"]-row["gained"],"Aggregate mismatch")
        common = {name:profile(c,mask) for name,mask in masks.items()}
        require(common["common"]["hit"]<=row["gained"] and
                common["common"]["reached"]<=row["usable"],"Invalid recovered set")
        table[k] = dict(row,common=common,bands={name:profile(c,mask) for name,mask in bands.items()},
                        det=reports[k]["det"],weight=reports[k]["sha256"])
    require(tuple(table["tiles"][k] for k in rescue.LIMITS)==rescue.BASELINE,"FP reference mismatch")
    return dict(rows=table,reference=visible.REFERENCE,contrast=VISIBILITY,val=CD_SHA,n=len(rows),job=job)


def main(job):
    require(job in ("batch_b","experts",*scale.JOBS),"Unknown run")
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/f"{job}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = OUT/f"{job}.json"
        require(not path.exists() and not (ROOT/"stop").exists() and not (OUT/"stop").exists(),
                "Already complete or paused")
        result = compare(job)
        require(not (ROOT/"stop").exists() and not (OUT/"stop").exists(),"Paused")
        write(path,result)
        print("Verified",checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
