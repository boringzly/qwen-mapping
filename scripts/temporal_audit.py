"""Read-only paired replay of the three temporal decoders and fixed 4B whole-mask decisions."""
from collections import Counter
import fcntl
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from scripts import change_expert_audit as prior, change_recovery as recovery
from scripts import temporal_eval as ev, temporal_train as study, transfer_audit as trial
from scripts.map_data import CD_SHA, DIGEST, ROOT, key, training, validation, write
from scripts.night import checksum, parse, require
from scripts.scale_change_audit import counts_by_id


OUT = ROOT/"temporal-audit"
SOURCE = {
    "plan":"548d5b9cd9195bbafc57e253c9b0927b7dd95b98d5a95014c038cc82182f319d",
    "validation":"9f7d17cc155821679866ee7392d1df50e91b577acb6c4aa8fe16222ba99249f4",
    "inference":"b59498173d3e1174ff92c0c2e9eca461a231f9ff7a0c3aa9b5292d51de59f544",
    "train":"f654ff5b93144873df1caea33c4827abdf618e07f0e14e82788a73683bae4ef4",
}
PRIOR = {"plan":"5ccf8c7d163e6630841393f406af475d4c16e6c61fbcf809f5c293db37007bbc",
         "scores":"717e58baf7b90ec0a0c2e3a242ba12d190e273d6ff848c77a9562edea05e12c5"}
JOBS = (prior.screen.REF,*prior.JOBS)
ARMS = study.ARMS


def guard():
    study.guard()
    require(not (OUT/"stop").exists(),"Paused audit")


def plan():
    for root,files in ((study.OUT,SOURCE),(prior.OUT,PRIOR)):
        for name,sha in files.items():
            require(checksum(root/(name+".json"))==sha,"Unexpected source")
    require(ev.plan()==parse(study.OUT/"validation.json") and
            prior.plan()==parse(prior.OUT/"plan.json"),"Changed protocol")
    prior.screen.plan()
    return dict(source=SOURCE,prior=PRIOR,train=DIGEST,val=CD_SHA,n=22248,arms=list(ARMS),
                references=["tiles","adapt","rgb_vae"],models=list(JOBS),scale=trial.CHANGE,
                policy="both",threshold=.5,small=.01,seed=42,repeats=2000,
                code={p:checksum(Path(p)) for p in ("scripts/temporal_audit.py","scripts/night_analysis.py",
                      "scripts/change_recovery.py","scripts/shared_errors.py","scripts/rescue.py")})


def panel():
    train = training("change")
    _,rows = validation("change",train)
    require(len(set(map(key,rows)))==len({r["id"] for r in rows})==22248 and
            set(map(key,rows)).isdisjoint(map(key,train)) and
            Counter(tuple(r["size"]) for r in rows)=={(512,512):12558,(1024,1024):9690},"Different panel")
    _,binding = study.frozen(train)
    info = parse(study.OUT/"train.json")
    cfg = parse(study.OUT/"inference.json")
    require(binding==SOURCE["inference"] and info["n"]==info["total"]==study.TOTAL==13200 and
            all(info[k]==cfg[k] for k in ("plan","vision","vae")),"Incomplete training")
    return rows


def read_pairs(rows,config):
    path = ev.OUT/"scores.json"
    require(path.is_file(),"Full evaluation required")
    report = parse(path)
    data = {k:np.full((len(rows),5),-1,np.int64) for k in ARMS}
    seen = np.zeros(len(rows),bool)
    shards = []
    for part in range(ev.PARTS):
        guard()
        total = len(rows[part::ev.PARTS])
        require(parse(ev.OUT/f"progress{part}.json")==dict(**config,n=total,total=total),"Unfinished worker")
        hashes = {}
        for f,idx in ev.chunks(rows,part):
            block = parse(f)
            ev.verify(block,idx,rows,config)
            hashes[f.name] = checksum(f)
            require(not seen[idx].any(),"Repeated row")
            seen[idx] = True
            for k,v in data.items():
                values = np.asarray([r["counts"][k] for r in block["records"]])
                require(values.dtype.kind in "iu" and values.shape==(len(idx),5),"Invalid count type")
                v[idx] = values
        worker = ev.OUT/f"worker{part}.json"
        require(hashes==parse(worker),"Changed chunk")
        shards.append(checksum(worker))
    require(seen.all() and report==dict(**config,n=len(rows),val=CD_SHA,train=DIGEST,shards=shards,
            rows={k:ev.score_change(v) for k,v in data.items()}),"Mismatched full scores")
    return data


def controls(rows):
    def ordered(folder):
        d = counts_by_id(folder)
        return np.array([d[r["id"]] for r in rows],np.int64)

    scale = ROOT/"scale-change-full.json"
    require(checksum(scale)==trial.CHANGE,"Unknown 4B reference")
    base = parse(scale)["rows"]
    refs = {}
    for name in ("tiles","adapt",prior.screen.REF):
        root = recovery.atlas.ROOT if name=="tiles" else recovery.scale.ROOT
        ref = base[name]
        require(checksum(root/name/"change/result.json")==ref["sha"] and
                checksum(root/name/"final/rs.safetensors")==ref["recovery"]["weight"] and
                all((root/f"{name}.{s}.done").is_file() for s in ("train","segment","change","legacy")),
                "Incomplete 4B control")
        v = refs[name] = ordered(root/name)
        require(trial.change(v)["areas"]==ref["areas"] and
                all(ref["recovery"][k]==x for k,x in ev.score_change(v).items()),"Reference drift")

    # Reconstruct, by ID, the historical failures shared across all 31 original runs.
    p,n = refs["tiles"][:,3:].T
    missed = (p>0)&(p*100<=n)
    blank = missed.copy()
    cohort = recovery.shared_errors.cohort(recovery.query)
    for folder in cohort.values():
        guard()
        a = ordered(folder)
        require(np.array_equal(a[:,3:],refs["tiles"][:,3:]),"Different historical labels")
        missed &= a[:,0]==0
        blank &= (a[:,0]+a[:,1])==0
    require((len(cohort),missed.sum(),blank.sum())==(31,707,293),"Changed common errors")
    masks = dict(common=missed,previously_blank=blank,previously_disjoint=missed&~blank)
    for name,v in refs.items():
        for field,mask in masks.items():
            require(recovery.profile(v[:,:3],mask)==base[name]["recovery"]["common"][field],
                    "Unmatched historical recovery")

    info = parse(prior.OUT/"scores.json")
    old = prior.read_pairs(rows,info["inference"])
    require({k:trial.change(v) for k,v in old.items()}==info["rows"],"Prior expert drift")
    refs["rgb_vae"] = old["rgb_vae"]
    jobs = {}
    for k in JOBS:
        guard()
        q = refs[k] if k==prior.screen.REF else prior.load_job(k,rows)
        routed,count = prior.route(q,refs["rgb_vae"])
        entry = info["routing"][k]
        require(trial.change(q)==entry["original"] and count==entry["n_vae"] and
                trial.change(routed)==entry["rgb_vae"],"Prior policy mismatch")
        jobs[k] = (q,routed)
    return refs,masks,jobs


def summarize(v,masks):
    return dict(**trial.change(v),recovery={k:recovery.profile(v[:,:3],m) for k,m in masks.items()})


def compare(data,refs,masks,jobs):
    results = {}
    for k,v in data.items():
        guard()
        tests = {name:trial.paired_change(refs[name],v) for name in ("tiles","adapt","rgb_vae")}
        results[k] = dict(**summarize(v,masks),comparisons=tests)
        require(results[k]["recovery"]["common"]["hit"]<=tests["tiles"]["transition"]["gain"][0],
                "Inconsistent recovered set")
    contrasts = {b+" - "+a:trial.paired_change(data[a],data[b])
                 for a,b in (("qwen","joint"),("joint","match"),("qwen","match"))}
    routing = {}
    for name,(q,old) in jobs.items():
        guard()
        selections = {}
        for k,v in data.items():
            candidate,count = prior.route(q,v)
            selections[k] = dict(n_expert=count,change=summarize(candidate,masks),
                                 vs_qwen=trial.paired_change(q,candidate),
                                 vs_vae=trial.paired_change(old,candidate))
        routing[name] = dict(original=trial.change(q),rgb_vae=trial.change(old),experts=selections)
    return dict(rows=results,contrasts=contrasts,routing=routing)


def fixture(rows,refs,masks,jobs):
    # Exercise the same six shards with old complete controls only. No reads of new predictions.
    config = dict(inference="fixture",validation="fixture")
    sample = dict(qwen=refs["tiles"],joint=refs["adapt"],match=refs["rgb_vae"])
    with TemporaryDirectory() as tmp, patch.object(ev,"OUT",Path(tmp)):
        for part in range(ev.PARTS):
            hashes = {}
            for path,idx in ev.chunks(rows,part):
                records = [dict(i=i,key=key(rows[i]),counts={k:a[i].tolist() for k,a in sample.items()})
                           for i in idx]
                write(path,dict(config=config,records=records))
                hashes[path.name] = checksum(path)
            write(ev.OUT/f"worker{part}.json",hashes)
            write(ev.OUT/f"progress{part}.json",dict(**config,n=3708,total=3708))
        ev.publish(rows,config)
        restored = read_pairs(rows,config)
        require(all(np.array_equal(restored[k],v) for k,v in sample.items()),"Fixture order changed")
        path.write_bytes(path.read_bytes()+b" ")
        try:
            read_pairs(rows,config)
        except ValueError as error:
            require(str(error)=="Changed chunk","Unexpected rejection")
        else:
            raise RuntimeError("Chunk tampering accepted")
    report = compare(restored,refs,masks,jobs)
    info = parse(prior.OUT/"scores.json")
    for k,v in report["routing"].items():
        match = v["experts"]["match"]
        require(match["vs_qwen"]==info["routing"][k]["vs_qwen"] and
                match["vs_vae"]["all"]==[0,0,0],"Control replay failed")
    print("Control fixture passed, no new predictions scored",flush=True)


def main(task):
    torch.set_num_threads(2)
    guard()
    require(task in ("fixture","prepare","score","check"),"Unknown action")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan()
        rows = panel()
        if task=="fixture":
            fixture(rows,*controls(rows))
            return
        path = OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Audit plan drift")
        digest = checksum(path)
        print("Plan",digest,flush=True)
        if task=="prepare":
            return
        config = {k:SOURCE[k] for k in ("inference","validation")}
        data = read_pairs(rows,config)
        report = dict(plan=digest,source=checksum(study.OUT/"scores.json"),val=CD_SHA,n=len(rows),
                      **compare(data,*controls(rows)))
        guard()
        path = OUT/"scores.json"
        if task=="score" and not path.exists():
            write(path,report)
        require(parse(path)==report,"Replay mismatch")
        print("Verified",checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
