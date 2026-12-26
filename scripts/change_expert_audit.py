"""Check the paired RGB/VAE trial and replay one existing whole-mask policy on frozen outputs."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.change_agreement import use_expert
from scripts import change_dispatch_audit as screen, change_expert as study, transfer_audit as trial
from scripts.map_data import CD_SHA, ROOT, key, training, validation, write
from scripts.night import checksum, parse, require
from scripts.scale_change_audit import counts_by_id


OUT = ROOT/"cd-expert-audit"
PLAN = "1170f5d5050a05fdd6abb9cae9619b28ea3d3216b5cfef2a1e765049251e5cc8"
SOURCE = "b83d725d8d66cee428f4dd6953ae3e0d4e14c2355df593f7222e6d6485d64ad6"
SCREEN = "93e284e951782a6b48cd7273d7e8eb72c3fe098a8c12bd11130557bb46b6abce"
JOBS = {
    "q_land":"1c9d5a7b7fb34cc7e47de6f31e6935c79e5eff296d320f7780b91d072c2bdd63",
    "p_change":"0f6f129051417212bd29685228686db2cf605415ea1a97a2368131d978745956",
    "q_change":"e147041a80c191c7f29f21382127d60572130fafb2e7c7bf1cf0787ae319abb6",
}
CONTROLS = {
    "p_change":"0d6021ae9c4c1f29b54a9068a1a2aa7d6f2547f90a4c5c63b7e8170e24bb4df8",
    "q_change":"181c3c23ae791ead6e636f0d0b2a0fbbaebc8b7f4367330f765b3ee9dc37f73e",
}


def plan():
    require(checksum(study.OUT/"plan.json")==PLAN and parse(study.OUT/"plan.json")==study.protocol()
            and checksum(study.OUT/"scores.json")==SOURCE and checksum(screen.SOURCE/"scores.json")==SCREEN,
            "Different source study")
    return dict(plan=PLAN, source=SOURCE, val=CD_SHA, n=22248, screen=SCREEN, models=JOBS,
                reference=screen.REF, controls=CONTROLS, experts=["resnet","rgb_vae"],
                policy="both", seed=42, repeats=2000, threshold=.5, small=.01,
                code={p:checksum(Path(p)) for p in ("scripts/change_expert_audit.py",
                      "qwen_rs/change_agreement.py","scripts/transfer_audit.py",
                      "scripts/change_dispatch_audit.py","scripts/scale_change_audit.py")})


def check_training(train):
    index, sha = study.checked_index(train)
    progress = parse(study.OUT/"train.json")
    require(progress["index"]==sha and progress["n"]==progress["total"]==13200
            and progress["plan"]==PLAN,"Training incomplete")
    _, binding = study.frozen(train)
    state = torch.load(study.OUT/"epoch.pt",map_location="cpu",weights_only=True)
    for k in study.ARMS:
        opt = state["opts"][k]
        params = [p for group in opt["param_groups"] for p in group["params"]]
        require(set(params)==set(opt["state"]) and params and
                all(float(v["step"])==13200 for v in opt["state"].values()),"Optimizer steps differ")
    for i,r in enumerate(train):
        if i%500==0:
            study.guard()
            require(not (OUT/"stop").exists(),"Paused")
        f = study.cache.artifact(r)
        require(checksum(f)==index[key(r)] and
                parse(f.with_suffix(".json"))==dict(plan=study.CACHE,sha=index[key(r)]),"Bad VAE cache")
    print("Verified training cache and both optimizers",len(index),flush=True)
    return binding, sha


def read_pairs(rows, binding):
    report = parse(study.OUT/"scores.json")
    require(report["plan"]==PLAN and report["val"]==CD_SHA and report["train"]==study.DIGEST
            and report["n"]==len(rows)==22248 and report["inference"]==binding
            and len(report["shards"])==4,"Incomplete evaluation")
    data = {k:np.full((len(rows),5),-1,np.int64) for k in study.ARMS}
    seen = np.zeros(len(rows),bool)
    for part,sha in enumerate(report["shards"]):
        checks = {}
        for file, ids in study.chunks(rows,part):
            block = parse(file)
            study.validate_chunk(block,ids,rows,binding)
            checks[file.name] = checksum(file)
            require(not seen[ids].any(),"Duplicate pair")
            seen[ids] = True
            for k in data:
                data[k][ids] = [r["counts"][k] for r in block["records"]]
        worker = study.OUT/f"worker{part}.json"
        require(checksum(worker)==sha and parse(worker)==checks,"Worker records changed")
    require(seen.all() and all(study.score_change(v)==report["rows"][k] for k,v in data.items()),
            "Unmatched expert scores")
    return data


def load_job(job, rows):
    file = trial.OUT/(job+".json")
    require(checksum(file)==JOBS[job],"Unknown job")
    info = parse(file)
    stats = info["rows"][job]
    folder = trial.map_joint.ROOT/job
    require(info["job"]==job and info["cd"]==CD_SHA and
            checksum(folder/"change/review.jsonl")==stats["records"] and
            checksum(folder/"final/rs.safetensors")==stats["weights"],"Job changed")
    records = counts_by_id(folder)
    v = np.array([records[r["id"]] for r in rows],np.int64)
    require(trial.change(v)==stats["change"],"4B replay differs")
    return v


def route(q, expert):
    # Only predicted areas reach use_expert. Each selected row represents one whole mask.
    require(np.array_equal(q[:,3:],expert[:,3:]),"Mismatched reference")
    take = use_expert(q[:,:2].sum(1),expert[:,:2].sum(1),q[:,4])["both"]
    v = np.where(take[:,None],expert,q)
    require(np.all(v[:,:2].sum(1)<=q[:,:2].sum(1)),"Area increased")
    return v, int(take.sum())


def replay(digest):
    train = training("change")
    _, rows = validation("change",train)
    keys = set(map(key,rows))
    require(len(keys)==22248 and keys.isdisjoint(map(key,train)),"Duplicate or reused pairs")
    binding,index = check_training(train)
    data = read_pairs(rows,binding)
    screen.plan()
    ref,resnet,_ = screen.records()
    rgb,vae = (data[k] for k in study.ARMS)
    result = {}
    for k in (screen.REF,*JOBS):
        q = ref if k==screen.REF else load_job(k,rows)
        old,n = route(q,resnet)
        new,m = route(q,vae)
        control = trial.change(old)
        if k in CONTROLS:
            file = trial.OUT/(k+"-agreement.json")
            prior = parse(file)["rows"]["both"]
            require(checksum(file)==CONTROLS[k] and prior["n_expert"]==n and prior["change"]==control,
                    "Control mismatch")
        result[k] = dict(original=trial.change(q),resnet=control,rgb_vae=trial.change(new),
                         n_resnet=n,n_vae=m,vs_qwen=trial.paired_change(q,new),
                         vs_resnet=trial.paired_change(old,new))
    return dict(plan=digest,source=SOURCE,index=index,inference=binding,n=len(rows),val=CD_SHA,
                rows={k:trial.change(v) for k,v in data.items()},paired=trial.paired_change(rgb,vae),
                vs_query=trial.paired_change(ref,vae),routing=result)


def main(task):
    torch.set_num_threads(2)
    study.guard()
    OUT.mkdir(exist_ok=True)
    require(not torch.cuda.is_available() and not (OUT/"stop").exists(),"Paused or wrong device")
    require(task in ("prepare","score","check"),"Unknown stage")
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan()
        path = OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Changed plan")
        digest = checksum(path)
        print("Plan",digest,flush=True)
        if task!="prepare":
            report = replay(digest)
            path = OUT/"scores.json"
            if task=="score" and not path.exists():
                write(path,report)
            require(parse(path)==report,"Replay mismatch")
            print("Verified",checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
