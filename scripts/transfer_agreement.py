"""Replay predeclared whole-mask controls on the matched change-transfer runs."""
import argparse
import fcntl
import numpy as np
import torch

from qwen_rs.change_agreement import POLICIES, use_expert
from scripts import change_dispatch_audit as screen, transfer_audit as trial
from scripts.map_data import ROOT, CD_SHA, training, validation, write
from scripts.night import checksum, parse, require
from scripts.scale_change_audit import counts_by_id


SOURCE = "93e284e951782a6b48cd7273d7e8eb72c3fe098a8c12bd11130557bb46b6abce"

# "strong" uses the same two teachers as "both", at a different loss weight.
# trial.verify also checks the frozen schedule, including the exact weight.
TEACHERS = {name:cfg[1] for name,cfg in trial.map_joint.JOBS.items()
            if name.split("_",1)[1] in ("change","both","all","strong")}


def replay(job):
    record = trial.OUT/(job+".json")
    audit = parse(record)
    require(job in TEACHERS and audit==trial.verify(job) and audit["teacher"]==TEACHERS[job] and
            checksum(screen.SOURCE/"scores.json")==SOURCE, "Different model or evaluation")
    base = audit["base"]
    _,rows = validation("change",training("change"))
    def load(k,root):
        f = root/k
        require(checksum(f/"change/review.jsonl")==audit["rows"][k]["records"],"Changed review")
        data = counts_by_id(f)
        return np.array([data[r["id"]] for r in rows],np.int64)
    before = load(base,trial.scale.ROOT)
    q = load(job,trial.map_joint.ROOT)
    _,raw,_ = screen.records()
    require(np.array_equal(q[:,3:],raw[:,3:]) and np.array_equal(before[:,3:],q[:,3:]),
            "Different reference grid")
    # TP+FP is the exact predicted area, independent of the annotation.
    routing = use_expert(q[:,0]+q[:,1],raw[:,0]+raw[:,1],q[:,4])
    require(tuple(routing)==POLICIES,"Missing policy")
    results = {}
    for name,take in routing.items():
        selected = np.where(take[:,None],raw,q)
        require(np.all(selected[:,:2].sum(1)<=q[:,:2].sum(1)),"Policy added predicted area")
        results[name] = dict(change=trial.change(selected),from_qwen=trial.paired_change(q,selected),
                             from_base=trial.paired_change(before,selected),n_expert=int(take.sum()),
                             cleared=int((take&(raw[:,0]+raw[:,1]==0)).sum()))
    return dict(job=job,base=base,val=CD_SHA,transfer=checksum(record),screen=SOURCE,
                n=len(rows),rows=results)


if __name__=="__main__":
    torch.set_num_threads(2)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job",choices=tuple(TEACHERS))
    cli.add_argument("--check",action="store_true",help="Verify an existing archive without creating it")
    args = cli.parse_args()
    job = args.job
    path = trial.OUT/(job+"-agreement.json")
    with (trial.OUT/"agreement.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not args.check or path.is_file(),"Missing archived replay")
        result = replay(job)
        if not args.check and not path.exists():
            write(path,result)
        require(result==parse(path),"Replay changed")
        print("Verified",job,checksum(path),flush=True)
