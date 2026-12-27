"""Fixed-policy stability and two-expert change review on twelve frozen 4B checkpoints."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.temporal_review import choices, MODES
from scripts import auto_fusion_audit as system, temporal_audit as audit, transfer_audit as trial
from scripts.map_data import ROOT, DIGEST, CD_SHA, write
from scripts.night import checksum, parse, require
from scripts.scale_change_audit import counts_by_id

OUT = ROOT/"temporal-review"
PARENT = "1f62699e91646da3f402f8b2d9ecd73bb29a17083312250b82e79299cbf68eca"
JOBS = {
    "p_all": "97873a889c2adc7b631d86ce145afe37f11f79c449627376c74d5c7ea88d6448",
    "p_both": "bc1ca1ddcf23ced3b0e37491c936d79f174d2f858e556444af1ed1e7707338a5",
    "p_change": "0f6f129051417212bd29685228686db2cf605415ea1a97a2368131d978745956",
    "p_land": "c8bb83cd123afce0ed4525844e9a3e223c4e9a66e2549aa0e9c20ec4f8f54647",
    "p_sam": "585096f766540051af03509e0b6cf76db89cfddc078980e87be6da99b3c98b3c",
    "p_strong": "10f77b078c14101ac6f82df5aef4f3c465a9dd7dbc18204a67f03a308ffcde8a",
    "q_all": "512d90f0844eca4cd258f738be59b6641058aa655c3fcfdc4d4c5238cbd30a30",
    "q_both": "eec799c675809ce892890df4ecec44ebcebf856dff08407c8779b14411d98004",
    "q_change": "e147041a80c191c7f29f21382127d60572130fafb2e7c7bf1cf0787ae319abb6",
    "q_land": "1c9d5a7b7fb34cc7e47de6f31e6935c79e5eff296d320f7780b91d072c2bdd63",
    "q_sam": "e0bb64b85d8a5212a7362ee9c31efe0580b05dbba19b65d3933bb643935c2b17",
    "q_strong": "3ae6f24e1a23256094fe81bbb453bbd533e9b251ecea7d0c94255f3cb39fa172"
}


def guard():
    audit.guard()
    require(not any((p/"stop").exists() for p in (OUT,system.OUT,trial.OUT,trial.map_joint.ROOT)),"Paused")


def plan():
    guard()
    require(checksum(system.OUT/"audit.json")==PARENT and parse(system.OUT/"checked.json")["sha"]==PARENT and
            parse(system.OUT/"audit.json")["plan"]==system.plan(), "Original routing changed")
    require(all(checksum(trial.OUT/(k+".json"))==h for k,h in JOBS.items()),"Different 4B sources")
    files = ("qwen_rs/temporal_review.py","scripts/temporal_review.py","scripts/run_temporal_review.sh",
             "scripts/temporal_audit.py","qwen_rs/temporal_selection.py","scripts/transfer_audit.py",
             "scripts/auto_fusion_audit.py","scripts/night_analysis.py","scripts/scale_change_audit.py")
    return dict(parent=PARENT,train=DIGEST,val=CD_SHA,n=22248,jobs=JOBS,threshold=.5,small=.01,
                models=["joint","match"],modes=list(MODES),primary="q_land/review",seed=42,repeats=2000,
                code={f:checksum(Path(f)) for f in files})


def compare(q,j,m):
    require(q.shape==j.shape==m.shape==(22248,5) and np.array_equal(q[:,3:],j[:,3:]) and
            np.array_equal(q[:,3:],m[:,3:]),"Unmatched cases")
    # The sum of TP and FP always equals the predicted area.
    a,b,c = [v[:,0]+v[:,1] for v in (q,j,m)]
    index = choices(a,b,c,q[:,4])
    small = a<=q[:,4]//100
    take = np.stack((q,j,m),1)
    selected = {k:take[np.arange(len(q)),s] for k,s in index.items()}
    area = {k:v[:,:2].sum(1) for k,v in selected.items()}
    require(np.array_equal(selected["compact"][small],selected["fusion"][small]) and
            np.array_equal(selected["compact"][~small],selected["review"][~small]) and
            np.array_equal(area["compact"][~small],np.minimum(b,c)[~small]) and
            np.array_equal(area["review"][small],np.minimum(a,np.maximum(b,c))[small]),
            "Unexpected policy")
    result = {}
    for name,chosen in selected.items():
        routes = np.bincount(index[name],minlength=3)
        guard()
        result[name] = dict(change=trial.change(chosen),routes=routes.tolist(),
                            vs_qwen=trial.paired_change(q,chosen),
                            vs_control=trial.paired_change(selected["fusion"],chosen))
    return result


def replay():
    rows = audit.panel()
    old = parse(system.OUT/"audit.json")
    experts = audit.read_pairs(rows,{k:audit.SOURCE[k] for k in ("inference","validation")})
    ref = parse(audit.OUT/"scores.json")["rows"]
    for k in ("joint","match"):
        require(all(ref[k][f]==v for f,v in trial.change(experts[k]).items()),"Changed specialist")
    result = {}
    for job in JOBS:
        guard()
        record = trial.verify(job)
        require(record==parse(trial.OUT/(job+".json")),"4B source mismatch")
        r = record["rows"][job]
        data = counts_by_id(trial.map_joint.ROOT/job)
        q = np.asarray([data[row["id"]] for row in rows],np.int64)
        require(trial.change(q)==r["change"],"Different 4B scores")
        modes = compare(q,experts["joint"],experts["match"])
        if job in old["rows"]:
            v = old["rows"][job]
            f = modes["fusion"]
            require(f["change"]==v["change"] and f["vs_qwen"]==v["effects"]["change"] and
                    f["routes"]==[22248-v["selected"],v["selected"],0] and
                    v["detector"]==r["detector"] and v["weights"]==r["weights"],"Changed auto-fusion")
        result[job] = dict(weights=r["weights"],det=r["detector"]["f1"],modes=modes)
        print("Verified",job,flush=True)
    return dict(plan=checksum(OUT/"plan.json"),parent=PARENT,train=DIGEST,val=CD_SHA,n=len(rows),rows=result)


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("prepare","score","check"),"CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config = plan()
        path = OUT/"plan.json"
        if action=="prepare" and not path.exists():
            write(path,config)
        require(parse(path)==config,"Plan drift")
        print("Plan",checksum(path),flush=True)
        if action=="prepare":
            return
        report = replay()
        require(plan()==config,"Input drift")
        path = OUT/"audit.json"
        if action=="score" and not path.exists():
            write(path,report)
        require(parse(path)==report,"Replay mismatch")
        print(action,checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
