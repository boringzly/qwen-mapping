"""Can the higher-recall query checkpoint replace the current generated-map combination?"""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.auto_experts import TEMPORAL, decide
from scripts import generated_dispatch as base, transfer_controls as controls
from scripts.map_data import CD_SHA, DIGEST, ROOT, SAT_SHA, write
from scripts.night import checksum, parse, require


OUT = ROOT/"generated-query"
JOBS = ("p_visual_kd", "q_visual_kd", "p_visual_all", "q_visual_all")
DIRECT = "q_visual_all"
REFERENCE = "b4a12813164a7890283e5b381e5816fa66807b9303fcbb62756fd28944dafb1b"
VISION = {"visual_kd":"fd78d947cb26b8e113bc38cc35d4cfef6fb00bd873a15553c5aaa99631dcaa59",
          "visual_all":"43c08266f19e42983f436a6f7dd7fd3cc1074a911be9e97cc3908cae894d2aff"}
TRIAL = base.TRIAL
TRANSFER = TRIAL.map_joint.ROOT


def plan():
    base.routes.guard(OUT)
    old = parse(base.OUT/"audit.json")
    require(checksum(base.OUT/"audit.json")==REFERENCE and
            parse(base.OUT/"checked.json")==dict(plan=old["plan"],sha=REFERENCE) and
            parse(base.OUT/"plan.json")==base.plan() and old["plan"]==checksum(base.OUT/"plan.json") and
            old["smoke"]==checksum(base.OUT/"smoke.json"), "Changed generated reference")
    sources = {}
    for variant,sha in VISION.items():
        root = base.routes.OUT/variant
        require(checksum(root/"audit.json")==sha and parse(root/"checked.json")==
                dict(sha=sha,plan=checksum(root/"plan.json")), "Changed routed results")
        audit = parse(root/"audit.json")
        for prefix in ("p_","q_"):
            name = prefix+variant
            digest = checksum(TRIAL.OUT/(name+".json"))
            require(audit["sources"][name]==digest and checksum(TRANSFER/name/"final/rs.safetensors")==
                    audit["rows"][name]["weights"], "Different checkpoint")
            sources[name] = digest
    return dict(train=DIGEST,sat=SAT_SHA,cd=CD_SHA,reference=REFERENCE,vision=VISION,sources=sources,
                code=checksum(Path(__file__)),controls=checksum(Path("scripts/transfer_controls.py")),
                primary=[base.JOB,DIRECT],policy="auto-generated")


def smoke():
    # Reuse the fixed CLI protocol in a dedicated process with the new checkpoint.
    original = base.CHECKPOINT
    try:
        base.CHECKPOINT = TRANSFER/DIRECT/"final"
        return base.smoke()
    finally:
        base.CHECKPOINT = original


def comparison(a,b):
    e = TRIAL.paired_change(a,b)
    loc = controls.localization(a,b)
    require(sum(map(sum,loc["matrix"]))==3964 and loc["matrix"][0][0]==e["transition"]["both_missed"],
            "Different small changes")
    return dict(effect=e,localization=loc)


def replay():
    verified = parse(base.OUT/"audit.json")
    segment,groups = base.dispatched_land()
    require(segment==verified["segment"] and len(groups)==79 and decide("detect","",())[0]=="boxes",
            "Different generated map or detection policy")
    temporal = base.temporal
    panel = temporal.panel()
    require(len(panel)==22248 and all(decide("change",r["instruction"],[r["size"][::-1]]*2)[0]==TEMPORAL
            for r in panel),"Wrong temporal route")
    src = temporal.read_pairs(panel,{k:temporal.SOURCE[k] for k in ("inference","validation")})
    selected,route_ids,rows = {},{},{}
    for job in JOBS:
        base.routes.guard(OUT)
        report = TRIAL.verify(job)
        require(report==parse(TRIAL.OUT/(job+".json")), "Different task scores")
        q = report["rows"][job]
        prior = parse(base.routes.OUT/job[2:]/"audit.json")["rows"][job]
        require(q["weights"]==prior["weights"] and q["detector"]["f1"]==prior["det"] and
                q["detector"]["n"]==2784 and all(q[v]["route"]["segment"]==q[v]["routed"]==q[v]["n"]==
                1000 for v in TRIAL.VIEWS), "Unverified routes")
        counts = base.counts_by_id(TRANSFER/job)
        raw = np.array([counts[r["id"]] for r in panel],np.int64)
        chosen,uses = base.routes.route(raw,src["joint"],src["match"])
        ids = base.routes.choices(*(v[:,:2].sum(1) for v in (raw,src["joint"],src["match"])),
                                  raw[:,4])[base.routes.compact.expert.MODE]
        require(TRIAL.change(raw)==q["change"] and TRIAL.change(chosen)==prior["change"] and
                uses==prior["routes"]==np.bincount(ids,minlength=3).tolist(),"Changed change policy")
        selected[job],route_ids[job] = chosen,ids
        rows[job] = {k:prior[k] for k in ("weights","det","change","routes")}
    require(all(verified[k]==v for k,v in rows[base.JOB].items()), "Changed reference")
    contrasts = {}
    for job in JOBS[:-1]:
        a,b = selected[job],selected[DIRECT]
        contrast = comparison(a,b)
        x,y = route_ids[job],route_ids[DIRECT]
        # For unchanged expert routes the selected mask must be identical.
        shared = (x==y)&(x>0)
        require(np.array_equal(a[shared],b[shared]), "Identical expert returned different counts")
        small = (a[:,3]>0)&(100*a[:,3]<=a[:,4])
        by_route = {}
        for name,mask in (("shared_expert",shared),("both_qwen",(x==y)&(x==0)),("switched",x!=y)):
            sub = small&mask
            by_route[name] = dict(n=int(mask.sum()),small=int(sub.sum()),
                gained=int((sub&(a[:,0]==0)&(b[:,0]>0)).sum()),
                lost=int((sub&(a[:,0]>0)&(b[:,0]==0)).sum()),
                fp=int((b[mask,1]-a[mask,1]).sum()),small_fp=int((b[sub,1]-a[sub,1]).sum()))
        tr = contrast["effect"]["transition"]
        for key,count in (("n",22248),("small",3964),("gained",tr["gain"][0]),("lost",tr["loss"][0]),
                          ("fp",contrast["effect"]["fp_delta"]["fp"]),
                          ("small_fp",contrast["effect"]["fp_delta"]["small_fp"])):
            require(sum(v[key] for v in by_route.values())==count, "Invalid routing breakdown")
        contrasts[job] = dict(**contrast,by_route=by_route)
    return dict(segment=segment,rows=rows,contrasts=contrasts,detector_n=2784,n=22248)


def main(action):
    require(__debug__ and action in ("prepare","score","check") and not torch.cuda.is_available(), "CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config = plan()
        path,cli,audit = OUT/"plan.json",OUT/"smoke.json",OUT/"audit.json"
        if action=="prepare" and not path.exists():
            write(path,config)
        require(parse(path)==config, "Changed plan")
        digest = checksum(path)
        print("Plan",digest,flush=True)
        if action=="prepare" and not cli.exists():
            write(cli,dict(plan=digest,job=DIRECT,routes=smoke()))
        require(parse(cli)==dict(plan=digest,job=DIRECT,routes=dict(segment="generated-local",
                change="temporal-compact",detect="boxes")),"CLI verification required")
        if action=="prepare":
            return
        result = dict(plan=digest,smoke=checksum(cli),**config,**replay())
        if action=="score" and not audit.exists():
            write(audit,result)
        require(parse(audit)==result and plan()==config,"Different query results")
        if action=="check":
            write(OUT/"checked.json",dict(plan=digest,sha=checksum(audit)))
        print(action,checksum(audit),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
