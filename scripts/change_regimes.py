"""Account for the effects of the bounded rule by original and proposed foreground size."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.change_regimes import REGIMES, partition
from scripts import change_islands as src
from scripts.island_report import verify_plan
from scripts.map_data import ROOT, target, write
from scripts.night import checksum, parse, require


OUT = ROOT/"cd-regimes"
PARENT = "449096a6c90f99a240fd266e94ac63ee2e331054efa5f2af60b8219f83bc4cf4"
REFERENCE = "9ebe82e66a37473509af278bff896c0220210e076883b2c529064ea4d2192244"
PROOF = "5eebeffd47c6f2c0a7ff587359b22070f6c024063b4a642a3522ae2db6841b96"


def guard():
    src.guard()
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    guard()
    proof = src.OUT/"verified.sha256"
    require(checksum(proof)==PROOF and len(proof.read_text().splitlines())==12, "Expected original proof")
    for line in proof.read_text().splitlines():
        stamp,name = line.split()
        require(checksum(src.OUT/name)==stamp,"Changed reference file")
    p = src.OUT/"plan.json"
    verify_plan("check",checksum(p),parse(p),src.plan())
    ref = parse(src.OUT/"audit.json")
    require(checksum(p)==PARENT and checksum(src.OUT/"audit.json")==REFERENCE
            and all(checksum(Path(k))==v for k,v in ref["reporter"].items()),"Changed bounded reference")
    files = ("scripts/change_regimes.py","qwen_rs/change_regimes.py","scripts/run_change_regimes.sh",
             "qwen_rs/change_components.py")
    return dict(parent=PARENT,reference=REFERENCE,proof=PROOF,train=src.DIGEST,val=src.CD_SHA,
                n=src.N,threshold=.5,small=.01,repeats=2000,seed=42,arms=list(REGIMES),
                primary="p_visual_kd proposal_small - compact",jobs=list(src.JOBS),
                code={k:checksum(Path(k)) for k in files})


def replay(ref):
    root,rows,logs,roster,selections,active,joint,match = src.inputs()
    require(roster==parse(src.OUT/"private-roster.json") and src.stamp(roster)==parse(src.OUT/"prepared.json")
            and ref["prepared"]==checksum(src.OUT/"prepared.json"),"Changed original cohort")
    files = {}
    for i,sha in enumerate(ref["workers"]):
        path = src.OUT/f"worker{i}.json"
        require(checksum(path)==sha,"Changed prediction manifest")
        files.update(parse(path))
    require(set(files)==set(roster),"Different match roster")
    indices = np.flatnonzero(active[:,1])
    require(len(indices)==ref["active"],"Different replacement cohort")
    predictions = hashlib.sha256()
    stats = np.zeros((src.N,5),np.int64)
    bins = {k:np.zeros(src.N,bool) for k in REGIMES}

    def one(i):
        r = rows[i]
        old,choice = active[i]
        a = src.ev.unpack(src.packed(r,i,logs),r["size"])
        masks = dict(zip(src.ev.MODELS,a,strict=True))
        if old==2:
            require(checksum(src.OUT/f"{i}.json")==files[str(i)],"Changed match binding")
            before = src.load_mask(i,r,roster,ref["prepared"])
        else:
            require(old==1,"Unexpected original")
            before = masks["joint"]
        proposal = masks[("control","equal")[choice-1]]
        # Only prediction sizes are available to the decision. The proposed area
        # is measured before any component is added back or a fallback is used.
        groups = partition([int(before.sum())],[int(proposal.sum())],[before.size])
        variants = src.preserve(before,proposal)
        digest = hashlib.sha256(np.packbits(np.stack(list(variants.values())),axis=2)).digest()
        y = target(root,r)
        count = src.temporal.study.base.count
        require(count(before,y)==(joint if old==1 else match)[i].tolist(),"Old prediction drift")
        return int(i),digest,count(variants["bounded"],y),groups

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(indices),100):
            guard()
            for i,h,c,groups in pool.map(one,indices[start:start+100]):
                predictions.update(i.to_bytes(4,"little")+h)
                stats[i] = c
                for k in REGIMES:
                    bins[k][i] = bool(groups[k][0])
            if start%2000==0:
                print("checked",min(start+100,len(indices)),len(indices),flush=True)
    require(predictions.hexdigest()==ref["predictions"],"Different frozen predictions")
    return selections,bins,stats


def effects(base,z):
    return dict(change=src.trial.change(z),vs_base=src.trial.paired_change(base,z),
                localization=src.parent.vision.controls.localization(base,z),
                transitions=src.parent.transitions(base,z))


def score():
    ref = parse(src.OUT/"audit.json")
    selections,bins,stats = replay(ref)
    rows = {}
    for k,(old,new,b) in selections.items():
        guard()
        prior = ref["rows"][k]
        use = new>0
        common = np.where(use[:,None],stats,b)
        full = prior["modes"]["bounded"]
        require(src.trial.change(b)==prior["baseline"] and all(full[j]==v for j,v in effects(b,common).items())
                and int(use.sum())==prior["joint"]+prior["match"], "Original result mismatch")
        pieces = {}
        deltas = {}
        for arm in REGIMES:
            mask = use & bins[arm]
            z = np.where(mask[:,None],stats,b)
            require(np.array_equal(z[:,3:],b[:,3:]) and (src.areas(z)<=src.areas(b)).all()
                    and np.array_equal(src.areas(z)>0,src.areas(b)>0),"Different image or support")
            part = effects(b,z)
            deltas[arm] = z-b
            # Diagnostic counts use labels only after the fixed rule was applied.
            small = (b[:,3]>0)&(b[:,3]*100<=b[:,4])
            large = b[:,3]*100>b[:,4]
            pieces[arm] = dict(**part,eligible=int(mask.sum()),empty=int((mask&(b[:,3]==0)).sum()),
                               small_n=int((mask&small).sum()),large_n=int((mask&large).sum()),
                               tp_large=int(deltas[arm][large,0].sum()),fp_large=int(deltas[arm][large,1].sum()))
        require(np.array_equal(deltas["proposal_small"],deltas["both_small"]+deltas["crossing"]) and
                np.array_equal(common-b,deltas["proposal_small"]+deltas["both_large"]) and
                sum(pieces[arm]["eligible"] for arm in REGIMES[:3])==int(use.sum()),"Non-additive masks")
        rows[k] = dict(baseline=prior["baseline"],bounded=full["change"],det=prior["det"],
                       weights=prior["weights"],pieces=pieces)
    return dict(rows=rows,segment=ref["segment"],predictions=ref["predictions"])


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("prepare","score","check"),"CPU only")
    torch.set_num_threads(6)
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan()
        p,path = OUT/"plan.json",OUT/"audit.json"
        if action=="prepare" and not p.exists():
            write(p,cfg)
        require(parse(p)==cfg, "Changed regime plan")
        print("Plan",checksum(p),flush=True)
        if action=="prepare":
            return
        result = dict(plan=checksum(p),**cfg,**score())
        if action=="score" and not path.exists():
            write(path,result)
        require(parse(path)==result and cfg==plan(),"Replay mismatch")
        print(action,checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
