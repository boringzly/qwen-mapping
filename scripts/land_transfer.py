"""Query-decoder controls after the original per-device transfer queue finishes."""
import fcntl
from pathlib import Path
import sys

import torch

from qwen_rs.land_guidance import build_supervision
from qwen_rs.map_supervision import teacher_loss
from scripts import map_joint as transfer, scale
from scripts.map_data import ROOT as MAP, DATA, DIGEST, key, training, validation, write
from scripts.night import checksum, parse, require


ROOT = Path("runs/land-transfer-v1")
LANES = (("q_land_sam","q_land_sam_strong"),("q_land_strong","q_land_light"))
JOBS = {k:("adapt_query","land_sam" if "_sam" in k else "land",weight,"1.5e-6")
        for lane,weights in zip(LANES,((.3,.8),(.8,.1)),strict=True)
        for k,weight in zip(lane,weights,strict=True)}
REFERENCE = "1c9d5a7b7fb34cc7e47de6f31e6935c79e5eff296d320f7780b91d072c2bdd63"
PREVIOUS = "cac6deeb1c9cfdca8ccf7cc22ef8115c5789957099ad2318154724ffbdf0a367"


def args(name,resume=None):
    return transfer.args(name,resume,root=ROOT,jobs=JOBS)


def expected():
    previous = transfer.ROOT/"ready.json"
    ref = MAP/"transfer-audit/q_land.json"
    require(checksum(previous)==PREVIOUS and parse(previous)==transfer.expected()
            and checksum(ref)==REFERENCE,"Previous schedule or reference changed")
    controls = set(transfer.JOBS.values())
    require(len(set(JOBS.values()))==4 and not controls.intersection(JOBS.values()),"Duplicate setting")
    return dict(train=DIGEST,base=REFERENCE,previous=PREVIOUS,init=transfer.zoom.SHA,steps=scale.STEPS,
                lanes=[list(x) for x in LANES],plans={k:args(k) for k in JOBS},
                supervision=build_supervision(MAP,"land_sam",DIGEST,.3).meta["artifacts"],
                code={p:checksum(Path(p)) for p in ("scripts/land_transfer.py","scripts/run_land_transfer.sh",
                        "scripts/map_joint.py","qwen_rs/land_guidance.py","qwen_rs/map_supervision.py",
                        "qwen_rs/swift_trainer.py","mapping.py")})


def fixture():
    from qwen_rs.data import Instructions
    from unittest.mock import patch
    import mapping
    require(not torch.cuda.is_available(),"Prepare with no GPU visible")
    scale.validate()
    ref = parse(MAP/"transfer-audit/q_land.json")["rows"]["q_land"]
    require(transfer.verified("q_land")["sha256"]==ref["weights"],"Changed reference weights")
    for name,(_,mode,weight,_) in JOBS.items():
        with patch.object(sys,"argv",["mapping.py",*args(name)]):
            cfg=mapping.cli()
        require(cfg.map_teacher==mode and cfg.map_weight==weight and Path(cfg.out)==ROOT/name,
                "Unexpected argument handling")
    tr=training("land")
    validation("land",tr)
    ds=Instructions(DATA,"train",768,True)
    require(len(ds.items)==37000 and ds.pair_queries(42,4)==scale.PAIRS_TRAIN and
            len(ds)==scale.UNITS and ds.enable_land()==scale.LAND,"Training budget changed")
    ds.map_teacher=build_supervision(MAP,"land_sam",DIGEST,.3)
    index=ds.map_teacher.index
    require(set(index)=={"land","teacher"} and set(index["land"])==set(map(key,tr)),
            "Different training inputs")
    # Real training examples with both sources, land only, or no additional supervision.
    checked=set()
    for i,ids in enumerate(ds.units):
        row=ds.items[ids[0]][0]
        if row["dataset"]=="cd":
            kind="cd"
        elif row["dataset"]=="land-cover-v2":
            kind="both" if key(row) in index["teacher"] else "land"
        else:
            continue
        if kind in checked:
            continue
        sample=ds[i]
        require(("expert_prob" in sample)==(kind!="cd") and ("sam_agree" in sample)==(kind=="both"),
                "Incorrect source selection")
        if kind!="cd":
            logits=[torch.zeros_like(sample[k],requires_grad=True) for k in ("target","paired_target")]
            pred=dict(output=logits[0],paired=dict(output=logits[1]))
            loss=teacher_loss(pred,sample)
            if kind=="both":
                terms=[teacher_loss(pred,{k:v for k,v in sample.items() if k!=drop})
                       for drop in ("sam_agree","expert_prob")]
                if not all(t.item()>0 for t in terms):
                    continue
                require(torch.allclose(loss,sum(terms)),"Teacher contributions changed")
            grad=torch.cat(torch.autograd.grad(loss,logits))
            require(torch.isfinite(grad).all() and grad.abs().sum()>0,"Invalid gradients")
        checked.add(kind)
        if len(checked)==3:
            break
    require(checked=={"cd","land","both"},"Missing sample type")
    return sorted(checked)


def main(action,*params):
    torch.set_num_threads(2)
    spec=expected()
    path=ROOT/"ready.json"
    if action=="prepare":
        ROOT.mkdir(exist_ok=True)
        with (ROOT/"prepare.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            cases=fixture()
            if not path.exists():
                write(path,spec)
            require(parse(path)==spec,"Existing setup differs")
            print("Verified",cases,checksum(path),flush=True)
        return
    require(parse(path)==spec and not (ROOT/"stop").exists(),"Unknown or paused study")
    if action=="lane":
        print(*LANES[int(params[0])])
    else:
        transfer.run(action,*params,root=ROOT,jobs=JOBS)


if __name__=="__main__":
    main(*sys.argv[1:])
