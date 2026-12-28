"""Two additional epochs from the same context adapter, with matched optimization."""
import os
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file

from scripts import evidence_job as old, scale
from scripts.map_data import DIGEST, SAT_SHA, CD_SHA, write
from scripts.night import checksum, require, parse, train_run, evaluate
from qwen_rs.map_refiner import MapRefiner

STUDY = os.getenv("QRS_REFINEMENT","paired")
require(STUDY in ("paired","ablation"),"Unknown refinement job")
ABLATE = STUDY=="ablation"
ROOT = Path("runs/ablation-v1" if ABLATE else "runs/refinement-v1")
CONTROL = "rgb_context"
PARENT = old.ROOT/CONTROL/"final"
SHA = "8ad389d3e0d68599f92d308cadaf420294b896b68232eab6b73b01f362b3e1f2"
REPORTS = {"rgb_context":"a09864aff6a6530c967db6d680396e278ea274c1a1b888fa177b79a94f485d7d",
           "rgb_aligned":"1e6fb23953f71b23ac11db1e909697f1ce38ad8f8947a0d6190d26fd72364207"}
JOBS = ({"map_3ep":4,"candidate_3ep":5} if ABLATE else {"context_3ep":2,"refined_3ep":3})
EPOCHS = 2
STEPS = EPOCHS*scale.STEPS
RATES = dict(lr=2.5e-5,vision_lr=2e-6,native_lr=1.5e-4)


def args(name,resume=None):
    cmd = old.args(CONTROL,resume)
    options = dict(out=ROOT/name,epochs=EPOCHS,evidence_decoder=JOBS[name],**RATES)
    if not resume:
        options["init_from"] = PARENT
    for k,v in options.items():
        cmd[cmd.index("--"+k.replace("_","-"))+1] = str(v)
    return cmd


def plan():
    files = (*old.FILES,"qwen_rs/map_refiner.py","qwen_rs/proposals.py","qwen_rs/joint.py",
             "scripts/refinement_job.py","scripts/refinement_audit.py","scripts/run_refinement.sh",
             "scripts/evidence_audit.py","scripts/transfer_audit.py","scripts/extension_eval.py")
    return dict(train=DIGEST,sat=SAT_SHA,change=CD_SHA,init=SHA,controls=REPORTS,steps=STEPS,
                epochs=EPOCHS,plans={n:args(n) for n in JOBS},code={f:checksum(Path(f)) for f in files})


def verify_parent():
    scale.validate()
    for k,sha in REPORTS.items():
        path = old.MAP/"evidence-audit"/(k+".json")
        require(checksum(path)==sha and parse(path)["train"]==DIGEST and
                parse(path)["rows"][k]["weights"]==checksum(old.ROOT/k/"final/rs.safetensors")
                and parse(old.ROOT/k/"checked.json")==old.verified(k),"Changed parent or control")
    require(checksum(PARENT/"rs.safetensors")==SHA,"Changed warm start")


def verified(name):
    path = ROOT/name
    require(parse(path.with_suffix(".plan.json"))==dict(args=args(name),init=SHA,train=DIGEST),
            "Changed run plan")
    ckpt = path/f"checkpoint-{STEPS}"
    state = parse(ckpt/"trainer_state.json")
    digest = checksum(path/"final/rs.safetensors")
    require(state["global_step"]==state["max_steps"]==STEPS and state["epoch"]==EPOCHS and
            digest==checksum(ckpt/"rs.safetensors") and digest!=SHA,"Incomplete two-epoch continuation")
    meta = parse(PARENT/"rs.json")
    meta.update(init_from=str(PARENT),**RATES)
    meta["tuning"]["evidence_decoder"] = JOBS[name]
    require(parse(path/"final/rs.json")==meta==parse(ckpt/"rs.json"),"Settings drift")
    init = load_file(str(PARENT/"rs.safetensors"))
    weights = load_file(str(path/"final/rs.safetensors"))
    added = {}
    if JOBS[name]>=3:
        added = MapRefiner(meta["spec"]["text_width"],JOBS[name]).state_dict(prefix="evidence_decoder.refiner.")
        for branch in {3:("land.1","refine.2"),4:("land.1",),5:("refine.2",)}[JOBS[name]]:
            require(weights["evidence_decoder.refiner."+branch+".weight"].count_nonzero()>0,"Unused branch")
    require({k:t.shape for k,t in weights.items()}=={k:t.shape for k,t in (init|added).items()}
            and all(torch.isfinite(v).all() for v in weights.values()),"Unexpected or invalid tensors")
    frozen = "evidence_decoder.frozen."
    require(all(torch.equal(weights[k],v) for k,v in init.items() if k.startswith(frozen)),
            "Changed frozen RGB encoder")
    return dict(sha256=digest,parameters=sum(t.numel() for k,t in weights.items() if not k.startswith(frozen)),
                additional=sum(t.numel() for t in added.values()))


def run(name,phase):
    require(parse(ROOT/"ready.json")==plan() and name in JOBS and phase in old.zoom.PHASES and
            torch.cuda.device_count()==1,"Wrong run or device")
    scale.validate()
    require(checksum(PARENT/"rs.safetensors")==SHA,"Different warm start")
    folder = ROOT/name
    if phase=="train":
        train_run(folder,DIGEST,lambda resume:args(name,resume),init_hash=SHA,timeout=54000)
        write(folder/"checked.json",verified(name))
        return
    record = verified(name)
    require(parse(folder/"checked.json")==record,"Changed checkpoint")
    if phase=="segment":
        from scripts.extension_eval import run as segment
        segment(name,base=folder,results_root=ROOT,digest=record["sha256"],probe_masks=True)
    else:
        evaluate(name,phase,root=ROOT,diagnostics=True,probe_masks=phase=="change")


if __name__=="__main__":
    torch.set_num_threads(2)
    if sys.argv[1:]==["prepare"]:
        verify_parent()
        obj = plan()
        a,b = obj["plans"].values()
        require([a[i-1] for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]==
                ["--out","--evidence-decoder"],"Unmatched arguments")
        for n in JOBS:
            extra = args(n,"resume")
            require("--init-from" not in extra and "--resume" in extra,"Unexpected resume")
        ROOT.mkdir()
        write(ROOT/"ready.json",obj)
        for n,mode in JOBS.items():
            count = 0 if mode==2 else sum(p.numel() for p in
                    MapRefiner(parse(PARENT/"rs.json")["spec"]["text_width"],mode).parameters())
            print("Plan",checksum(ROOT/"ready.json"),n,"new parameters",count)
    else:
        run(*sys.argv[1:])
