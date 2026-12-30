"""Matched fourth epoch from map_3ep. Run with QRS_REFINEMENT=ablation."""
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file

from qwen_rs.geo import GeoFusion, SOURCE, pretrained
from scripts import refinement_job as old, scale
from scripts.map_data import DIGEST, SAT_SHA, CD_SHA, write
from scripts.night import checksum, require, parse, train_run, evaluate

ROOT = Path("runs/geo-v1")
CONTROL = "map_3ep"
PARENT = Path("runs/ablation-v1")/CONTROL/"final"
SHA = "3be07e703cab7292de7d613627b90b1df52a745f058148662cd2b4f95f9cb1cb"
META = "198b945eb346f046874141afd766898f8a648e0ddaf3a1fdc5335f5e1a87a03a"
AUDIT = "b0da4d11ea2e24297eae81d3edabdeda71a29f254865970d6c1672d82e97cbba"
JOBS = {"map_4ep":4,"geo_4ep":6}
STEPS = scale.STEPS
RATES = dict(lr=2e-5,vision_lr=1.5e-6,native_lr=1.5e-4)


def args(name,resume=None):
    cmd = old.old.args("rgb_context",resume)
    opts = dict(out=ROOT/name,epochs=1,evidence_decoder=JOBS[name],**RATES)
    if not resume:
        opts["init_from"] = PARENT
    for k,v in opts.items():
        cmd[cmd.index("--"+k.replace("_","-"))+1] = str(v)
    return cmd


def plan():
    files = (*old.old.FILES,"qwen_rs/geo.py","qwen_rs/map_refiner.py","qwen_rs/proposals.py","qwen_rs/joint.py",
             "scripts/geo_job.py","scripts/geo_audit.py","scripts/run_geo.sh","scripts/refinement_job.py",
             "scripts/evidence_audit.py","scripts/transfer_audit.py","scripts/extension_eval.py",
             "scripts/night.py","scripts/map_data.py","scripts/transfer_controls.py")
    return dict(train=DIGEST,sat=SAT_SHA,change=CD_SHA,init=SHA,meta=META,reference=AUDIT,source=SOURCE,
                steps=STEPS,epochs=1,plans={k:args(k) for k in JOBS},code={f:checksum(Path(f)) for f in files})


def verify_parent():
    require(old.ABLATE and old.ROOT==PARENT.parents[1],"Set QRS_REFINEMENT=ablation")
    scale.validate()
    require(checksum(PARENT/"rs.safetensors")==SHA and checksum(PARENT/"rs.json")==META
            and checksum(old.ROOT/(CONTROL+".audit.json"))==AUDIT
            and parse(old.ROOT/(CONTROL+".verified.json"))==dict(sha=AUDIT,plan=checksum(old.ROOT/"ready.json"))
            and parse(PARENT.parent/"checked.json")==old.verified(CONTROL),"Unverified baseline")


def verified(name):
    folder = ROOT/name
    require(parse(folder.with_suffix(".plan.json"))==dict(args=args(name),init=SHA,train=DIGEST),
            "Different training plan")
    ckpt = folder/f"checkpoint-{STEPS}"
    state = parse(ckpt/"trainer_state.json")
    digest = checksum(folder/"final/rs.safetensors")
    require(state["global_step"]==state["max_steps"]==STEPS and state["epoch"]==1 and
            digest==checksum(ckpt/"rs.safetensors") and digest!=SHA,"Incomplete fourth epoch")
    meta = parse(PARENT/"rs.json")
    meta.update(init_from=str(PARENT),**RATES)
    meta["tuning"]["evidence_decoder"] = JOBS[name]
    init = load_file(str(PARENT/"rs.safetensors"))
    weights = load_file(str(folder/"final/rs.safetensors"))
    added = {}
    frozen = ("evidence_decoder.frozen.","evidence_decoder.geo.encoder.")
    if JOBS[name]==6:
        meta["geo_source"] = SOURCE
        module = GeoFusion(meta["spec"]["text_width"])
        module.encoder.load_state_dict(pretrained(),strict=True)
        added = module.state_dict(prefix="evidence_decoder.geo.")
        for key in ("edge","semantic.1","land.1","pixel.2"):
            require(weights["evidence_decoder.geo."+key+".weight"].count_nonzero()>0,"Inactive readout")
    require(parse(folder/"final/rs.json")==meta==parse(ckpt/"rs.json"),"Settings drift")
    expected = init|added
    require({k:t.shape for k,t in weights.items()}=={k:t.shape for k,t in expected.items()}
            and all(torch.isfinite(v).all() for v in weights.values()),"Unexpected tensors")
    require(all(torch.equal(weights[k],v) for k,v in expected.items() if k.startswith(frozen)),
            "Frozen feature weights changed")
    def trainable(d):
        return sum(t.numel() for k,t in d.items() if not k.startswith(frozen))
    return dict(sha256=digest,parameters=trainable(weights),additional=trainable(added))


def prepare():
    verify_parent()
    require(not ROOT.exists(),"Check existing run")
    module = GeoFusion(parse(PARENT/"rs.json")["spec"]["text_width"])
    module.encoder.load_state_dict(pretrained(),strict=True)
    obj = plan()
    a,b = obj["plans"].values()
    require([a[i-1] for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]==
            ["--out","--evidence-decoder"],"Unmatched arguments")
    for n in JOBS:
        extra = args(n,"resume")
        require("--init-from" not in extra and "--resume" in extra,"Unexpected resume")
    ROOT.mkdir()
    write(ROOT/"ready.json",obj)
    print("Plan",checksum(ROOT/"ready.json"),"additional trainable",
          sum(p.numel() for p in module.parameters() if p.requires_grad),
          "frozen",sum(p.numel() for p in module.encoder.parameters()))


def run(name,phase):
    require(parse(ROOT/"ready.json")==plan() and name in JOBS and phase in old.old.zoom.PHASES and
            torch.cuda.device_count()==1,"Wrong run or device")
    verify_parent()
    folder = ROOT/name
    if phase=="train":
        train_run(folder,DIGEST,lambda resume:args(name,resume),init_hash=SHA,timeout=43200)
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
        prepare()
    else:
        run(*sys.argv[1:])
