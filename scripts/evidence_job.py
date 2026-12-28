"""Matched training of two Qwen RGB feature decoders with the q_visual_all budget."""
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file

from qwen_rs.evidence import EvidenceDecoder, SOURCES
from scripts import map_joint as base, scale, zoom
from scripts.map_data import CD_SHA, DIGEST, ROOT as MAP, SAT_SHA, write
from scripts.night import checksum, evaluate, parse, require, train_run

ROOT = Path("runs/evidence-v1")
CONTROL = "q_visual_all"
REFERENCE = "afbaf64e300cdbb39154361febe03c90b224f1097a07852c97eeb9f904c716fc"
WEIGHTS = "af74002bce9f64148df9c40d75786b05e92dbc35cd0d2dd2a1d9e9990e5a35e5"
JOBS = {"rgb_aligned":1, "rgb_context":2}
LANES = tuple(JOBS)
FILES = ("mapping.py","qwen_rs/model.py","qwen_rs/backbone.py","qwen_rs/runtime.py",
         "qwen_rs/evidence.py","qwen_rs/swift_trainer.py","qwen_rs/specialist.py",
         "scripts/evidence_job.py","scripts/map_joint.py","scripts/scale.py")


def args(name,resume=None):
    cmd = base.args(CONTROL,resume)
    cmd[cmd.index("--out")+1] = str(ROOT/name)
    return cmd+["--evidence-decoder",str(JOBS[name])]


def expected():
    return dict(train=DIGEST,init=zoom.SHA,sat=SAT_SHA,cd=CD_SHA,steps=scale.STEPS,
                control=CONTROL,weights=WEIGHTS,reference=REFERENCE,sources=SOURCES,
                lanes=list(LANES),plans={k:args(k) for k in JOBS},
                code={k:checksum(Path(k)) for k in FILES})


def reference():
    folder = base.ROOT/CONTROL
    require(checksum(MAP/"transfer-audit"/(CONTROL+".json"))==REFERENCE and
            parse(folder/"checked.json")==base.verified(CONTROL) and
            checksum(folder/"final/rs.safetensors")==WEIGHTS,"Unverified control")
    return folder/"final"


def prepare():
    require(not ROOT.exists() and DIGEST==scale.DIGEST,"Inspect existing queue or training split")
    scale.validate()
    meta = parse(reference()/"rs.json")
    decoder = EvidenceDecoder(meta["spec"]["text_width"],2)
    decoder.initialize(MAP,DIGEST)
    print("New trainable and frozen",*[sum(t.numel() for t in decoder.parameters()
                                          if t.requires_grad==flag) for flag in (True,False)],flush=True)
    ROOT.mkdir()
    write(ROOT/"ready.json",expected())
    print("Ready",checksum(ROOT/"ready.json"),flush=True)


def verified(name):
    ref = reference()
    path = ROOT/name
    steps = scale.STEPS
    require(parse(path.with_suffix(".plan.json"))==dict(args=args(name),init=zoom.SHA,train=DIGEST),
            "Plan mismatch")
    ckpt = path/f"checkpoint-{steps}"
    state = parse(ckpt/"trainer_state.json")
    digest = checksum(path/"final/rs.safetensors")
    require(state["global_step"]==state["max_steps"]==steps and state["epoch"]==1 and
            digest==checksum(ckpt/"rs.safetensors"),"Incomplete training")
    meta = parse(ref/"rs.json")
    meta["tuning"]["evidence_decoder"] = JOBS[name]
    meta["evidence_sources"] = SOURCES
    require(parse(path/"final/rs.json")==meta==parse(ckpt/"rs.json"),"Settings drift")
    decoder = EvidenceDecoder(meta["spec"]["text_width"],JOBS[name])
    decoder.initialize(MAP,DIGEST)
    weights = load_file(str(path/"final/rs.safetensors"))
    shapes = {k:t.shape for k,t in load_file(str(ref/"rs.safetensors")).items()}
    shapes.update({k:t.shape for k,t in decoder.state_dict(prefix="evidence_decoder.").items()})
    require(shapes=={k:t.shape for k,t in weights.items()} and
            all(torch.isfinite(t).all().item() for t in weights.values()),"Missing or invalid tensors")
    for k,t in decoder.frozen.state_dict(prefix="evidence_decoder.frozen.").items():
        require(torch.equal(t,weights[k]),"Frozen RGB encoder changed")
    for k in decoder.masks:
        require(weights[f"evidence_decoder.masks.{k}.1.weight"].count_nonzero().item()>0,"Unused output")
    count = sum(v.numel() for k,v in weights.items() if not k.startswith("evidence_decoder.frozen."))
    return dict(sha256=digest,parameters=count,frozen=sum(t.numel() for t in decoder.frozen.parameters()))


def run(name,phase):
    require(parse(ROOT/"ready.json")==expected() and name in JOBS and phase in zoom.PHASES and
            torch.cuda.device_count()==1,"Unexpected job or device")
    folder = ROOT/name
    scale.validate()
    if phase=="train":
        train_run(folder,DIGEST,lambda resume:args(name,resume),init_hash=zoom.SHA,timeout=28800)
        write(folder/"checked.json",verified(name))
        return
    record = verified(name)
    require(parse(folder/"checked.json")==record,"Weights changed")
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
