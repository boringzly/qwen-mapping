"""Frozen 4B experiment plan for semantic readout, video encoding and additional CD pairs."""
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file

from scripts import joint_data as data, geo_job as base, scale
from scripts.map_data import write
from scripts.night import require,parse,checksum,check_val,train_run,evaluate
from qwen_rs.scene_time import SceneTime, SEMANTIC, VIDEO, DINO_FILES, visual_weights
from qwen_rs.geo import SOURCE

ROOT = Path("runs/joint-v1")
PREV = "c116dbb74ccdcb3ae2e4f56748a9f492b28200ffbe07325cb00fcf113a9b132f"
DATA_SHA = "f886bacbbf4303ecd1e4587c605cc26c0e2081de82a9348fba8ea08043d16bc5"
# Each arm starts from the SAME map-only parent, including the two current controls.
JOBS = {"sat":10,"both":9,"expanded":10,"replay":10,"words":7,"video":8,"semantic":7,"ssl":11,
        "freq":12,"satfreq":13}
LANES = [["sat","expanded","words","semantic","freq"],["both","replay","video","ssl","satfreq"]]
CONTRASTS = [("both","sat"),("replay","expanded"),("sat","expanded"),("sat","replay"),
             ("semantic","words"),("words","both"),("video","both"),("ssl","sat"),
             ("video","freq"),("expanded","satfreq")]
FILES = ("qwen_rs/scene_time.py","qwen_rs/paraphrase.py","qwen_rs/data.py","qwen_rs/map_supervision.py",
         "qwen_rs/mask_training.py","scripts/joint_data.py","scripts/joint_job.py","scripts/joint_audit.py",
         "scripts/run_joint.sh","scripts/geo_job.py","scripts/scale_data.py","scripts/atlas_container.sh")


def extended(name):
    return name in ("expanded","replay","satfreq")


def steps(name):
    return data.UNITS//4 if extended(name) else scale.STEPS


def manifest(name):
    return data.ROOT/("expanded" if name=="satfreq" else name) if extended(name) else data.base.DATA


def digest(name):
    return parse(data.ROOT/"ready.json")["digests"][manifest(name).name] if extended(name) else scale.DIGEST


def paraphrase(name):
    return JOBS[name] in SEMANTIC and name!="semantic"


def args(name,resume=None):
    cmd = base.args("map_4ep",resume)
    opts = dict(out=ROOT/name,data=manifest(name),evidence_decoder=JOBS[name])
    for k,v in opts.items():
        cmd[cmd.index("--"+k.replace("_","-"))+1] = str(v)
    if extended(name):
        cmd+=["--teacher-prefix",str(data.base.DATA/data.TRAIN)]
    if paraphrase(name):
        cmd+=["--synonyms"]
    return cmd


def plan():
    prior = parse(base.ROOT/"ready.json")
    files = sorted(set(prior["code"])|set(FILES))
    return dict(control=PREV,parent=base.SHA,data=DATA_SHA,lanes=LANES,
                contrasts=[list(p) for p in CONTRASTS],encoders=dict(dino=DINO_FILES,ssl=SOURCE),
                train={k:digest(k) for k in JOBS},steps={k:steps(k) for k in JOBS},
                plans={k:args(k) for k in JOBS},code={f:checksum(Path(f)) for f in files})


def validate():
    require(checksum(base.ROOT/"ready.json")==PREV and checksum(data.ROOT/"ready.json")==DATA_SHA,
            "Queue or data changed")
    base.verify_parent()
    spec = parse(data.ROOT/"ready.json")
    require(spec["code"]==checksum(Path("scripts/joint_data.py")) and spec["parent"]==scale.DIGEST
            and spec["units"]==data.UNITS and spec["extra"]==list(data.COUNTS),"Wrong data source")
    for name in ("expanded","replay"):
        require(checksum(manifest(name)/data.TRAIN)==digest(name),"Changed training split")
        check_val(manifest(name),data.zoom.VALID)


def reference():
    seal = parse(base.ROOT/"paired.verified.json")
    path = base.ROOT/"paired.audit.json"
    require(seal==dict(plan=PREV,sha=checksum(path)) and parse(path)["plan"]==PREV,"Unverified controls")
    ref = parse(path)["rows"]
    for k in base.JOBS:
        report=base.ROOT/(k+".audit.json")
        require(parse(base.ROOT/(k+".verified.json"))==dict(plan=PREV,sha=checksum(report))
                and parse(report)["rows"][k]==ref[k] and ref[k]["weights"]==parse(base.ROOT/k/"checked.json")["sha256"]
                and ref[k]["weights"]==checksum(base.ROOT/k/"final/rs.safetensors"),"Reference mismatch")
    return ref


def module(mode):
    m=SceneTime(parse(base.PARENT/"rs.json")["spec"]["text_width"],mode)
    if mode in (10,11,13):
        m.encoder.load_state_dict(visual_weights(mode),strict=True)
    return m


def verified(name):
    folder = ROOT/name
    mode = JOBS[name]
    require(parse(folder.with_suffix(".plan.json"))==dict(args=args(name),init=base.SHA,train=digest(name)),
            "Training provenance changed")
    ckpt = folder/f"checkpoint-{steps(name)}"
    state = parse(ckpt/"trainer_state.json")
    sha = checksum(folder/"final/rs.safetensors")
    require(state["global_step"]==state["max_steps"]==steps(name) and state["epoch"]==1 and
            sha==checksum(ckpt/"rs.safetensors") and sha!=base.SHA,"Incomplete continuation")
    meta = parse(base.PARENT/"rs.json")
    meta.update(init_from=str(base.PARENT),**base.RATES)
    meta["tuning"]["evidence_decoder"]=mode
    if paraphrase(name):
        meta["synonyms"]=True
        require(any("synonym" in r for r in state["log_history"]),"No consistency updates")
    if extended(name):
        meta.update(extension_sha=digest(name),train_units=data.UNITS)
    if mode in (10,11,13):
        meta["scene_encoder"]=SOURCE if mode==11 else DINO_FILES
    require(parse(folder/"final/rs.json")==meta==parse(ckpt/"rs.json"),"Settings drift")
    init = load_file(str(base.PARENT/"rs.safetensors"))
    w = load_file(str(folder/"final/rs.safetensors"))
    prefix="evidence_decoder.scene_time."
    add=module(mode).state_dict(prefix=prefix)
    expected=init|add
    require({k:t.shape for k,t in w.items()}=={k:t.shape for k,t in expected.items()} and
            all(torch.isfinite(v).all() for v in w.values()),"Invalid tensors")
    frozen=("evidence_decoder.frozen.",prefix+"encoder.")
    require(all(torch.equal(w[k],v) for k,v in expected.items() if k.startswith(frozen)),"Frozen drift")
    for k in (["land.raster.2","land.fine.1"] if mode in SEMANTIC else [])+(["time.shift.2"] if mode in VIDEO else []):
        require(w[prefix+k+".weight"].count_nonzero()>0,"Inactive output head")
    def count(tensors):
        return sum(v.numel() for k,v in tensors.items() if not k.startswith(frozen))
    return dict(sha256=sha,parameters=count(w),additional=count(add))


def prepare():
    validate()
    require(not ROOT.exists() and sorted(sum(LANES,[]))==sorted(JOBS),"Existing queue or job mismatch")
    obj = plan()
    for name in JOBS:
        cmd=args(name,"resume")
        require("--init-from" not in cmd and "--resume" in cmd,"Wrong resume")
    for mode in sorted(set(JOBS.values())):
        m=module(mode)
        print(mode,"trainable addition",sum(p.numel() for p in m.parameters() if p.requires_grad),flush=True)
        del m
    ROOT.mkdir()
    write(ROOT/"ready.json",obj)
    print("Ready",checksum(ROOT/"ready.json"))


def run(name,phase):
    require(parse(ROOT/"ready.json")==plan() and name in JOBS and phase in ("train","segment","change","legacy")
            and torch.cuda.device_count()==1,"Wrong job, code or device")
    validate()
    reference()
    folder=ROOT/name
    if phase=="train":
        train_run(folder,digest(name),lambda resume:args(name,resume),init_hash=base.SHA,timeout=64800)
        write(folder/"checked.json",verified(name))
        return
    record=verified(name)
    require(parse(folder/"checked.json")==record,"Changed model")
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
