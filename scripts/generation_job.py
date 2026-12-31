"""Train matched 4B continuations of the sealed DINO expanded checkpoint."""
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from qwen_rs.map_generation import CrossDepth,NativeLand,LabelHead
from scripts import joint_job as prior
from scripts.map_data import write
from scripts.night import checksum,parse,require,train_run,evaluate
from scripts.generation_series import ROOT,GEN,GEN_PLAN,OLD,location,SERIES

CONTROL="expanded"
PARENT=prior.ROOT/CONTROL/"final"
PREV="b85bac433dc97811adb50570dafb0995317c26d9d137eb39ac3bf3ad0f75202c"
SHA="7cc379ddb3880e82549e1a3794f6cd1d0022eac95254813233e5e35a01d1bca2"
META="4b3dd453d8c58e322bbefd963e6ecfb6cfc7199986019b5c28db81099004d7ce"
AUDIT="893dfb0d0ef1c62d1cdfebcb4d59b948c2b7ff944e6aa984528c883ba900fa43"
TRAIN="f4385ed71de747d9d036b1ac175dd54924347650c143705f93b34ab2116a9250"
STEPS=9792
RATES=dict(lr=1.2e-5,vision_lr=1e-6,native_lr=1e-4)
TAIL=dict(dino_layers=2,dino_lr=5e-7)
DEEP=dict(**TAIL,deep_fusion=True)
LAND=dict(**DEEP,fine_land=True)
MINING=dict(region_mining=.12)
FULL=LAND|MINING
JOBS=dict(continued={},combined=FULL,draw=dict(**FULL,label_head="diffusion"),
          direct=dict(**FULL,label_head="direct"),thaw=TAIL,deep=DEEP,native=LAND,mined=MINING)
LANES=[["continued","draw","thaw","native"],["combined","direct","deep","mined"]]
CONTRASTS=[("continued","combined"),("direct","draw"),("combined","draw"),("combined","direct"),
           ("continued","thaw"),("thaw","deep"),("deep","native"),("native","combined"),
           ("continued","mined"),("mined","combined")]
PREFIX="evidence_decoder.scene_time."
FILES=("qwen_rs/map_generation.py","qwen_rs/model.py","qwen_rs/backbone.py","qwen_rs/scene_time.py",
       "qwen_rs/evidence.py","qwen_rs/runtime.py","qwen_rs/swift_trainer.py","mapping.py",
       "scripts/generation_job.py","scripts/generation_audit.py","scripts/generation_report.py",
       "scripts/run_generation.sh","scripts/joint_job.py","scripts/joint_report.py","scripts/refinement_report.py",
       "scripts/generation_series.py","qwen_rs/aligned_flow.py")
if OLD:
    JOBS={k:dict(**FULL,label_head=k) for k in ("flow","feedback")}
    LANES=[["flow"],["feedback"]]
    CONTRASTS=[("flow","feedback"),("draw","flow"),("draw","feedback"),("direct","flow"),("direct","feedback")]
if SERIES in ("raster","holiday"):
    FILES+=("qwen_rs/raster.py","qwen_rs/raster_predict.py","scripts/raster_eval.py","scripts/raster_scores.py",
            "scripts/raster_geometry.py","scripts/raster_cache.py","scripts/map_data.py")
    JOBS={k:dict(**FULL,label_head=k) for k in ("onepass","categorical")}
    LANES=[["onepass"],["categorical"]]
    CONTRASTS=[("onepass","categorical")]
OPTIONS={**{k:dict(**FULL,label_head="diffusion" if k=="draw" else "direct") for k in OLD},**JOBS}
if SERIES=="holiday":
    from qwen_rs.map_objectives import STUDIES
    FILES+=("qwen_rs/map_objectives.py","scripts/run_holiday.sh","scripts/observe_gpus.sh")
    LANES=[[objective+"_"+mode for objective in STUDIES] for mode in OLD]
    JOBS={k:dict(**FULL,label_head=mode,map_objective=objective)
          for mode,lane in zip(OLD,LANES) for k,objective in zip(lane,STUDIES)}
    OPTIONS={**{k:dict(**FULL,label_head=k) for k in OLD},**JOBS}
    CONTRASTS=list(zip(*LANES))+[(mode,k) for mode,lane in zip(OLD,LANES) for k in lane]


def args(name,resume=None):
    cmd=prior.args(CONTROL,resume)
    opts=dict(out=location(name)/name,**RATES)
    if not resume:
        opts["init_from"]=PARENT
    for k,v in opts.items():
        cmd[cmd.index("--"+k.replace("_","-"))+1]=str(v)
    for k,v in OPTIONS[name].items():
        cmd.append("--"+k.replace("_","-"))
        if v is not True:
            cmd.append(str(v))
    return cmd


def plan():
    files=sorted(set(parse(prior.ROOT/"ready.json")["code"])|set(FILES))
    links={"generation":GEN_PLAN} if OLD else {}
    if SERIES=="holiday":
        links=dict(raster=GEN_PLAN,carto="545ee9474e32f10a741b2fb0704d1c683550331d4d6ed5e689fb217dd28f5014")
    if SERIES in ("raster","holiday"):
        links.update(flow="3dc8a81e62f4bd520b50b1c0c0f588262095f4dac17d88ddc405b7731ccdadda",
                     protocol=dict(land=500,edge_pairs=192,change=22248,seed=314159,steps=4))
    return dict(**links,previous=PREV,parent=SHA,meta=META,reference=AUDIT,train=TRAIN,lanes=LANES,
                steps=STEPS,contrasts=[list(c) for c in CONTRASTS],options=JOBS,
                plans={k:args(k) for k in JOBS},code={k:checksum(Path(k)) for k in files})


def validate():
    if OLD:
        require(checksum(GEN/"ready.json")==GEN_PLAN and
                all(parse(GEN/"ready.json")["plans"][k]==args(k) for k in OLD),"Different generation controls")
    require(checksum(prior.ROOT/"ready.json")==PREV and checksum(PARENT/"rs.json")==META
            and checksum(PARENT/"rs.safetensors")==SHA and prior.digest(CONTROL)==TRAIN
            and prior.steps(CONTROL)==STEPS,"Different DINO expanded parent")
    prior.validate()
    report=prior.ROOT/(CONTROL+".audit.json")
    require(checksum(report)==AUDIT and parse(prior.ROOT/(CONTROL+".verified.json"))==
            dict(sha=AUDIT,plan=PREV) and parse(report)["row"]["weights"]==SHA,
            "Unverified expanded metrics")
    return parse(report)["row"]


def expected_meta(name):
    meta=parse(PARENT/"rs.json")
    meta.update(init_from=str(PARENT),**RATES)
    for k,v in OPTIONS[name].items():
        (meta if k in ("dino_lr","region_mining","map_objective") else meta["tuning"])[k]=v
    return meta


def additions(name):
    opts=OPTIONS[name]
    extra={}
    if opts.get("deep_fusion"):
        extra.update(CrossDepth(1024).state_dict(prefix=PREFIX+"deep."))
    if opts.get("fine_land"):
        extra.update(NativeLand().state_dict(prefix=PREFIX+"detail."))
    if opts.get("label_head") in ("onepass","categorical"):
        from qwen_rs.raster import RasterHead
        extra.update(RasterHead(opts["label_head"]).state_dict(prefix=PREFIX+"generator."))
    elif opts.get("label_head") in ("flow","feedback"):
        from qwen_rs.aligned_flow import AlignedFlow
        # This sweep is pinned to the 4B language embedding size.
        extra.update(AlignedFlow(2560,opts["label_head"]).state_dict(prefix=PREFIX+"generator."))
    elif opts.get("label_head"):
        extra.update(LabelHead(opts["label_head"]).state_dict(prefix=PREFIX+"generator."))
    return extra


def verified(name):
    folder=location(name)/name
    require(parse(folder.with_suffix(".plan.json"))==dict(args=args(name),init=SHA,train=TRAIN),
            "Different continuation settings")
    ck=folder/f"checkpoint-{STEPS}"
    state=parse(ck/"trainer_state.json")
    sha=checksum(folder/"final/rs.safetensors")
    require(sha!=SHA and sha==checksum(ck/"rs.safetensors") and state["epoch"]==1 and
            state["global_step"]==state["max_steps"]==STEPS and
            parse(folder/"final/rs.json")==expected_meta(name)==parse(ck/"rs.json"),"Incomplete model")
    opts=OPTIONS[name]
    for flag,metric in (("label_head","label_loss"),("region_mining","region_mining"),("synonyms","synonym")):
        if flag=="synonyms" or flag in opts:
            require(any(metric in r for r in state["log_history"]),"Missing training objective "+metric)
    w=load_file(str(folder/"final/rs.safetensors"))
    old=load_file(str(PARENT/"rs.safetensors"))
    new=additions(name)
    require({k:t.shape for k,t in w.items()}=={k:t.shape for k,t in (old|new).items()}
            and all(torch.isfinite(v).all() for v in w.values()),"Changed or nonfinite tensors")
    tail=tuple(PREFIX+f"encoder.layer.{i}." for i in range(24-opts.get("dino_layers",0),24))
    fixed=("evidence_decoder.frozen.",PREFIX+"encoder.")
    require(all(torch.equal(v,w[k]) for k,v in old.items() if k.startswith(fixed) and
                not k.startswith(tail)),"Frozen RGB/DINO weights drifted")
    for block in tail:
        require(any(not torch.equal(v,w[k]) for k,v in old.items() if k.startswith(block)),
                "DINO tail did not learn")
    for key in ("deep.fuse.2","detail.edge","detail.mask.1","generator.denoise.3","generator.decode.2","generator.out.0","generator.out.1"):
        k=PREFIX+key+".weight"
        if k in new:
            require(w[k].count_nonzero()>0,"Unused extension "+key)
    trainable=sum(v.numel() for k,v in w.items() if not k.startswith(fixed) or k.startswith(tail))
    return dict(sha256=sha,parameters=trainable,additional=trainable-54739895)


def prepare():
    require(not torch.cuda.is_available() and not ROOT.exists(),"Prepare a new queue on CPU")
    validate()
    require(sorted(sum(LANES,[]))==sorted(JOBS) and all(a in OPTIONS and b in JOBS for a,b in CONTRASTS),
            "Incomplete lane assignment")
    for k in JOBS:
        cmd=args(k,"resume")
        require("--resume" in cmd and "--init-from" not in cmd and
                args(k)[args(k).index("--init-from")+1]==str(PARENT),"Resume or warm-start conflict")
        print(k,54739895+sum(t.numel() for t in additions(k).values())+
              (25194496 if "dino_layers" in JOBS[k] else 0))
    obj=plan()
    ROOT.mkdir()
    write(ROOT/"ready.json",obj)
    print("Generation plan",checksum(ROOT/"ready.json"))


def run(name,phase):
    require(name in JOBS and phase in ("train","segment","change","legacy")
            and torch.cuda.device_count()==1 and parse(ROOT/"ready.json")==plan(),"Wrong job or code")
    validate()
    folder=ROOT/name
    if phase=="train":
        train_run(folder,TRAIN,lambda resume:args(name,resume),init_hash=SHA,timeout=64800)
        write(folder/"checked.json",verified(name))
        return
    record=verified(name)
    require(parse(folder/"checked.json")==record,"Changed checkpoint")
    if phase=="segment":
        if SERIES in ("raster","holiday"):
            from scripts.raster_eval import run as maps
            maps(name,folder/"final",record["sha256"])
        from scripts.extension_eval import run as segment
        segment(name,base=folder,results_root=ROOT,digest=record["sha256"],probe_masks=True)
    else:
        evaluate(name,phase,root=ROOT,diagnostics=True,probe_masks=phase=="change")


if __name__=="__main__":
    torch.set_num_threads(2)
    if SERIES=="holiday" and sys.argv[1:2]==["lane"]:
        require(len(sys.argv)==3 and sys.argv[2] in ("0","1") and parse(ROOT/"ready.json")==plan(),"Wrong lane or plan")
        print(" ".join(LANES[int(sys.argv[2])]))
    elif sys.argv[1:]==["prepare"]:
        prepare()
    else:
        run(*sys.argv[1:])
