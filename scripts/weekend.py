"""Bounded 4B study. All replicas start at the same verified diverse checkpoint."""
from pathlib import Path
import json
import sys

from scripts.extension_experiment import (arguments as base_args, DATA as ABC, ROOT as PREV, RGB, PARENT,
                                           audit, weights, TRAIN, VALID)
from scripts.night import train_run, parse, checksum, atomic, require, check_val, evaluate
from scripts import sunday_plan as sunday

ROOT=Path("runs/weekend-v1")
POOL=ABC.parent/"weekend"
PARCEL_VAL="52fa5deaf7dc22755e76f552d25c473204d66b529fda3bc981bfb6230878c912"
FROZEN={
    "low":"566b49143f0b83023ee7c454cf1ee470cecdeb35c9cef805cc073a8fba85c9ef",
    "repeat":"e030fb4a61be2b427b3c2428c24b7f5991a148a4f8fc5b256fe16b50d6dd6cdb",
    "wide":"0f2206b77e3d79198f1a41c73c853c3a854764a440cc1e40bd621d15e8199648",
    "parcel_ref":"6148c2713ff72a6d96449ee0903496d5ee98e5cd1ffbbabf79cdee877bd77bfd",
    "parcel":"7992ab80c56b1711f53e6a8a5e703492ce597e508422184be7814c2b38b6e98a",
}
JOBS={
    "B77":("B",77,[],"新卫星复验"),
    "C77":("C",77,[],"15% 航空复验"),
    "low":("low",42,[],"5% 航空"),
    "low77":("low",77,[],"5% 航空复验"),
    "repeat":("repeat",42,[],"重复卫星窗口"),
    "wide":("wide",42,[],"双倍新卫星窗口"),
    "edge":("B",42,["--seg-focus",".25"],"分割边界邻域"),
    "contrast":("B",42,["--land-ranking",".5"],"同图类别对比"),
    "parcel_ref":("parcel_ref",42,[],"地块单指令对照"),
    "parcel":("parcel",42,["--parcel-positive","12"],"四川地块边界"),
    "tiny":("B",42,["--change-focus",".25"],"小变化局部监督"),
    "hard":("B",42,["--hard-background",".1"],"变化难背景"),
    "align":("B",42,["--temporal-align"],"双时相局部匹配"),
    "combo":("B",42,["--seg-focus",".25","--land-ranking",".5","--change-focus",".25",
                     "--hard-background",".1","--temporal-align"],"预设组合复验"),
}


ALL_JOBS = {**JOBS, **sunday.EXTRA}


def steps(variant):
    return 2767 * sunday.SCALES.get(variant, 2 if variant in ("repeat","wide") else 1)


def data(name):
    variant=ALL_JOBS[name][0]
    if variant in sunday.SCALES:
        return sunday.DATA/variant
    return (ABC if variant in ("B","C") else POOL)/variant


def args(name,resume=None):
    _,seed,flags,_=ALL_JOBS[name]
    cmd=base_args("B",resume)
    for k,v in (("--seed",seed),("--out",ROOT/name),("--data",data(name))):
        cmd[cmd.index(k)+1]=str(v)
    if "--change-pos-weight" in flags:
        cmd[cmd.index("--change-pos-weight")+1]=flags[flags.index("--change-pos-weight")+1]
        flags=flags.copy()
        pos=flags.index("--change-pos-weight")
        del flags[pos:pos+2]
    return cmd+flags


def info(name):
    variant=ALL_JOBS[name][0]
    if variant in ("B","C"):
        config=dict(train=audit()["train"][variant],pairs=3532,units=11068)
    elif variant in sunday.SCALES:
        path=sunday.DATA/"audit.json"
        require(checksum(path)==sunday.AUDIT,"Expanded training data changed")
        config=parse(path)[variant]
        require(config["pairs"]==3532*sunday.SCALES[variant],"Pair budget changed")
    else:
        config=parse(POOL/variant/"verified.json")
        require(config["train"]==FROZEN[variant],"Frozen training manifest changed")
        if variant.startswith("parcel"):
            check_val(POOL/"lines",PARCEL_VAL)
    require(checksum(data(name)/TRAIN)==config["train"],"Different training data")
    check_val(data(name),VALID)
    require(config["units"]==4*steps(variant),"Steps changed")
    return config


def verify(name):
    import torch
    from safetensors.torch import load_file
    folder=ROOT/name
    record=info(name)
    require(parse(folder.with_suffix(".plan.json"))==dict(args=args(name),init=RGB,train=record["train"]),
            "Plan drift")
    meta=parse(folder/"final/rs.json")
    last=folder/f'checkpoint-{record["units"]//4}'
    sha=checksum(folder/"final/rs.safetensors")
    cmd=args(name)
    require(sha==checksum(last/"rs.safetensors") and not meta["smoke"] and meta["seed"]==ALL_JOBS[name][1] and
            meta["size"]==768 and meta["pairs"]==record["pairs"] and meta["train_units"]==record["units"] and
            meta["tuning"]==dict(parse(PARENT/"final/rs.json")["tuning"],spectral=False,
                                 temporal_align="--temporal-align" in cmd,local_match="--local-match" in cmd)
            and meta["nir_mode"]=="rgb" and
            meta["pos_weights"]["change"]==float(cmd[cmd.index("--change-pos-weight")+1]),
            "Model or budget changed")
    state=parse(last/"trainer_state.json")
    require(state["global_step"]==record["units"]//4 and state["epoch"]==1,"Not final epoch")
    params=load_file(str(folder/"final/rs.safetensors"))
    require(all(torch.isfinite(p).all().item() for p in params.values()),"Nonfinite parameters")
    from qwen_rs.mask_training import MASK_FLAGS, MASK_WEIGHTS
    for k in ("seg_focus","land_ranking","change_focus","hard_background","parcel_positive",*MASK_WEIGHTS):
        flag="--"+k.replace("_","-")
        expected=float(args(name)[args(name).index(flag)+1]) if flag in args(name) else 0.
        require(meta.get(k,0.)==expected,"Objective changed")
    for k in MASK_FLAGS:
        require(meta.get(k,False)==("--"+k.replace("_","-") in cmd),"Augmentation changed")
    for k in ("temporal_align","local_match"):
        if meta["tuning"][k]:
            require(bool(torch.count_nonzero(params[k+".delta.weight"])),"Inactive matching branch")
    return dict(sha256=sha,parameters=sum(p.numel() for p in params.values()))


def run(name,phase):
    import torch
    torch.set_num_threads(2)
    require(torch.cuda.device_count()==1 and name in ALL_JOBS, "Need one GPU and a known experiment")
    ROOT.mkdir(exist_ok=True)
    weights("prior")
    folder=ROOT/name
    if name in sunday.EXTRA:
        plan=parse(ROOT/"sunday.json")[name]
        require(plan==dict(steps=steps(ALL_JOBS[name][0]),train=info(name)["train"],args=args(name)),
                "Queued experiment changed")
    if phase=="train":
        train_run(folder,info(name)["train"],lambda resume:args(name,resume),init_hash=RGB,
                  timeout=21600 if name in sunday.EXTRA else 7200)
        atomic(folder/"checked.json",json.dumps(verify(name)))
        return
    metadata=verify(name)
    require(parse(folder/"checked.json")==metadata,"Unverified model")
    if phase=="segment":
        from scripts.extension_eval import run as segment
        segment(name,base=folder,results_root=ROOT,digest=metadata["sha256"])
    elif phase in ("change","legacy"):
        evaluate(name,phase,root=ROOT,diagnostics=True)
    elif phase=="boundary":
        from scripts.weekend_parcel import measure
        measure(name)
    else:
        raise ValueError(phase)


if __name__=="__main__":
    run(*sys.argv[1:])
