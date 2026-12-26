"""Bind the two original specialist reports to training-only exports and frozen models."""
import math

import numpy as np
import torch

from scripts import map_joint, map_specialist as original
from scripts.map_data import ROOT, DIGEST, key, training, validation, LABELS, write
from scripts.night import parse, checksum, require

METRICS = dict(land="cef49894857ddbf5831f527a0bef5284b18003fbc050930a9f5a96fd629543e0",
               change="2c2bedf286c5a90be2da11e3cd1999fc2f28870214cba15b40cc4b7ede9e3a90")
OUT = ROOT/"specialist-audit.json"


def verify_task(task):
    folder = ROOT/task
    for phase in ("train","validate","export"):
        require((map_joint.ROOT/f"{task}.{phase}.done").is_file(),"Missing specialist completion flag")
    rows = training(task)
    _,val = validation(task,rows)
    plan = original.plan(task)
    x = parse(folder/"checked.json")
    f = folder/"expert.safetensors"
    report = parse(folder/"metrics.json")
    require(checksum(folder/"metrics.json")==METRICS[task] and report["n"]==len(val)
            and x["plan"]==plan and x["sha"]==checksum(f) and all(report[k]==v for k,v in x.items()),
            "Original evaluation or specialist changed")
    state = torch.load(folder/"resume.pt",weights_only=True,map_location="cpu")
    net = original.Specialist(task)
    net.load_state_dict(original.load_file(str(f)),strict=True)
    steps = math.ceil(len(rows)/plan["batch"])*plan["epochs"]
    last = parse(folder/"progress.json")
    require(state["epoch"]==plan["epochs"] and state["plan"]==plan and
            last["step"]==last["total"]==steps and
            sum(t.numel() for t in net.parameters())==x["parameters"] and
            all(torch.equal(v,state["net"][k]) and torch.isfinite(v).all() for k,v in net.state_dict().items()) and
            len(state["opt"]["state"])==len(list(net.parameters())) and
            all(float(s["step"])==steps for s in state["opt"]["state"].values()),"Missing updates")
    index = parse(folder/"index.json")
    export = parse(folder/"export.json")
    require(export==dict(train=DIGEST,teacher=x["sha"],n=len(rows),sha=checksum(folder/"index.json")) and
            set(index)==set(map(key,rows)) and not set(index).intersection(map(key,val)),
            "Training exports do not match the frozen split")
    for i,r in enumerate(rows,1):
        require(not (ROOT/"stop").exists(),"Paused")
        path = folder/"soft"/(key(r)+".npy")
        require(r["split"]=="train" and checksum(path)==index[key(r)],"Altered training prediction")
        p = np.load(path,allow_pickle=False,mmap_mode="r")
        require(p.dtype==np.uint8 and p.shape==(11 if task=="land" else 1,*r["size"][::-1]),
                "Unexpected probability grid")
        if i%4000==0:
            print("Verified",task,i,flush=True)
    m = report["metrics"]
    if task=="land":
        values = np.array([m["classes"][k] for k in LABELS[1:]])
        require(values.shape==(10,2) and np.array_equal(values[:7].mean(0),m["seven"]) and
                np.array_equal(values.mean(0),m["ten"]),"Class averages disagree")
    else:
        require(0<=m["large_empty"]<=m["medium_empty"]<=m["any_empty"]<=12603 and
                0<=m["tiny_miss"]<=m["small_miss"]<=3964 and m["fp"]>=m["small_fp"]+m["empty_fp"],
                "Inconsistent change totals")
    return dict(n=report["n"],weights=x["sha"],parameters=x["parameters"],plan=plan,steps=steps,
                metrics=m,report=METRICS[task],export=export)


if __name__=="__main__":
    torch.set_num_threads(2)
    require(__debug__ and not torch.cuda.is_available() and
            parse(map_joint.ROOT/"ready.json")==map_joint.expected(),"Expected transfer plan on CPU")
    result = {k:verify_task(k) for k in ("change","land")}
    if OUT.exists():
        require(parse(OUT)==result,"Original specialist audit changed")
    else:
        write(OUT,result)
    print("Verified",checksum(OUT),flush=True)
