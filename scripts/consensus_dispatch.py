"""Replay one checkpoint on all tasks and compare CLI predictions to the frozen pixel-vote masks."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from qwen_rs.auto_experts import decide
from scripts import generated_dispatch as prior, change_consensus as study, consensus_change_predict as expert
from scripts.check_auto_experts import read_mask
from scripts.map_data import ROOT, DIGEST, SAT_SHA, CD_SHA, SAT, CD, target, write
from scripts.night import checksum, parse, require


OUT = ROOT/"auto-consensus"
REFERENCE = "b4a12813164a7890283e5b381e5816fa66807b9303fcbb62756fd28944dafb1b"
VOTE = "05a40977f3ea3a1d5a1340a76e286b26a051c46e882181d181fd7694776ef7a7"
SEAL = "11a349ba0063f33348d50ba50deeaf81e680bc23e3383a963919d167768291b6"
JOB = prior.JOB
SRC = study.SRC
POLICY = "auto-consensus"


def guard():
    study.guard()
    prior.routes.guard(OUT)


def plan():
    guard()
    old = parse(prior.OUT/"audit.json")
    cfg = prior.plan()
    require(checksum(prior.OUT/"audit.json")==REFERENCE and old["job"]==JOB=="p_visual_kd" and
            parse(prior.OUT/"checked.json")==dict(sha=REFERENCE,plan=old["plan"]) and
            checksum(prior.CHECKPOINT/"rs.safetensors")==old["weights"], "Different generated route")
    for k,v in cfg.items():
        if k!="code":
            require(old[k]==v,"Different generated inputs")
    for k,v in old["code"].items():
        if k not in ("mapping.py","scripts/expert_predict.py"):
            require(cfg["code"][k]==v,"Changed original implementation")
    p = study.OUT
    a = parse(p/"audit.json")
    require(checksum(p/"audit.json")==VOTE and checksum(p/"verified.sha256")==SEAL and
            checksum(p/"plan.json")==a["plan"] and a["rows"][JOB]["weights"]==old["weights"] and
            a["rows"][JOB]["baseline"]==old["change"] and a["rows"][JOB]["det"]==old["det"] and
            a["val"]==CD_SHA and a["train"]==DIGEST and a["threshold"]==.5 and a["small"]==.01 and
            all(checksum(Path(f))==h for f,h in a["code"].items()), "Changed frozen voting protocol")
    require(checksum(expert.BALANCE/"inference.json")==expert.META and
            checksum(expert.BALANCE/"step.pt")==expert.WEIGHTS, "Unverified temporal weights")
    files = ("scripts/consensus_change_predict.py","scripts/consensus_dispatch.py",
             "qwen_rs/change_presence.py","qwen_rs/change_size.py","qwen_rs/temporal_selection.py",
             "scripts/fusion_change_predict.py","scripts/temporal_train.py")
    return dict(train=DIGEST,sat=SAT_SHA,cd=CD_SHA,reference=REFERENCE,vote=VOTE,job=JOB,
                policy=POLICY,arm="vote",code={**cfg["code"],**a["code"],**{k:checksum(Path(k)) for k in files}})


def inputs():
    root,rows,logs,roster,selections,active,joint,match = SRC.inputs()
    prepared = parse(SRC.OUT/"prepared.json")
    require(SRC.stamp(roster)==prepared and roster==parse(SRC.OUT/"private-roster.json"), "Different roster")
    old,proposed,before = selections[JOB]
    raw = SRC.counts_by_id(prior.CHECKPOINT.parent)
    values = np.array([raw[r["id"]] for r in rows],np.int64)
    areas = SRC.areas(values)
    ref = parse(prior.OUT/"audit.json")
    require(np.bincount(old,minlength=3).tolist()==ref["routes"] and
            SRC.trial.change(before)==ref["change"] and len(rows)==22248,"Unmatched baseline")
    files = {}
    sealed = parse(SRC.OUT/"audit.json")
    require(checksum(SRC.OUT/"audit.json")==study.regime.REFERENCE, "Changed component reference")
    for j,digest in enumerate(sealed["workers"]):
        f = SRC.OUT/f"worker{j}.json"
        require(checksum(f)==digest,"Changed match files")
        files.update(parse(f))

    def resolve(i):
        r = rows[i]
        masks = dict(zip(SRC.ev.MODELS,SRC.ev.unpack(SRC.packed(r,i,logs),r["size"]),strict=True))
        require(old[i] in (1,2),"Expected external expert")
        direct = masks["joint"]
        if old[i]==2:
            require(checksum(SRC.OUT/f"{i}.json")==files[str(i)],"Different match mask")
            direct = SRC.load_mask(i,r,roster,checksum(SRC.OUT/"prepared.json"))
        final,ch = expert.review(int(areas[i]),direct,masks["control"],masks["equal"])
        require(ch in (0,proposed[i]),"Different candidate")
        return direct,final,ch,masks
    return root,rows,resolve,proposed,before


def smoke():
    # First changed case in validation order. The choice uses predictions only.
    _,rows,resolve,proposed,_ = inputs()
    for i in np.flatnonzero(proposed):
        original,chosen,k,masks = resolve(i)
        if k and np.any(original!=chosen):
            sample = rows[i]
            break
    else:
        raise RuntimeError("No active case")
    legacy,sha,_ = prior.EVAL["legacy"]
    routes = {}
    for task,folder,digest in (("change",CD,CD_SHA),("segment",SAT,SAT_SHA),("detect",legacy,sha)):
        guard()
        prior.check_val(folder,digest)
        if task=="change":
            row,prompt = sample,sample["instruction"]
        else:
            row,_,_,prompts = next(v for v in prior.records(folder,"val") if v[1]==task and v[2]=="default")
            prompt = prompts[-1]
        cmd = [sys.executable,"mapping.py","predict","--checkpoint",str(prior.CHECKPOINT),"--threshold","0.3",
               "--prompt",prompt,"--images",*[str(folder/f) for f in row["images"]]]
        with TemporaryDirectory() as tmp:
            plain,auto = Path(tmp)/"plain",Path(tmp)/"auto"
            for out,args in ((plain,[]),(auto,["--experts",POLICY])):
                p = subprocess.run([*cmd,*args,"--out",str(out)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
                if p.returncode:
                    reason = p.stderr.decode(errors="replace").strip().splitlines()
                    raise RuntimeError("Failure on "+task+" "+(reason[-1].split(":")[0] if reason else "unknown"))
            old,new = (parse(d/"result.json") for d in (plain,auto))
            info = new.pop("experts")
            require(old==new and old["task"]==task and info["requested"]==POLICY, "Original result changed")
            if task=="detect":
                require(info["selected"]=="boxes" and "boxes" in old,"Changed detection")
            else:
                require(checksum(plain/"mask.png")==checksum(auto/"mask.png"), "Original mask changed")
                final = read_mask(auto,info["selected"])
                if task=="change":
                    require(np.array_equal(chosen,final) and np.array_equal(read_mask(auto,info["prior"]),original)
                            and info["candidate"]==("control","equal")[k-1] and info["changed"]>0,
                            "CLI pixel decision mismatch")
                    for name in ("joint","control","equal"):
                        require(np.array_equal(read_mask(auto,info["proposals"][name]),masks[name]),
                                "Temporal expert mismatch")
                else:
                    ref = prior.read(prior.key(row),parse(prior.study.OUT/"index.json"),
                                     parse(prior.model.gen.OUT/"rgb-index.json"))
                    for field,arr in ref.items():
                        with Image.open(auto/info[field]) as image:
                            require(np.array_equal(np.asarray(image),arr),"Map changed")
                    require(np.array_equal(final,ref["class_ids"]==row["foreground"]),"Different query mask")
            routes[task] = info["route"]
            print("Verified",task,info["route"],flush=True)
    return routes


def score():
    prior_audit = parse(prior.OUT/"audit.json")
    segment,_ = prior.dispatched_land()
    train = SRC.trial.verify(JOB)
    row = train["rows"][JOB]
    require(train==parse(SRC.trial.OUT/(JOB+".json")) and segment==prior_audit["segment"] and
            decide("detect","",())[0]=="boxes" and row["detector"]["n"]==2784 and
            all(row[v]["routed"]==row[v]["route"]["segment"]==1000 for v in SRC.trial.VIEWS),
            "Changed tasks")
    root,rows,resolve,proposed,before = inputs()
    output = before.copy()
    eligible = modified = 0

    def one(i):
        original,chosen,k,_ = resolve(i)
        y = target(root,rows[i])
        count = SRC.temporal.study.base.count
        require(count(original,y)==before[i].tolist(),"Former prediction mismatch")
        return i,count(chosen,y),int(k>0),int(np.any(chosen!=original))

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,v,active,changed in pool.map(one,np.flatnonzero(proposed)):
            guard()
            output[i] = v
            eligible += active
            modified += changed
    result = study.regime.effects(before,output)
    control = parse(study.OUT/"audit.json")["rows"][JOB]
    require(0<modified<=eligible==control["eligible"] and
            all(control["modes"]["vote"][k]==v for k,v in result.items()), "Unmatched change comparison")
    return dict(segment=segment,n=len(rows),det=row["detector"]["f1"],detector_n=2784,weights=row["weights"],
                eligible=eligible,modified=modified,**result)


def main(action):
    require(__debug__ and action in ("prepare","score","check") and not torch.cuda.is_available(), "CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config = plan()
        path,cli,audit = OUT/"plan.json",OUT/"smoke.json",OUT/"audit.json"
        if action=="prepare" and not path.exists():
            expert.load_models()
            write(path,config)
        require(parse(path)==config,"Wrong settings")
        digest = checksum(path)
        print("Plan",digest,flush=True)
        if action=="prepare" and not cli.exists():
            write(cli,dict(plan=digest,routes=smoke()))
        require(parse(cli)==dict(plan=digest,routes=dict(segment="generated-local",change="temporal-consensus",
                detect="boxes")),"Actual commands required")
        if action=="prepare":
            return
        result = dict(plan=digest,smoke=checksum(cli),**config,**score())
        if action=="score" and not audit.exists():
            write(audit,result)
        require(parse(audit)==result and plan()==config,"Different replay")
        if action=="check":
            write(OUT/"checked.json",dict(plan=digest,sha=checksum(audit)))
        print(action,checksum(audit),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
