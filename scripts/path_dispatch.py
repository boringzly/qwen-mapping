"""Full-panel replay of auto-paths, with separate end-to-end CLI spot checks."""
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from qwen_rs.auto_experts import LAND, TEMPORAL, decide
from qwen_rs.data import records
from qwen_rs.diagnostics import edge_counts
from qwen_rs.landcover import LABELS
from qwen_rs.temporal_review import select
from scripts import land_paths as study, path_land_predict as model, vision_routes as routes
from scripts import temporal_audit as temporal, auto_expert_audit as old
from scripts.check_auto_experts import read_mask
from scripts.extension_scores import FIELDS, paired_masks
from scripts.land_detail_audit import checked
from scripts.map_data import ROOT, DIGEST, CD, SAT, CD_SHA, SAT_SHA, key, target, training, validation, write
from scripts.map_specialist import score_land
from scripts.night import EVAL, check_val, checksum, parse, require
from scripts.scale_change_audit import counts_by_id


OUT = ROOT/"auto-paths"
JOB = "p_visual_kd"
TRIAL = routes.trial
SOURCE = "b7937b42e863777cc0ebed2a7acaf0a56d50665529b1a83861055e015a660894"
REFERENCE = "fd78d947cb26b8e113bc38cc35d4cfef6fb00bd873a15553c5aaa99631dcaa59"
BASE = routes.OUT/"visual_kd"
CHECKPOINT = TRIAL.map_joint.ROOT/JOB/"final"


def plan():
    routes.guard(OUT)
    study.guard()
    require(checksum(BASE/"audit.json")==REFERENCE and
            parse(BASE/"checked.json")==dict(plan=checksum(BASE/"plan.json"),sha=REFERENCE) and
            checksum(TRIAL.OUT/(JOB+".json"))==SOURCE and
            checksum(CHECKPOINT/"rs.safetensors")==parse(BASE/"audit.json")["rows"][JOB]["weights"],
            "Changed Qwen reference")
    model.load_model()
    files = ("mapping.py","scripts/expert_predict.py","scripts/path_land_predict.py","scripts/path_dispatch.py",
             "scripts/compact_change_predict.py","scripts/vision_routes.py","qwen_rs/auto_experts.py",
             "qwen_rs/temporal_review.py","scripts/auto_expert_audit.py","scripts/transfer_audit.py",
             "scripts/land_detail_audit.py","scripts/extension_scores.py")
    return dict(train=DIGEST,val=SAT_SHA,cd=CD_SHA,job=JOB,source=SOURCE,reference=REFERENCE,
                land=model.AUDIT,arm=model.ARM,policy="auto-paths",code={k:checksum(Path(k)) for k in files})


def dispatched_land():
    root,rows = validation("land",training("land"))
    order = {k:str(i) for i,k in enumerate(sorted({r["group"] for r in rows}))}
    by_tile = defaultdict(list)
    for r in rows:
        by_tile[key(r)].append(r)
    read,_ = checked(study,study.build,study.STEPS,model.PLAN)
    index = {k[len(model.ARM):] for k in parse(study.OUT/"predictions.json") if k.startswith(model.ARM)}
    require(set(index)==set(by_tile) and len(index)==500, "Mismatched map tiles")
    stats = defaultdict(Counter)
    spatial = defaultdict(lambda:defaultdict(Counter))
    for tile,pair in by_tile.items():
        require(len(pair)==2 and pair[0]["mask"]==pair[1]["mask"],"Mismatched instructions")
        code = read(tile)[model.ARM]
        y = target(root,pair[0])
        valid = y!=255
        for r in pair:
            # Every query in both original 4B runs must be task-correct before this replay.
            text = (r["instruction"],f'把属于{r["query"]}的像素标出来。')
            choices = [decide("segment",p,[code.shape]) for p in text]
            require(choices[0]==choices[1] and choices[0][:2]==(LAND,r["foreground"]), "Unsupported wording")
            predicted = code==choices[0][1]
            label = r["foreground"]
            gold = y==label
            v = edge_counts(*map(torch.from_numpy,(predicted,gold,valid)))
            v.update(tp=int((predicted&gold).sum()),fp=int((predicted&~gold&valid).sum()),
                     fn=int((gold&~predicted).sum()),n=1,empty=int(not gold.any()),
                     empty_fp=int((predicted&valid).sum()) if not gold.any() else 0)
            stats[label].update(v)
            spatial[order[r["group"]]][LABELS[label]].update(v)
    scores = score_land(stats)
    ref = parse(study.OUT/"audit.json")["rows"][model.ARM]
    require(all(scores[k]==ref[k] for k in scores) and
            all(stats[i]==ref["counts"][LABELS[i]] for i in range(1,11)), "Prompt dispatch diverged")
    groups = {g:{label:[v[k] for k in FIELDS] for label,v in group.items()} for g,group in spatial.items()}
    return dict(scores,groups=len(groups),n=len(rows),unique=len(index),wordings=2),groups


def smoke():
    """Run a real pair of CLI calls per task. Compare all original outputs, no target masks."""
    legacy,sha,_ = EVAL["legacy"]
    result = {}
    for task,root,digest in (("segment",SAT,SAT_SHA),("change",CD,CD_SHA),("detect",legacy,sha)):
        routes.guard(OUT)
        check_val(root,digest)
        row,_,_,prompts = next(v for v in records(root,"val") if v[1]==task and v[2]=="default")
        cmd = [sys.executable,"mapping.py","predict","--checkpoint",str(CHECKPOINT),"--prompt",prompts[-1],
               "--threshold","0.3","--images",*[str(root/f) for f in row["images"]]]
        with TemporaryDirectory() as tmp:
            plain,auto = Path(tmp)/"plain",Path(tmp)/"auto"
            for out,args in ((plain,[]),(auto,["--experts","auto-paths"])):
                p = subprocess.run([*cmd,*args,"--out",str(out)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
                if p.returncode:
                    msg = p.stderr.decode(errors="replace").strip().splitlines()
                    raise RuntimeError("CLI failure "+task+" "+(msg[-1].split(":")[0] if msg else "unknown"))
            original,updated = (parse(d/"result.json") for d in (plain,auto))
            info = updated.pop("experts")
            require(updated==original and updated["task"]==task and info["requested"]=="auto-paths","Original changed")
            if task=="detect":
                require(info["selected"]==info["route"]=="boxes" and "boxes" in original,"Different detector")
            else:
                require(checksum(plain/"mask.png")==checksum(auto/"mask.png"),"Original mask changed")
                chosen = read_mask(auto,info["selected"])
                if task=="segment":
                    tile = key(row)
                    expected = study.OUT/model.ARM/(tile+".png")
                    require(checksum(expected)==parse(study.OUT/"predictions.json")[model.ARM+tile],
                            "Different reference map")
                    with Image.open(expected) as f,Image.open(auto/info["class_ids"]) as g:
                        require(info["route"]=="path-square" and info["label"]==row["foreground"] and
                                np.array_equal(f,g) and np.array_equal(chosen,np.asarray(f)==info["label"]),
                                "CLI and validation disagree")
                else:
                    expected,_ = select("compact",*[read_mask(auto,k) for k in
                                          ("mask.png",info["proposal"],info["reviewer"])])
                    require(info["route"]=="temporal-compact" and np.array_equal(chosen,expected),
                            "Unexpected temporal review")
            result[task] = info["route"]
            print("Verified",task,info["route"],flush=True)
    return result


def replay():
    report = TRIAL.verify(JOB)
    require(report==parse(TRIAL.OUT/(JOB+".json")),"Changed task scores")
    q = report["rows"][JOB]
    prior = parse(BASE/"audit.json")
    ref = prior["rows"][JOB]
    require(q["detector"]["n"]==2784 and q["detector"]["f1"]==ref["det"] and
            decide("detect","",())[0]=="boxes" and all(q[v]["routed"]==q[v]["route"]["segment"]==
            q[v]["n"]==1000 for v in TRIAL.VIEWS),"Incorrect task routing")
    a,x = old.dispatched_land()
    b,y = dispatched_land()
    require(a==prior["segment"] and len(x)==len(y)==79,"Different map cohort")
    effect = paired_masks({"compact":x,"paths":y},TRIAL.FOCUS,names=("compact","paths"),
                          contrasts=[("compact","paths")])["paths − compact"]
    panel = temporal.panel()
    require(len(panel)==22248 and all(decide("change",r["instruction"],[r["size"][::-1]]*2)[0]==TEMPORAL
            for r in panel),"Wrong change requests")
    src = temporal.read_pairs(panel,{k:temporal.SOURCE[k] for k in ("inference","validation")})
    raw = counts_by_id(CHECKPOINT.parent)
    m = np.array([raw[r["id"]] for r in panel],np.int64)
    chosen,uses = routes.route(m,src["joint"],src["match"])
    require(TRIAL.change(m)==q["change"] and uses==ref["routes"] and TRIAL.change(chosen)==ref["change"],
            "Different change dispatch")
    return dict(segment=b,control=a,effect=effect,change=ref["change"],routes=uses,det=ref["det"],
                detector_n=q["detector"]["n"],weights=ref["weights"])


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("prepare","score","check"),"CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan()
        path,cli,audit = OUT/"plan.json",OUT/"smoke.json",OUT/"audit.json"
        if action=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Wrong configuration")
        digest = checksum(path)
        print("Plan",digest,flush=True)
        if action=="prepare" and not cli.exists():
            write(cli,dict(plan=digest,routes=smoke()))
        require(parse(cli)==dict(plan=digest,routes=dict(segment="path-square",change="temporal-compact",
                detect="boxes")),"CLI verification required")
        if action=="prepare":
            return
        result = dict(plan=digest,smoke=checksum(cli),**cfg,**replay())
        if action=="score" and not audit.exists():
            write(audit,result)
        require(parse(audit)==result and plan()==cfg,"Replay mismatch")
        if action=="check":
            write(OUT/"checked.json",dict(plan=digest,sha=checksum(audit)))
        print(action,checksum(audit),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
