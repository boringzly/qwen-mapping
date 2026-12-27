"""Full-panel replay of auto-generated, with separate end-to-end CLI spot checks."""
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
from scripts import generated_land_predict as model, path_review as study, vision_routes as routes
from scripts import path_dispatch as previous
from scripts import temporal_audit as temporal, auto_expert_audit as old
from scripts.check_auto_experts import read_mask
from scripts.extension_scores import FIELDS, paired_masks
from scripts.map_data import ROOT, DIGEST, CD, SAT, CD_SHA, SAT_SHA, key, target, training, validation, write
from scripts.map_specialist import score_land
from scripts.night import EVAL, check_val, checksum, parse, require
from scripts.scale_change_audit import counts_by_id


OUT = ROOT/"auto-generated"
JOB = "p_visual_kd"
TRIAL = routes.trial
SOURCE = "b7937b42e863777cc0ebed2a7acaf0a56d50665529b1a83861055e015a660894"
REFERENCE = "fd78d947cb26b8e113bc38cc35d4cfef6fb00bd873a15553c5aaa99631dcaa59"
BASE = routes.OUT/"visual_kd"
CHECKPOINT = TRIAL.map_joint.ROOT/JOB/"final"


PRIOR = "8c2020afde6ff609b404dee907bf045f7dffab2c5bec8beca7bc28b4c7532235"
REVIEW = "7a69a1af7f771cc885ee9fa2d080120221a0a2848417c9f2f06556dc4c44c5e5"
SEAL = "c5b3997c45ba3d66836d68d9af35ec609398c9376e05b6218805eba3aa1d1e14"


def plan():
    routes.guard(OUT)
    study.guard()
    require(checksum(previous.OUT/"audit.json")==PRIOR and
            parse(previous.OUT/"checked.json")==dict(plan=checksum(previous.OUT/"plan.json"),sha=PRIOR)
            and checksum(BASE/"audit.json")==REFERENCE and checksum(TRIAL.OUT/(JOB+".json"))==SOURCE
            and checksum(CHECKPOINT/"rs.safetensors")==parse(BASE/"audit.json")["rows"][JOB]["weights"],
            "Changed Qwen reference")
    require(checksum(study.OUT/"verified.sha256")==SEAL and checksum(study.OUT/"audit.json")==REVIEW and
            parse(study.OUT/"plan.json")==study.plan() and model.REVIEW=="local_hard","Wrong frozen recipe")
    for line in (study.OUT/"verified.sha256").read_text().splitlines():
        expected,name = line.split()
        require(checksum(study.OUT/name)==expected,"Unsealed validation maps")
    files = ("mapping.py","scripts/expert_predict.py","scripts/path_land_predict.py","scripts/path_dispatch.py",
             "scripts/compact_change_predict.py","scripts/vision_routes.py","qwen_rs/auto_experts.py",
             "qwen_rs/temporal_review.py","scripts/auto_expert_audit.py","scripts/transfer_audit.py",
             "scripts/generated_dispatch.py","scripts/generated_land_predict.py","scripts/latent_predict.py",
             "scripts/path_review.py","scripts/extension_scores.py")
    return dict(train=DIGEST,val=SAT_SHA,cd=CD_SHA,job=JOB,source=SOURCE,reference=REFERENCE,
                prior=PRIOR,land=REVIEW,arm=model.REVIEW,policy="auto-generated",
                code={k:checksum(Path(k)) for k in files})


def read(tile,index,hashes):
    f = study.OUT/(tile+".npz")
    meta = model.gen.OUT/"rgb"/(tile+".json")
    require(checksum(f)==index[tile] and checksum(meta)==hashes[tile],"Changed original inputs")
    raw = study.raw_image(tile,model.HARD,parse(meta))
    with np.load(f,allow_pickle=False) as data:
        semantic = data[model.direct.ARM]
        classes,final = model.review(semantic,raw)
        require(np.array_equal(classes,data[model.HARD]) and np.array_equal(final,data[model.REVIEW]),
                "Replayed generation differs")
    return dict(rgb=raw,direct_classes=semantic,generated_classes=classes,class_ids=final)


def dispatched_land():
    root,rows = validation("land",training("land"))
    order = {k:str(i) for i,k in enumerate(sorted({r["group"] for r in rows}))}
    by_tile = defaultdict(list)
    for r in rows:
        by_tile[key(r)].append(r)
    index = parse(study.OUT/"index.json")
    hashes = parse(model.gen.OUT/"rgb-index.json")
    require(set(index)==set(by_tile) and len(index)==500, "Mismatched map tiles")
    stats = defaultdict(Counter)
    spatial = defaultdict(lambda:defaultdict(Counter))
    for tile,pair in by_tile.items():
        require(len(pair)==2 and pair[0]["mask"]==pair[1]["mask"],"Mismatched instructions")
        code = read(tile,index,hashes)["class_ids"]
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
    ref = parse(study.OUT/"audit.json")["rows"][model.REVIEW]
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
            for out,args in ((plain,[]),(auto,["--experts","auto-generated"])):
                p = subprocess.run([*cmd,*args,"--out",str(out)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
                if p.returncode:
                    msg = p.stderr.decode(errors="replace").strip().splitlines()
                    raise RuntimeError("CLI failure "+task+" "+(msg[-1].split(":")[0] if msg else "unknown"))
            original,updated = (parse(d/"result.json") for d in (plain,auto))
            info = updated.pop("experts")
            require(updated==original and updated["task"]==task and info["requested"]=="auto-generated","Original changed")
            if task=="detect":
                require(info["selected"]==info["route"]=="boxes" and "boxes" in original,"Different detector")
            else:
                require(checksum(plain/"mask.png")==checksum(auto/"mask.png"),"Original mask changed")
                chosen = read_mask(auto,info["selected"])
                if task=="segment":
                    tile = key(row)
                    ref = read(tile,parse(study.OUT/"index.json"),parse(model.gen.OUT/"rgb-index.json"))
                    for field,arr in ref.items():
                        with Image.open(auto/info[field]) as im:
                            require(np.array_equal(np.asarray(im),arr),"Generated CLI output differs: "+field)
                    require(info["route"]=="generated-local" and info["label"]==row["foreground"] and
                            np.array_equal(chosen,ref["class_ids"]==info["label"]),"Wrong dispatch")
                else:
                    expected,_ = select("compact",*[read_mask(auto,k) for k in
                                          ("mask.png",info["proposal"],info["reviewer"])])
                    require(info["route"]=="temporal-compact" and np.array_equal(chosen,expected),
                            "Unexpected temporal review")
            result[task] = info["route"]
            print("Verified",task,info["route"],flush=True)
    return result


def replay():
    # First reproduce the previous Qwen routes, including the complete detection and change panels.
    verified = previous.replay()
    ref = parse(previous.OUT/"audit.json")
    require(all(ref[k]==v for k,v in verified.items()),"Prior dispatch differs")
    a,x = old.dispatched_land()
    b,y = previous.dispatched_land()
    c,z = dispatched_land()
    require(a==ref["control"] and b==ref["segment"] and len(x)==len(y)==len(z)==79,"Different controls")
    pairs = paired_masks({"compact":x,"paths":y,"generated":z},TRIAL.FOCUS,
                         names=("compact","paths","generated"),
                         contrasts=[("compact","paths"),("compact","generated"),("paths","generated")])
    require(pairs["paths − compact"]==ref["effect"] and pairs["generated − paths"]==
            parse(study.OUT/"audit.json")["effects"]["local_hard − path_square"], "Different paired results")
    return dict(segment=c,control=b,compact=a,effects=pairs,
                **{k:verified[k] for k in ("change","routes","det","detector_n","weights")})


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
        require(parse(cli)==dict(plan=digest,routes=dict(segment="generated-local",change="temporal-compact",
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
