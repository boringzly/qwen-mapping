"""Run real native RGB inference with and without dispatch, without reading any validation mask."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from qwen_rs.data import records
from qwen_rs.auto_experts import LAND, TEMPORAL
from qwen_rs.change_agreement import select
from scripts import auto_expert_audit as replay
from scripts.map_data import CD, CD_SHA, SAT, SAT_SHA, key
from scripts.night import EVAL, check_val, checksum, parse, require


def read_mask(root,name):
    with Image.open(root/name) as image:
        a = np.array(image)
    require(np.isin(a,[0,255]).all(),"Not a binary mask")
    return a>0


def run(mode="auto"):
    require(mode in ("auto","auto-fusion","auto-compact"),"Unknown test mode")
    job = {"auto":"q_all","auto-fusion":"q_land","auto-compact":"p_all"}[mode]
    if mode in ("auto-fusion","auto-compact"):
        from scripts import auto_fusion_audit as fusion
        from qwen_rs.temporal_selection import select as select_fused
        jobs = fusion.JOBS
    else:
        jobs = replay.JOBS
    require(__debug__ and not torch.cuda.is_available(),"Use CPU image")
    ckpt = replay.trial.map_joint.ROOT/job/"final"
    path = replay.trial.OUT/(job+".json")
    require(checksum(path)==jobs[job] and
            checksum(ckpt/"rs.safetensors")==parse(path)["rows"][job]["weights"],"Wrong 4B checkpoint")
    legacy,sha,_ = EVAL["legacy"]
    for task,root,digest in (("segment",SAT,SAT_SHA),("change",CD,CD_SHA),("detect",legacy,sha)):
        check_val(root,digest)
        row,_,_,prompts = next(v for v in records(root,"val") if v[1]==task and v[2]=="default")
        if mode=="auto-compact" and task=="change":
            from qwen_rs.temporal_review import select as compact_select
            from scripts.temporal_review import choices
            _,rows = fusion.validation("change",fusion.training("change"))
            study = fusion.temporal
            sealed = study.read_pairs(rows,{k:study.SOURCE[k] for k in ("inference","validation")})
            cases = fusion.counts_by_id(ckpt.parent)
            sizes = np.array([sum(cases[r["id"]][:2]) for r in rows])
            branch = choices(sizes,sealed["joint"][:,:2].sum(1),sealed["match"][:,:2].sum(1),
                             sealed["joint"][:,4])["compact"]
            index = int(np.flatnonzero(branch==2)[0])
            row = rows[index]
            prompts = [row["instruction"]]
        cmd = [sys.executable,"mapping.py","predict","--checkpoint",str(ckpt),"--prompt",prompts[-1],
               "--threshold","0.3","--images",*[str(root/f) for f in row["images"]]]
        with TemporaryDirectory() as tmp:
            old,auto = Path(tmp)/"baseline",Path(tmp)/"automatic"
            for dest,args in ((old,[]),(auto,["--experts",mode])):
                result = subprocess.run([*cmd,*args,"--out",str(dest)],stdout=subprocess.DEVNULL,
                                        stderr=subprocess.PIPE)
                if result.returncode:
                    kind = result.stderr.decode(errors="replace").strip().splitlines()
                    raise RuntimeError("Inference failed for "+task+": "+(kind[-1].split(":")[0] if kind else "unknown"))
            before,after = (parse(f/"result.json") for f in (old,auto))
            info = after.pop("experts")
            require(after==before and after["task"]==task and info["requested"]==mode,"Changed Qwen output")
            if task=="detect":
                require(info["route"]==info["selected"]=="boxes" and "boxes" in after,"Wrong box routing")
            else:
                require(checksum(old/"mask.png")==checksum(auto/"mask.png"),"Changed original mask")
                chosen = read_mask(auto,info["selected"])
                if task=="segment":
                    tile = key(row)
                    folder = replay.maps.OUT
                    meta = parse(folder/"audit.json")
                    require(checksum(folder/"audit.json")==replay.MAP and
                            checksum(folder/"index.json")==meta["index"] and
                            checksum(folder/(tile+".npz"))==parse(folder/"index.json")[tile],"Changed map")
                    with np.load(folder/(tile+".npz"),allow_pickle=False) as f:
                        reference = f[replay.ARM]
                    require(info["route"]==LAND and info["label"]==row["foreground"] and
                            np.array_equal(chosen,reference==info["label"]) and
                            np.array_equal(np.asarray(Image.open(auto/info["class_ids"])),reference),
                            "Mismatch with sealed segmentation")
                else:
                    q,expert = read_mask(auto,"mask.png"), read_mask(auto,info["proposal"])
                    if mode=="auto-compact":
                        other = read_mask(auto,info["reviewer"])
                        expected,which = compact_select("compact",q,expert,other)
                        require(info["route"]=="temporal-compact" and which==2 and
                                info["selected"]==info["reviewer"] and np.array_equal(expected,chosen) and
                                all(int(mask.sum())==sum(sealed[k][index,:2]) for mask,k in
                                    ((expert,"joint"),(other,"match"))),"Different compact selection")
                    elif mode=="auto-fusion":
                        expected,take = select_fused("both_open",q,expert)
                        require(info["route"]=="temporal-fusion" and np.array_equal(chosen,expected)
                                and (info["selected"]==info["proposal"])==take,"Incorrect fusion choice")
                        _,rows = fusion.validation("change",fusion.training("change"))
                        index = next(i for i,r in enumerate(rows) if r["id"]==row["id"])
                        study = fusion.temporal
                        sealed = study.read_pairs(rows,{k:study.SOURCE[k] for k in ("inference","validation")})
                        require(int(expert.sum())==sum(sealed["joint"][index,:2]),"Different expert area")
                    else:
                        require(info["route"]==TEMPORAL and np.array_equal(chosen,select("both",q,expert)),
                                "Incorrect temporal selection")
            print("Verified",task,info["route"],info["selected"],flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
