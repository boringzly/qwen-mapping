"""Smoke-test real CLI calls chosen by prior predicted areas, without loading annotation masks."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from qwen_rs.change_agreement import use_expert
from qwen_rs.change_review import review, select
from scripts import decision_review as study
from scripts.map_data import training, validation
from scripts.night import parse, require


def mask(path):
    with Image.open(path) as image:
        data = np.array(image)
    require(data.shape==(512,512) and np.isin(data,[0,255]).all(),"Invalid mask")
    return data>0


def run():
    require(__debug__ and not torch.cuda.is_available(),"Use CPU container")
    torch.set_num_threads(2)
    job = "q_all"
    checkpoint = study.trial.map_joint.ROOT/job/"final"
    root,rows = validation("change",training("change"))
    q,_ = study.model(job,rows)
    _,first,_ = study.prior.screen.records()
    second,_ = study.second("rgb_vae",rows)
    require(np.array_equal(q[:,3:],first[:,3:]) and np.array_equal(q[:,3:],second[:,3:]),"Different panels")
    a,b,c = (v[:,:2].sum(1) for v in (q,first,second))
    original = use_expert(a,b,q[:,4])["both"]
    now = review(a,b,c,q[:,4])["both"]
    eligible = original & (q[:,4]==512**2)
    for agree in (False,True):
        # One disagreement on a veto, one agreement on a non-empty reduction.
        i = int(np.flatnonzero(eligible & (now==agree) & ((b>0)==agree))[0])
        row = rows[i]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"prediction"
            cmd = [sys.executable,"mapping.py","predict","--checkpoint",str(checkpoint),
                   "--prompt",row["instruction"],"--experts","auto-review","--images",
                   *[str(root/f) for f in row["images"]],"--out",str(out)]
            result = subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            if result.returncode:
                errors = result.stderr.decode(errors="replace").strip().splitlines()
                raise RuntimeError("Prediction failed: "+(errors[-1].split(":")[0] if errors else "unknown"))
            pred = parse(out/"result.json")
            info = pred["experts"]
            require(pred["task"]=="change" and info["requested"]=="auto-review" and
                    info["review"]==("agree" if agree else "disagree") and info["auto_selected"]=="mask-temporal.png"
                    and info["selected"]==("mask-temporal.png" if agree else "mask.png"),"Different action")
            masks = [mask(out/f) for f in ("mask.png","mask-temporal.png","mask-review.png")]
            areas = [int(v.sum()) for v in masks]
            require(areas==[info[k] for k in ("qwen_pixels","expert_pixels","review_pixels")] and
                    areas[1:]==[b[i],c[i]],"Different expert area")
            require(np.array_equal(select("both",*masks),mask(out/info["selected"])),"Different output")
            print("Verified native",info["review"],info["selected"],"same 4B area",areas[0]==a[i],flush=True)


if __name__=="__main__":
    run()
