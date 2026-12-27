"""Effect of supervision weight with frozen Qwen, map and temporal dispatch."""
import argparse
import fcntl
from pathlib import Path

import torch

from scripts import vision_routes as routes
from scripts.map_data import ROOT, write
from scripts.night import checksum, parse, require

OUT = ROOT/"weight-routes"
SETTINGS = {"light": ("both", .1), "edge_kd": ("all", .8)}


def pairs(setting):
    mode, weight = SETTINGS[setting]
    jobs = {}
    for prefix in ("p_", "q_"):
        job, control = prefix+setting, prefix+mode
        base = routes.trial.map_joint.JOBS[job][0]
        require(routes.controls.difference(control,job)=="weight" and
                routes.trial.map_joint.JOBS[job]==(base,mode,weight,"1.5e-6") and
                routes.trial.map_joint.JOBS[control]==(base,mode,.3,"1.5e-6"), "Unmatched supervision")
        jobs[job] = control
    return jobs


def plan(setting):
    routes.guard(OUT/setting)
    require(not (OUT/"stop").exists(), "Paused")
    base = routes.plan("visual_kd")
    matched = pairs(setting)
    paths = {k:checksum(routes.trial.OUT/(k+".json")) for k in (*matched,*matched.values())}
    controls = {}
    for job,control in matched.items():
        path = routes.controls.OUT/(job+".json")
        data = parse(path)
        require(data["sources"][job]==paths[job] and data["sources"][control]==paths[control] and
                data["controls"][control]["field"]=="weight" and
                data["code"]==checksum(Path("scripts/transfer_controls.py")), "Different single-model comparison")
        controls[job] = checksum(path)
    files = ("scripts/weight_routes.py","qwen_rs/temporal_review.py","qwen_rs/auto_experts.py")
    return dict(base,setting=setting,pairs=matched,sources=paths,controls=controls,
                prior=routes.compact.SOURCE,code={**base["code"],**{k:checksum(Path(k)) for k in files}})


def verify(report):
    previous = parse(routes.compact.review.OUT/"audit.json")
    for job,control in report["pairs"].items():
        reference = previous["rows"][control]
        old,new = report["rows"][control],report["rows"][job]
        prior = reference["modes"]["compact"]
        require(all(old[k]==reference[k] for k in ("weights","det")) and
                all(old[k]==prior[k] for k in ("change","routes","vs_qwen")), "Different compact control")
        raw = parse(routes.controls.OUT/(job+".json"))["controls"][control]
        require(report["paired"][job]["single"]==raw["localization"], "Unexpected single-model transition")
        for item in (old,new):
            c = item["change"]
            require(sum(item["routes"])==22248 and c["areas"]["small"]["n"]==3964
                    and c["areas"]["large"]["n"]==5681, "Bad evaluation panel")
        v = new["vs_control"]
        require(new["change"]["small_miss"]-old["change"]["small_miss"]==
                v["transition"]["loss"][0]-v["transition"]["gain"][0] and
                len(v["fp_delta"])==6 and all(new["change"][k]-old["change"][k]==d
                    for k,d in v["fp_delta"].items()), "Misaligned error counts")


def main(setting, action):
    require(__debug__ and not torch.cuda.is_available(), "CPU image only")
    torch.set_num_threads(2)
    folder = OUT/setting
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = plan(setting)
        path, audit = folder/"plan.json", folder/"audit.json"
        if action=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg, "Changed plan")
        print("Plan",checksum(path),flush=True)
        if action=="prepare":
            return
        report = routes.replay(folder,cfg)
        verify(report)
        if action=="score" and not audit.exists():
            write(audit,report)
        require(plan(setting)==cfg and report==parse(audit), "Replay mismatch")
        if action=="check":
            write(folder/"checked.json",dict(plan=checksum(path),sha=checksum(audit)))
        print(action,checksum(audit),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting",choices=SETTINGS)
    parser.add_argument("action",choices=("prepare","score","check"))
    args = parser.parse_args()
    main(args.setting,args.action)
