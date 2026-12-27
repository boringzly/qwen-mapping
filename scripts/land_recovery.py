"""Compare each new land map against the same 15 frozen candidates. Counts only."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from scripts import land_consensus as old, land_paths, registered_reader
from scripts.land_error_distance import bins, proximity
from scripts.land_detail_audit import checked
from scripts.map_data import ROOT, DIGEST, SAT_SHA, LABELS, write
from scripts.night import checksum, parse, require
from scripts.vision_routes import guard


OUT = ROOT/"land-recovery"
PRIOR = "e97c6acd5bd688e278a26150755330b8f52a21e81cdfa6ed17c809150926e727"
STUDIES = {
    "control": (None,None),
    "paths": (land_paths,"d5555e84d94a81ddc2907ab6e4d2d9f8075920e46d48d5f5afc0681cc7c11d9e"),
    "reader": (registered_reader,"c7dfbae1f7ec2fabb6b30d66059f3f5608678129d36feb5f1fe125acc0cc3df7"),
}
NAMES = ("plan.json","smoke.json","inference.json","scores.json","predictions.json","audit.json",
         "private-gallery.json")


def plan(study):
    guard(OUT)
    guard(OUT/study)
    require(checksum(old.OUT/"audit.json")==PRIOR and parse(old.OUT/"plan.json")==old.plan() and
            parse(old.OUT/"checked.json")==dict(sha=PRIOR,plan=checksum(old.OUT/"plan.json")),
            "Missing shared-error baseline")
    model,h = STUDIES[study]
    expected = old.palette.source.OUT
    seal = None
    if model:
        expected = model.OUT
        guard(expected)
        sealfile = expected/"verified.sha256"
        require(checksum(expected/"plan.json")==h and parse(expected/"plan.json")==model.plan() and
                sealfile.read_text().splitlines()==[checksum(expected/k)+"  "+k for k in NAMES],
                "Incomplete or changed comparison")
        seal = checksum(sealfile)
    return dict(train=DIGEST,val=SAT_SHA,study=study,baseline=PRIOR,source=checksum(expected/"audit.json"),
                seal=seal,model=h,labels=list(LABELS),anchor=old.ANCHOR,diagnostic=True,
                code=checksum(Path("scripts/land_recovery.py")))


def partitions(x,y,j,maps):
    """Stratify by gold foreground and 0, some or all of the old masks voting foreground."""
    valid,g = y!=255,y==j
    z = (x==j)&valid
    any_yes,all_yes = z.any(0),z.all(0)
    old_miss = g&~any_yes
    old_extra = ~g&all_yes
    near = proximity(any_yes)
    near_g = proximity(g)
    mixed = any_yes&~all_yes
    masks = (old_miss,g&mixed,g&all_yes,old_extra,~g&mixed,valid&~g&~any_yes)
    support = np.array([m.sum() for m in masks],np.int64)
    require(support.sum()==valid.sum() and support[:3].sum()==g.sum(),"Incomplete partition")
    records = {}
    for k,a in maps.items():
        require(a.shape==y.shape and a.dtype==np.uint8 and a.max()<len(LABELS),"Unexpected class map")
        p = (a==j)&valid
        votes = [int((p&m).sum()) for m in masks]
        recovered = bins(p&old_miss,near)
        cleared = bins(~p&old_extra,near_g)
        records[k] = np.array([*votes,*recovered,*cleared,0 if g.any() else int(p.sum())],np.int64)
    return support,records


def metrics(s,v,ref,prior):
    hit,shared,keep,retain,partial,new = v[:6].tolist()
    recovered,cleared = v[6:10].tolist(),v[10:14].tolist()
    tp,fp,fn = hit+shared+keep,retain+partial+new,int(s[:3].sum())-(hit+shared+keep)
    require(np.all(v[:6]<=s) and np.all(v>=0) and sum(recovered)==hit and sum(cleared)==s[3]-retain
            and all(a<=b for a,b in zip(recovered,prior["fn"],strict=True))
            and all(a<=b for a,b in zip(cleared,prior["fp"],strict=True))
            and [tp,fp,fn,int(v[-1])]==[ref[k] for k in ("tp","fp","fn","empty_fp")],
            "Frozen score mismatch")
    return dict(tp=tp,fp=fp,fn=fn,iou=tp/(tp+fp+fn),recovered=recovered,cleared=cleared,
                lost=int(s[2])-keep,new_fp=new,disputed_fn=int(s[1])-shared,disputed_fp=partial)


def score(study):
    counts = parse(old.OUT/"audit.json")["rows"]
    fixed = parse(old.palette.source.OUT/"audit.json")["rows"]
    model,h = STUDIES[study]
    refs = {old.ANCHOR:fixed[old.ANCHOR]}
    read = None
    if model:
        read = checked(model,model.build,model.STEPS,h)[0]
        report = parse(model.OUT/"audit.json")
        require(report["val"]==SAT_SHA and report["labels"]==list(LABELS),"Changed validation")
        refs.update({k:report["rows"][k] for k in model.ARMS})
    grouped,base = old.panel()

    def one(tile):
        guard(OUT)
        guard(OUT/study)
        x,y,labels = base(tile)
        maps = {old.ANCHOR:x[2]}
        if read:
            maps.update(read(tile))
        return {j:partitions(x,y,j,maps) for j in labels}

    data = defaultdict(list)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,batch in enumerate(pool.map(one,grouped),1):
            for j,results in batch.items():
                data[j].append(results)
            if i%100==0:
                print("Counted",i,flush=True)
    result = {}
    for j,l in enumerate(LABELS[1:],1):
        sizes,preds = zip(*data[j])
        s = np.stack(sizes).sum(0)
        prior = counts[l]
        require(len(sizes)==100 and sum(t[:3].sum()==0 for t in sizes)==20
                and s[:3].sum()==prior["gold"] and s[0]==sum(prior["fn"]) and s[3]==sum(prior["fp"]),
                "Wrong support")
        rows = {k:metrics(s,np.stack([r[k] for r in preds]).sum(0),ref["counts"][l],prior)
                for k,ref in refs.items()}
        control = rows[old.ANCHOR]
        require(not any([*control["recovered"],*control["cleared"],control["lost"],control["new_fp"]]),
                "Reference is not a member of the panel")
        result[l] = dict(support=s.tolist(),rows=rows)
    for k,v in refs.items():
        seven = sum(result[l]["rows"][k]["iou"] for l in LABELS[1:8])/7
        require(abs(seven-v["seven"][0])<1e-12,"Different seven-class score")
    return result


def main(study,action):
    require(__debug__ and not torch.cuda.is_available(),"CPU only")
    torch.set_num_threads(2)
    root = OUT/study
    root.mkdir(parents=True,exist_ok=True)
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        path,audit = root/"plan.json",root/"audit.json"
        cfg = plan(study)
        if action=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Changed plan")
        print("Plan",checksum(path),flush=True)
        if action=="prepare":
            return
        report = dict(plan=checksum(path),rows=score(study),**cfg)
        if action=="score" and not audit.exists():
            write(audit,report)
        require(parse(audit)==report and plan(study)==cfg,"Replay mismatch")
        if action=="check":
            write(root/"checked.json",dict(plan=checksum(path),sha=checksum(audit)))
        print(action,checksum(audit),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("study",choices=STUDIES)
    cli.add_argument("action",choices=("prepare","score","check"))
    args = cli.parse_args()
    main(args.study,args.action)
