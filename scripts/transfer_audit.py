"""Verify one finished 4B transfer against its matched decoder, exporting only aggregates."""
import argparse
import fcntl
import numpy as np
import torch

from scripts import map_joint, scale, rescue
from scripts.extension_eval import LABELS, PHASES
from scripts.extension_scores import masks, paired_masks
from scripts.map_data import ROOT, CD_SHA, SAT_SHA, DIGEST, training, validation, write
from scripts.map_specialist import score_change
from scripts.night import require, parse, checksum
from scripts.night_analysis import paired_iou
from scripts.overnight import FOCUS
from scripts.scale_change_audit import counts_by_id, breakdown, transitions, detection
from scripts.weekend_report import read_phase


OUT = ROOT/"transfer-audit"
PLAN = "cac6deeb1c9cfdca8ccf7cc22ef8115c5789957099ad2318154724ffbdf0a367"
SEG = "bcc3008a95b2cc88d61ed3dc7ba9fc8bd478b24bd42aa0f81b0228a525eec63b"
CHANGE = "a53b838f1889bbf48ebc6058ca294812a77e4f1fc3d6151c63b9f3beeb721001"
VIEWS = ("satellite","satellite_alt")


def segmentation(folder,job,groups,truth):
    path = folder/"scores"/job
    report = dict(results={k:checksum(path/(k+".json")) for k in PHASES})
    for variant in (*VIEWS,"broad","aerial","aerial_alt"):
        raw = parse(path/(variant+".json"))
        family = variant.split("_")[0]
        s,regions,gold = masks(raw,LABELS[family])
        require(gold==truth.setdefault(family,gold),"Changed class, group or target")
        m = raw["metrics"]["segment/default"]
        part = report[variant] = dict(n=s["n"],routed=s["routed"],macro=s["macro"],edge=s["edge"],
            empty_fp=m["empty_fp"],empty_area=s["empty_area"],empty_errors=m["empty_errors"],
            route=raw["true_by_predicted"]["segment"],
            by_class={k:[x["iou"],x["edge"],x["routed"],x["n"]] for k,x in s["classes"].items()})
        if variant in VIEWS:
            require(len(regions)==79 and raw["manifest"]==SAT_SHA and s["n"]==1000,"Wrong satellite set")
            groups[variant][job] = regions
            part["seven"] = [float(np.mean([s["classes"][k][f] for k in FOCUS])) for f in ("iou","edge")]
    return report


def change(v):
    stats = score_change(v)
    t,f,g,p,n = v.T
    small = (p>0)&(p*100<=n)
    tiny = small&(p*1000<=n)
    masks_ = dict(tiny=tiny,mid=small&~tiny,small=small,large=p*100>n)
    areas = {k:breakdown(v[sel,:3]) for k,sel in masks_.items()}
    stats.update(areas=areas,blank=int(((t+f==0)&small).sum()),disjoint=int(((t==0)&(f>0)&small).sum()),
                 passed=stats["small_miss"]<875 and all(stats[k]<=b for k,b in
                                                        zip(rescue.LIMITS,rescue.BASELINE,strict=True)))
    require(stats["small_miss"]==stats["blank"]+stats["disjoint"]==areas["small"]["miss"] and
            stats["fp"]==stats["empty_fp"]+stats["small_fp"]+areas["large"]["fp"],"Change split drift")
    return stats


def paired_change(ref,v):
    require(ref.shape==v.shape==(22248,5) and np.array_equal(ref[:,3:],v[:,3:]),"Different change cases")
    p,n = ref[:,3:].T
    small = (p>0)&(p*100<=n)
    empty = p==0
    pair = np.stack((ref[:,:3],v[:,:3]),1)
    results = dict(transition=transitions(pair[small,0],pair[small,1]))
    for k,sel in (("all",np.ones(len(v),bool)),("small",small),("large",p*100>n)):
        x = pair[sel]
        results[k] = [float(z[1]) for z in paired_iou(x[:,:,0],x.sum(2))]
    old,new = pair[empty,:,1].T
    results["empty"] = dict(added=int(((old==0)&(new>0)).sum()),removed=int(((old>0)&(new==0)).sum()),
                            kept=int(((old>0)&(new>0)).sum()))
    a,b = score_change(ref),score_change(v)
    results["fp_delta"] = {k:b[k]-a[k] for k in rescue.LIMITS}
    results["fp_no_increase"] = all(u<=0 for u in results["fp_delta"].values())
    tr = results["transition"]
    require(b["small_miss"]==a["small_miss"]+tr["loss"][0]-tr["gain"][0] and
            results["empty"]["added"]-results["empty"]["removed"]==results["fp_delta"]["any_empty"],
            "Change transitions disagree")
    return results


def verify(job):
    require(not torch.cuda.is_available() and job in map_joint.JOBS, "Expected known job and CPU")
    base,mode,weight,vision_lr = map_joint.JOBS[job]
    names = (base,job)
    scale.validate()
    require(checksum(map_joint.ROOT/"ready.json")==PLAN and
            parse(map_joint.ROOT/"ready.json")==map_joint.expected(),"Different training schedule")
    seg,cd = ROOT/"scale-segment-full.json",ROOT/"scale-change-full.json"
    require(checksum(seg)==SEG and checksum(cd)==CHANGE,"Changed baseline reports")
    segmentation_ref = parse(seg)["rows"][base]
    change_ref = parse(cd)["rows"][base]
    validation("land",training("land"))
    _,val = validation("change",training("change"))
    ids = [r["id"] for r in val]
    require(len(set(ids))==22248,"Incomplete change evaluation")
    live = parse(ROOT/"progress.json")
    require(live["train"]==DIGEST and live["settings"][job]==list(map_joint.JOBS[job]),"Incorrect live plan")
    groups = {v:{} for v in VIEWS}
    truth,rows,arrays = {},{},{}
    for k in names:
        study = scale if k==base else map_joint
        root = study.ROOT
        folder = root/k
        ref = live["joint"][k]
        require(all((root/f"{k}.{phase}.done").is_file() for phase in ("train","segment","change","legacy"))
                and ref["state"]=="complete" and ref["step"]==ref["total"]==scale.STEPS,
                "Wait for all three validations and live verification")
        rec = parse(folder/"checked.json")
        sha = checksum(folder/"final/rs.safetensors")
        require(rec==study.verified(k) and sha==ref["sha256"]==rec["sha256"],"Different checkpoint")
        verified = {phase:read_phase(k,phase,sha,root=root) for phase in ("segment","change","legacy")}
        out = segmentation(root,k,groups,truth)
        out["weights"] = sha
        require(abs(out["satellite"]["seven"][0]-ref["seven"][0])<1e-12 and
                abs(out["satellite"]["seven"][1]-ref["seven"][1])<1e-12,"Segmentation score mismatch")
        if k==base:
            require(out==segmentation_ref,"Frozen segmentation no longer matches")
        cases = counts_by_id(folder)
        require(cases.keys()==set(ids),"Changed validation keys")
        a = arrays[k] = np.asarray([cases[i] for i in ids],np.int64)
        require(np.array_equal(a[:,4],[np.prod(r["size"]) for r in val]),"Changed evaluation dimensions")
        ch = change(a)
        detector = detection(folder,verified["legacy"]["det"])
        require(all(ref[f]==ch[f] for f in ("cd","small","small_miss","tiny_miss",*rescue.LIMITS)) and
                ref["strict"]==ch["passed"] and ref["det"]==detector["f1"] and
                all(verified["change"][f]==ch[f] for f in ("cd","small","small_miss","tiny_miss")),
                "Different live or raw score")
        out.update(change=ch,detector=detector,sha=checksum(folder/"change/result.json"),
                   legacy=checksum(folder/"legacy/result.json"),records=checksum(folder/"change/review.jsonl"))
        if k==base:
            require(all(out[f]==change_ref[f] for f in ("sha","legacy","detector")) and
                    ch["areas"]==change_ref["areas"] and
                    all(ch[f]==change_ref["recovery"][f] for f in score_change(a)),"Changed reference")
        rows[k] = out
    effects = {v:paired_masks(g,FOCUS,names=names,contrasts=[names])[job+" − "+base]
               for v,g in groups.items()}
    require(effects["satellite"]==live["focus"][job+" − "+base],"Different paired satellite scores")
    effects["change"] = paired_change(arrays[base],arrays[job])
    effects["detector"] = 100*(rows[job]["detector"]["f1"]-rows[base]["detector"]["f1"])
    return dict(job=job,base=base,teacher=mode,weight=weight,vision_lr=vision_lr,
                plan=PLAN,train=DIGEST,steps=scale.STEPS,sat=SAT_SHA,cd=CD_SHA,groups=79,labels=list(FOCUS),
                ref_seg=SEG,ref_change=CHANGE,rows=rows,effects=effects)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names",nargs="+",choices=tuple(map_joint.JOBS))
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"audit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for job in args.names:
            dest = OUT/(job+".json")
            data = verify(job)
            if not args.check and not dest.exists():
                write(dest,data)
            require(parse(dest)==data,"Result replay differs")
            print("Verified",job,checksum(dest),flush=True)


if __name__=="__main__":
    main()
