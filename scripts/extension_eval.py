"""One loaded RGB model per arm. Same frozen validation prompts, including the prior model."""
from collections import Counter
import json

import torch

from qwen_rs.data import Instructions, model_inputs
from qwen_rs.runtime import open_checkpoint, evaluate
from qwen_rs.model import decode
from scripts.extension_experiment import ROOT, PARENT, DATA, folder, audit, weights, VALID
from scripts.extension_split import CLASSES
from scripts.land_data import CATEGORIES
from scripts.land_gallery import jpeg
from scripts.night import EVAL, read, parse, require, check_val, checksum, atomic
from scripts.nir_eval import Examples, HASHES, measure, validate, checked as old_score
from scripts.nir_experiment import ROOT as NIR
from scripts.review_cases import mask_uri

OLD = ("broad", "reword", "fine")
NEW = ("satellite", "aerial")
PHASES = (*OLD, *NEW, "satellite_alt", "aerial_alt")
LABELS = dict(broad=CATEGORIES, satellite=CATEGORIES, aerial=CLASSES[1:])


def protocol(sha, phase):
    if phase in OLD:
        manifest = HASHES["val"] if phase=="fine" else VALID
    else:
        manifest = audit()["validation"][phase.split("_")[0]]
    return dict(split="val", variant=phase, weight=sha, source_weight=sha, threshold=.3,
                side=768, manifest=manifest, nir_index=None)


def verify(report, expected):
    if expected["variant"] in OLD:
        return validate(report, expected)
    require(all(k in report and report[k]==v for k,v in expected.items()), "Protocol mismatch")
    key = expected["variant"].split("_")[0]
    n, empty = (1000,200) if key=="satellite" else (420,85)
    total = report["metrics"]["segment/default"]
    rows = report["by_source"]
    predicted = report["true_by_predicted"]["segment"]
    require(total["n"]==n and total["empty"]==empty and sum(predicted.values())==n and
            total["routed"]==predicted["segment"] and report["distinct_prompts"]==len(LABELS[key]),
            "Partial evaluation")
    for f in ("tp","fp","fn","n","routed","empty","empty_pixels","empty_fp"):
        require(total[f]==sum(r.get(f,0) for r in rows.values()), "Mismatched totals")
    require(len({k.split("@")[1] for k in rows})==(79 if key=="satellite" else 4), "Group drift")
    for i in range(1, len(LABELS[key])+1):
        parts=[v for k,v in rows.items() if k.startswith(f"segment/default/{i}@")]
        require(sum(r["tp"]+r["fn"] for r in parts)>0, "Class missing")
        if key=="satellite":
            require(sum(r["n"] for r in parts)==100 and sum(r["empty"] for r in parts)==20,
                    "Satellite class budget drift")
    return {k:(r["n"],r["tp"]+r["fn"],r["empty"],r.get("empty_pixels",0)) for k,r in rows.items()}


def score_new(model, phase, expected, dest, *, probe_masks=False):
    name=phase.split("_")[0]
    root=DATA/name
    check_val(root,expected["manifest"])
    ds=Instructions(root,"val",768,True)
    require(model.spectral is None and not ds.nir_files,"RGB only")
    order={g:i for i,g in enumerate(sorted({r["group"] for r,*_ in ds.items}))}
    obs=Examples(ds,LABELS[name],"新卫星" if name=="satellite" else "航空") if phase==name else None
    def samples():
        for i,(row,*_) in enumerate(ds.items):
            s=ds[i]
            s["source"]=str(row["foreground"])+"@"+str(order[row["group"]])
            if phase!=name:
                s["prompt"]=f'把属于{row["query"]}的像素标出来。'
            yield s
    report=evaluate(model,samples(),torch.device("cuda"),.3,diagnostics=True,segment_observer=obs,
                    probe_masks=probe_masks)
    report.update(**expected)
    verify(report,expected)
    if obs:
        obs.save(dest/("private-"+phase+".json"),report)
    return report


def choose_change(rows):
    """First examples by sorted sample ID in each ground-truth area stratum."""
    selected=[]
    counts=Counter()
    for i,r in enumerate(rows):
        p,area=r["positive"], r["pixels"]
        band="空标注" if not p else "极小变化" if p*1000<=area else "小变化" if p*100<=area else "较大变化"
        if counts[band] < (4 if band in ("极小变化","小变化") else 2):
            counts[band]+=1
            selected.append((i,band+" "+str(counts[band])))
    require(len(selected)==12,"Incomplete area selection")
    return selected


@torch.no_grad()
def change_examples(model,sha,dest):
    root,manifest,n=EVAL["change"]
    check_val(root,manifest)
    ds=Instructions(root,"val",768,True)
    rows=list(read(PARENT/"change/review.jsonl"))
    positions={s["id"]:i for i,(s,*_) in enumerate(ds.items)}
    require(len(positions)==len(ds)==len(rows)==n and sorted(positions)==[r["id"] for r in rows],
            "Change validation IDs changed")
    items=[]
    model.eval()
    for i,name in choose_change(rows):
        s=ds[positions[rows[i]["id"]]]
        target=s["target"][0,0]
        require(int((target>0).sum())==rows[i]["positive"],"Positive area changed")
        pred=model(prompt=s["prompt"],**model_inputs(s,torch.device("cuda")))
        require(pred["task"]=="change","Wrong route on selected change example")
        mask=decode(pred,s["size"]).cpu() & (target>=0)
        counts=[int((mask & (target>0)).sum()),int((mask & (target==0)).sum()),int((~mask & (target>0)).sum())]
        items.append(dict(name="变化 · "+name,prompt=s["prompt"],size=s["size"],task="change",
                          earlier=jpeg(s["native"][0]),image=jpeg(s["native"][1]),truth=mask_uri((target>0).numpy()*255),
                          prediction=mask_uri(mask.numpy()*255),counts=counts))
    path=dest/"private-change.json"
    atomic(path,json.dumps(dict(weight=sha,manifest=manifest,items=items),ensure_ascii=False))
    atomic(dest/"change.checked.json",json.dumps(dict(result=checksum(path))))


def checked(name,phase,sha):
    if name=="prior" and phase in OLD:
        return old_score("rgb",phase)
    path=ROOT/"scores"/name/(phase+".json")
    require(parse(path.with_suffix(".checked.json"))==dict(result=checksum(path)), "Unchecked result")
    report=parse(path)
    return report, verify(report,protocol(sha,phase))


def examples(name,phase):
    base=NIR/"scores/rgb" if name=="prior" and phase=="broad" else ROOT/"scores"/name
    return base/("private-"+phase+".json")


def run(name, *, base=None, results_root=ROOT, digest=None, probe_masks=False):
    sha=weights(name) if base is None else digest
    base=folder(name) if base is None else base
    require(checksum(base/"final/rs.safetensors")==sha,"Wrong model for evaluation")
    dest=results_root/"scores"/name
    dest.mkdir(parents=True,exist_ok=True)
    net,meta=open_checkpoint(base/"final",torch.device("cuda"))
    require(not meta["smoke"] and net.spectral is None and meta["size"]==768,"Wrong model")
    truth={}
    for phase in PHASES:
        path=dest/(phase+".json")
        expected=protocol(sha,phase)
        if not (name=="prior" and phase in OLD):
            if not path.exists():
                fn=measure if phase in OLD else score_new
                opt = {"probe_masks":True} if probe_masks and phase=="satellite" else {}
                report=fn(net,phase,expected,dest,**opt)
                atomic(path,json.dumps(report,ensure_ascii=False))
            report=parse(path)
            verify(report,expected)
            atomic(path.with_suffix(".checked.json"),json.dumps(dict(result=checksum(path))))
        if results_root==ROOT:
            report,gold=checked(name,phase,sha)
        else:
            report=parse(path)
            gold=verify(report,expected)
        label="broad" if phase=="reword" else phase.split("_")[0]
        require(truth.setdefault(label,gold)==gold,"Reworded ground truth mismatch")
        if phase in LABELS:
            file=examples(name,phase) if results_root==ROOT else dest/("private-"+phase+".json")
            require(checksum(file)==report["example_digest"],"Gallery changed")
        print(name,phase,report["metrics"],flush=True)
    change_examples(net,sha,dest)
    print(name,"segment complete",flush=True)
