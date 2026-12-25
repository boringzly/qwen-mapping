"""Run one fixed, paired 4B + SAM 2.1 pilot. All images and individual predictions stay private."""
from collections import Counter, defaultdict
import base64
import json
from io import BytesIO
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from qwen_rs.diagnostics import edge_counts, scores
from scripts.extension_eval import LABELS
from scripts.extension_scores import FIELDS, paired_masks
from scripts.night import atomic, checksum, parse, require
from scripts.night_analysis import paired_iou
from scripts.overnight import FOCUS
from scripts.sam_prior import ROOT, PANEL, PARTS, SIZE, WEIGHT, load, prior_path, stream
from scripts.sam_refine import FrozenSam, HASHES, MODES, REVISION, refine

PROTOCOL = dict(panel=PANEL,parent=WEIGHT,revision=REVISION,sam=HASHES,
                implementation=checksum(Path(__file__).with_name("sam_refine.py")))
EXAMPLES = {*range(0,200,20),200,360,456}
LABEL = LABELS["satellite"]


def url(a):
    out = BytesIO()
    Image.fromarray(a).save(out,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(out.getvalue()).decode("ascii")


def evaluate(masks,target,seg):
    valid = target>=0
    gold = target>0
    stats = {}
    for name,pred in masks.items():
        mask = torch.from_numpy(pred) & valid
        out = dict(tp=int((mask&gold).sum()),fp=int((mask&~gold).sum()),fn=int((~mask&gold).sum()))
        if seg:
            out.update(edge_counts(mask,gold,valid))
        stats[name] = out
    return stats


def infer(i,sample,model):
    z,route = load(i,sample)
    images = [x.permute(1,2,0).contiguous().numpy() for x in sample["native"]]
    if route==sample["task"]:
        masks,stats = refine(z,images,model)
    else:
        masks,stats = {k:np.zeros_like(z,dtype=bool) for k in MODES},{}
    # Only now score against truth. Nothing above receives foreground or valid pixels.
    seg = sample["task"]=="segment"
    target = sample["target"][0,0]
    metrics = evaluate(masks,target,seg)
    if i in EXAMPLES:
        case = dict(prompt=sample["prompt"],images=[url(x) for x in images],
                    truth=url((target>0).numpy()),valid=url((target>=0).numpy()),
                    masks={k:url(v & (target>=0).numpy()) for k,v in masks.items()})
        atomic(ROOT/"cases"/f"{i}.json",json.dumps(case,ensure_ascii=False))
    return dict(index=i,prior=checksum(prior_path(i)),route_ok=route==sample["task"],
                pixels=int((target>=0).sum()),positive=int((target>0).sum()),stats=stats,
                source=sample["source"] if seg else None,metrics=metrics)


def ratio(c):
    t,f,n = [c[k] for k in ("tp","fp","fn")]
    return t/max(1,t+f+n)


def summarize(rows, *, modes=MODES, protocol=PROTOCOL):
    require([r["index"] for r in rows]==list(range(SIZE)),"Missing or reordered rows")
    seg,cd = rows[:200],rows[200:]
    require(all(r["source"] for r in seg) and all(r["source"] is None for r in cd),"Wrong task")
    small = [r for r in cd if r["positive"]]
    empty = [r for r in cd if not r["positive"]]
    require(len(small)==224 and len(empty)==160 and all(r["positive"]*100<=r["pixels"] for r in small)
            and sum(r["positive"]*1000<=r["pixels"] for r in small)==96, "Wrong change strata")
    for r in rows:
        require(set(r["metrics"])==set(modes) and all(c["tp"]+c["fn"]==r["positive"]
                and r["positive"]+c["fp"]<=r["pixels"] for c in r["metrics"].values()), "Truth mismatch")
    groups = {m:defaultdict(dict) for m in modes}
    names = Counter()
    for r in seg:
        cls,g = r["source"].split("@",1)
        label = LABEL[int(cls)-1]
        names[label] += 1
        for m,c in r["metrics"].items():
            groups[m][g].setdefault(label,Counter()).update(c)
    require(names==dict.fromkeys(LABEL,20),"Satellite balance changed")
    result = {}
    for m in modes:
        classes = {}
        for label in LABEL:
            vals = Counter()
            for group in groups[m].values():
                if label in group:
                    vals.update(group[label])
            classes[label] = dict(iou=ratio(vals),edge=scores(vals)["boundary_f1"])
        for group in groups[m].values():
            for key,c in group.items():
                group[key] = [c[k] for k in FIELDS]
        masks = [r["metrics"][m] for r in small]
        fp = [r["metrics"][m]["fp"] for r in empty]
        totals = Counter()
        for c in masks:
            totals.update(c)
        recovered = [c for c,r in zip(masks,small) if c["tp"] and not r["metrics"]["base"]["tp"]]
        result[m] = dict(classes=classes,macro=sum(classes[k]["iou"] for k in FOCUS)/7,
                         edge=sum(classes[k]["edge"] for k in FOCUS)/7,ten=sum(v["iou"] for v in classes.values())/10,
                         small=ratio(totals),miss=sum(not c["tp"] for c in masks),
                         small10=sum(ratio(c)>=.1 for c in masks),small50=sum(ratio(c)>=.5 for c in masks),
                         recovered=len(recovered),recovered10=sum(ratio(c)>=.1 for c in recovered),
                         lost=sum(not c["tp"] and bool(r["metrics"]["base"]["tp"]) for c,r in zip(masks,small)),
                         empty=sum(v>0 for v in fp),empty_fp=sum(fp),small_fp=totals["fp"],
                         empty_medium=sum(v*1000>=r["pixels"] for v,r in zip(fp,empty)),
                         empty_large=sum(v*100>=r["pixels"] for v,r in zip(fp,empty)))
    effects = paired_masks(groups,FOCUS,names=modes,contrasts=[("base",m) for m in modes[1:]])
    tp,fp,fn = np.array([[[r["metrics"][m][k] for k in ("tp","fp","fn")] for m in modes]
                         for r in small]).transpose(2,0,1)
    delta = paired_iou(tp,tp+fp+fn)
    for j,m in enumerate(modes[1:],1):
        effects[m+" − base"]["small"] = [float(x[j]) for x in delta]
    stats = {}
    for name,subset in (("segment",seg),("change",cd)):
        count = Counter()
        for r in subset:
            count.update(r["stats"])
        stats[name] = dict(count)
    return dict(rows=result,effects=effects,stats=stats,protocol=protocol,routed=sum(r["route_ok"] for r in rows),
                groups=len(groups["base"]))


def wait_for(path):
    deadline = time.monotonic()+7200
    while not path.is_file():
        require(time.monotonic()<deadline,"4B prior timed out")
        time.sleep(4)


def main():
    require(not (ROOT/"summary.json").exists(),"Panel already scored")
    (ROOT/"cases").mkdir(exist_ok=True)
    plan = ROOT/"protocol.json"
    if not plan.exists():
        atomic(plan,json.dumps(PROTOCOL))
    require(parse(plan)==PROTOCOL,"Method changed")
    net = FrozenSam()
    rows = []
    for i,sample in stream():
        path = ROOT/"cases"/f"{i}.counts.json"
        wait_for(prior_path(i))
        if not path.exists():
            atomic(path,json.dumps(infer(i,sample,net)))
        record = parse(path)
        require(record["index"]==i and record["prior"]==checksum(prior_path(i)),"Prior changed")
        rows.append(record)
        if i==0 or (i+1)%20==0:
            print("SAM completed",i+1,flush=True)
    for part in range(PARTS):
        marker = ROOT/"priors"/f"part{part}.json"
        wait_for(marker)
        require(parse(marker)=={str(i):rows[i]["prior"] for i in range(part,SIZE,PARTS)},"Shard mismatch")
    data = summarize(rows)
    out = ROOT/"private-sam.json"
    atomic(out,json.dumps([parse(ROOT/"cases"/f"{i}.json") for i in sorted(EXAMPLES)],ensure_ascii=False))
    data["gallery"] = checksum(out)
    atomic(ROOT/"summary.json",json.dumps(data,allow_nan=False,ensure_ascii=False))
    print("Verified",len(rows),len(EXAMPLES),flush=True)


if __name__=="__main__":
    main()
