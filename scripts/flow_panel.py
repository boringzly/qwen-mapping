"""Diagnose change-mask expansion within a frozen Qwen forward pass, without a GPU."""
from pathlib import Path
import random
import sys

import numpy as np
import torch

from qwen_rs.data import Instructions, model_inputs
from qwen_rs.decoder_probe import row_digest
from qwen_rs.model import decode
from qwen_rs.runtime import open_checkpoint
from scripts import query
from scripts.map_data import CD, CD_SHA, N, ROOT, write
from scripts.night import check_val, checksum, parse, read, require
from scripts.night_analysis import paired_iou
from scripts.sam_prior import PANEL, signature, stream

DEST = ROOT/"flow-panel"
ARM = query.ROOT/"transport"
WEIGHT = "b5356f3158ace1d95f8d454b8754be2de6437f70fb0a5de79241b6dcc50b9780"
MODES = ("final", "prior", "preflow", "limited")
PARTS = 6
SIZE = 544


def protocol():
    require(all((query.ROOT/f"transport.{s}.done").is_file()
                for s in ("train", "segment", "change", "legacy")), "Pending validation")
    require(parse(query.ROOT/"ready.json")==query.expected() and
            query.verified("transport")==parse(ARM/"checked.json") and
            parse(ARM/"checked.json")["sha256"]==WEIGHT, "Wrong model")
    check_val(CD, CD_SHA)
    folder = ARM/"change"
    info = parse(folder/"checked.json")
    require(info==dict(manifest=CD_SHA, result=checksum(folder/"result.json")), "Wrong evaluation")
    return dict(weight=WEIGHT, panel=PANEL, val=CD_SHA, review=checksum(folder/"review.jsonl"),
                parts=PARTS, modes=list(MODES), seed=1225, residual=.5,
                code={k:checksum(Path(k)) for k in ("scripts/flow_panel.py", "qwen_rs/model.py",
                                                    "qwen_rs/query.py", "qwen_rs/data.py")})


def select(ds):
    # Prespecified validation strata only. No ranking by model outputs or errors.
    lookup = {r["id"]:i for i,(r,*_) in enumerate(ds.items)}
    reviewed = list(read(ARM/"change/review.jsonl"))
    report = parse(ARM/"change/result.json")
    require(len(lookup)==len(ds)==len(reviewed)==N and sorted(lookup)==[r["id"] for r in reviewed]
            and row_digest(reviewed)==report["decoder_probe"]["change_sha"], "Review changed")
    indices = [lookup[s["id"]] for i,s in stream() if i>=200]
    larger = sorted(lookup[r["id"]] for r in reviewed if 100*r["positive"]>r["pixels"])
    require(len(indices)==384 and len(larger)==5681, "Different panel")
    indices.extend(random.Random(1225).sample(larger, 160))
    require(len(set(indices))==SIZE, "Duplicate cases")
    ref = {lookup[r["id"]]:r for r in reviewed}
    cases = []
    for j,i in enumerate(indices):
        r = ref[i]
        p,n = r["positive"],r["pixels"]
        require((p==0 if j<160 else 0<1000*p<=n if j<256 else 100*p<=n<1000*p if j<384 else 100*p>n)
                and r["tp"]+r["fn"]==p and r["routed"], "Wrong stratum")
        cases.append(dict(index=i,p=p,n=n,gpu=[r["tp"],r["fp"]]))
    return cases


def masks(pred, saved, size):
    if pred["task"]!="change":
        return {m:np.zeros(size[::-1],dtype=bool) for m in MODES}
    z = saved["preflow"]
    post = pred["output"]
    require(torch.equal(saved["final"],post), "Flow is not the last stage")
    logits = dict(final=post, prior=saved["prior"], preflow=z, limited=z+(post-z).clamp(-.5,.5))
    require(all(v.shape==post.shape and torch.isfinite(v).all() for v in logits.values()), "Invalid logits")
    return {k:decode(dict(task="change",output=v),size).cpu().numpy() for k,v in logits.items()}


@torch.inference_mode()
def run(part, ds, cases, digest):
    require(0<=part<PARTS, "Unknown shard")
    marker = DEST/f"worker{part}.json"
    if marker.is_file():
        return
    net,meta = open_checkpoint(ARM/"final",torch.device("cpu"))
    require(meta["size"]==768 and meta["nir_mode"]=="rgb" and not meta["smoke"] and
            net.spectral is None and net.mask_flow is not None, "Unexpected architecture")
    saved = {}
    def capture_prior(_module, inputs, _output):
        saved["prior"] = inputs[4]
    def capture_flow(_module, inputs, output):
        saved.update(preflow=inputs[-1],final=output)
    net.query_decoder.register_forward_hook(capture_prior)
    net.mask_flow.register_forward_hook(capture_flow)
    hashes = {}
    for j in range(part,SIZE,PARTS):
        require(not (ROOT/"stop").exists() and not (DEST/"stop").exists(), "Pause requested")
        case = cases[j]
        s = ds[case["index"]]
        path = DEST/f"{j:04}.json"
        if not path.exists():
            saved.clear()
            pred = net(prompt=s["prompt"],**model_inputs(s,net.device))
            variants = masks(pred,saved,s["size"])
            # Nothing before this point uses the target to generate a prediction.
            y = s["target"][0,0].numpy()
            require(s["task"]=="change" and (y>0).sum()==case["p"] and (y>=0).sum()==case["n"],
                    "Target mismatch")
            counts = {k:[int((m & (y>0)).sum()),int((m & (y==0)).sum())] for k,m in variants.items()}
            write(path,dict(key=signature(s),plan=digest,j=j,routed=pred["task"]=="change",counts=counts))
        r = parse(path)
        require(r["key"]==signature(s) and r["plan"]==digest and r["j"]==j, "Changed case")
        hashes[str(j)] = checksum(path)
        if len(hashes)==1 or len(hashes)%10==0:
            print("Verified",part,len(hashes),flush=True)
    write(marker,hashes)


def summarize(cases, records):
    p,n = np.array([[c["p"],c["n"]] for c in cases],dtype=np.int64).T
    t,f = np.array([[r["counts"][k] for k in MODES] for r in records],dtype=np.int64).transpose(2,0,1)
    require(np.all((0<=t)&(t<=p[:,None])&(0<=f)&(f<=(n-p)[:,None])), "Invalid counts")
    result = {}
    for group,sel in (("empty",p==0), ("tiny",(p>0)&(1000*p<=n)),
                      ("small",(p>0)&(100*p<=n)), ("larger",100*p>n)):
        a,b = t[sel], f[sel]
        union = p[sel,None]+b
        rows = {}
        ci = paired_iou(a,union) if group!="empty" else None
        for j,mode in enumerate(MODES):
            u,v = a[:,j],b[:,j]
            out = dict(n=len(u),tp=int(u.sum()),fp=int(v.sum()),responses=int(((u+v)>0).sum()))
            if ci is not None:
                new = (u>0)&(a[:,0]==0)
                out.update(iou=float(u.sum()/union[:,j].sum()), delta=[float(q[j]) for q in ci],
                           missed=int((u==0).sum()), lost=int(((u==0)&(a[:,0]>0)).sum()),
                           gained=int(new.sum()), usable=int((new&(10*u>=union[:,j])).sum()),
                           reached=int((10*u>=union[:,j]).sum()))
            else:
                out.update(medium=int((1000*v>=n[sel]).sum()),large=int((100*v>=n[sel]).sum()))
            rows[mode] = out
        result[group] = rows
    return result


def publish(ds, cases, digest):
    require(select(ds)==cases, "Changed selection")
    records = [None]*SIZE
    for part in range(PARTS):
        hashes = parse(DEST/f"worker{part}.json")
        require(set(hashes)=={str(i) for i in range(part,SIZE,PARTS)}, "Incomplete shard")
        for k,h in hashes.items():
            j = int(k)
            path = DEST/f"{j:04}.json"
            r = parse(path)
            require(checksum(path)==h and r["plan"]==digest and r["j"]==j and
                    r["key"]==signature(ds[cases[j]["index"]]) and set(r["counts"])==set(MODES),
                    "Changed record")
            records[j] = r
    exact = sum(r["counts"]["final"]==c["gpu"] for c,r in zip(cases,records,strict=True))
    report = dict(weight=WEIGHT, plan=digest, n=SIZE, gpu_exact_counts=exact,
                  routed=sum(r["routed"] for r in records), results=summarize(cases,records))
    write(DEST/"summary.json",report)
    print("Checked",SIZE,"pairs. Matching GPU counts",exact,flush=True)


def main(task):
    torch.set_num_threads(2)
    require(not torch.cuda.is_available(), "CPU-only study")
    ds = Instructions(CD,"val",768,True)
    plan = DEST/"plan.json"
    spec = protocol()
    if task=="prepare" and not plan.exists():
        DEST.mkdir(exist_ok=True)
        write(plan,dict(spec=spec,cases=select(ds)))
    config = parse(plan)
    require(config["spec"]==spec and len(config["cases"])==SIZE, "Changed plan")
    if task=="prepare":
        print("Ready",SIZE,checksum(plan),flush=True)
    elif task=="publish":
        publish(ds,config["cases"],checksum(plan))
    else:
        run(int(task),ds,config["cases"],checksum(plan))


if __name__=="__main__":
    main(sys.argv[1])
