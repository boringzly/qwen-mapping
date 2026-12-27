"""Native RGB-only inference, private packed predictions, paired change verification."""
import fcntl
import sys

import numpy as np
import torch
from torch.nn import functional as F

from qwen_rs.temporal_selection import decisions
from scripts import temporal_balance as study, transfer_audit as trial
from scripts.map_data import CD_SHA, DIGEST, ROOT, key, rgb, target, training, validation, write
from scripts.night import parse, checksum, require
from scripts.scale_change_audit import counts_by_id

OUT = study.OUT
MODELS = ("joint", *study.ARMS)


@torch.inference_mode()
def predict(nets, images, z, vision):
    require(tuple(nets) == MODELS and len(images) == 1 and
            all(not m.training for m in nets.values()), "Require frozen models")
    args = study.parent.inputs(images,z,vision)["joint"]
    preds = {}
    for k,net in nets.items():
        logits = net(*args)
        require(torch.isfinite(logits).all(), "Non-finite prediction")
        native = F.interpolate(logits,images.shape[2:4],mode="bilinear",align_corners=False)
        preds[k] = (native[0,0] >= 0).numpy()
    return preds


def packed(preds):
    require(tuple(preds) == MODELS and all(p.dtype == np.bool_ and p.ndim == 2
            for p in preds.values()), "Expected five binary masks")
    return np.packbits(np.stack(list(preds.values())),axis=2)


def unpack(array, size):
    h,w = size[::-1]
    require(array.shape == (len(MODELS),h,w//8) and array.dtype == np.uint8 and w%8 == 0,
            "Incorrect mask layout")
    return np.unpackbits(array,axis=2).astype(bool)


def worker(part,root,rows,nets,config):
    idx = range(part,len(rows),study.PARTS)
    marker = OUT/f"worker{part}.json"
    logs = {}
    encoders = None
    for n,i in enumerate(idx,1):
        study.guard()
        row = rows[i]
        mask,record = OUT/f"pair-{i:05}.npy",OUT/f"pair-{i:05}.json"
        if not record.exists():
            require(not marker.exists(), "Published worker is incomplete")
            if encoders is None:
                encoders = study.parent.base.cache.aligned.encoder(),study.parent.vision.visual.encoder()
            frames = rgb(root,row)
            with torch.inference_mode():
                z = study.parent.base.cache.encode(encoders[0],frames)
                v = study.parent.vision.encode(encoders[1],frames)
                data = predict(nets,*[torch.from_numpy(x)[None] for x in (np.stack(frames),z,v)])
            tmp = mask.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f,packed(data),allow_pickle=False)
            tmp.replace(mask)
            write(record,dict(config=config,i=i,key=key(row),sha=checksum(mask)))
        require(parse(record) == dict(config=config,i=i,key=key(row),sha=checksum(mask)), "Mask drift")
        logs[record.name] = checksum(record)
        if n == 1 or n % 20 == 0 or n == len(idx):
            write(OUT/f"progress{part}.json",dict(config=config,n=n,total=len(idx)))
            if n == 1 or n % 200 == 0 or n == len(idx):
                print("inferred",part,n,len(idx),flush=True)
    if not marker.exists():
        write(marker,logs)
    require(parse(marker) == logs, "Changed worker outputs")


def counts(root, rows, config):
    arrays = {k:np.empty((len(rows),5),np.int64) for k in MODELS}
    hashes = []
    for part in range(study.PARTS):
        idx = range(part,len(rows),study.PARTS)
        marker = OUT/f"worker{part}.json"
        logs = parse(marker)
        require(len(logs)==len(idx) and parse(OUT/f"progress{part}.json") ==
                dict(config=config,n=len(idx),total=len(idx)), "Wait for all predictions")
        hashes.append(checksum(marker))
        for i in idx:
            if i % 400 < study.PARTS:
                study.guard()
            row = rows[i]
            mask,record = OUT/f"pair-{i:05}.npy",OUT/f"pair-{i:05}.json"
            require(logs[record.name] == checksum(record) and
                    parse(record) == dict(config=config,i=i,key=key(row),sha=checksum(mask)),
                    "Corrupt or reordered prediction")
            preds = unpack(np.load(mask,allow_pickle=False),row["size"])
            y = target(root,row)
            for k,m in zip(MODELS,preds,strict=True):
                arrays[k][i] = study.parent.base.count(m,y)
        print("recounted",part,len(idx),flush=True)
    return arrays,hashes


def routed(q, expert, mode):
    require(q.shape == expert.shape == (22248,5) and np.array_equal(q[:,3:],expert[:,3:]),
            "Mismatched reference")
    use = decisions(q[:,0]+q[:,1],expert[:,0]+expert[:,1],q[:,4])[mode]
    return np.where(use[:,None],expert,q),int(use.sum())


def score(root,rows,cfg):
    audit = study.audit
    gold = audit.read_pairs(rows,{k:audit.SOURCE[k] for k in ("inference","validation")})["joint"]
    values,shards = counts(root,rows,cfg)
    # Compare against the frozen parent on the same devices and disclosed original aggregates.
    require(np.array_equal(gold[:,3:],values["joint"][:,3:]), "Truth changed")
    differing = int((gold!=values["joint"]).any(1).sum())
    source = parse(ROOT/"auto-fusion"/"audit.json")
    job = "q_land"
    require(checksum(trial.OUT/(job+".json")) == source["plan"]["sources"][job]
            and trial.verify(job) == parse(trial.OUT/(job+".json")), "Different 4B")
    cases = counts_by_id(trial.map_joint.ROOT/job)
    q = np.asarray([cases[r["id"]] for r in rows],np.int64)
    old,_ = routed(q,gold,"both_open")
    require(trial.change(old) == source["rows"][job]["change"], "System reference changed")
    results = {}
    for k,v in values.items():
        policy = {}
        for mode in ("both_open","large_open"):
            selected,n = routed(q,v,mode)
            policy[mode] = dict(n=n,change=trial.change(selected),vs_qwen=trial.paired_change(q,selected),
                                vs_system=trial.paired_change(old,selected))
        results[k] = dict(change=trial.change(v),vs_control=trial.paired_change(values["control"],v),
                          vs_parent=trial.paired_change(gold,v),policy=policy)
    return dict(config=cfg,n=len(rows),train=DIGEST,val=CD_SHA,shards=shards,anchor_differences=differing,
                qwen=trial.change(q),reference=trial.change(old),rows=results)


def main(action):
    require(__debug__ and action in ("score","check",*map(str,range(study.PARTS))),"Invalid action")
    torch.set_num_threads(8)
    plan = study.plan()
    require(parse(OUT/"plan.json") == plan, "Changed protocol")
    with (OUT/("eval-"+(action if action.isnumeric() else "audit")+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = training("change")
        root,val = validation("change",rows)
        require(len(val)==len({key(r) for r in val})==len({r["id"] for r in val})==22248 and
                {key(r) for r in val}.isdisjoint(map(key,rows)), "Incorrect panel")
        digest = checksum(OUT/"plan.json")
        nets,binding = study.frozen(rows,digest)
        cfg = dict(plan=digest,inference=binding)
        if action.isnumeric():
            worker(int(action),root,val,nets,cfg)
            return
        result = score(root,val,cfg)
        path = OUT/"audit.json"
        if action == "score" and not path.exists():
            write(path,result)
        require(study.plan()==plan and parse(path)==result, "Replay mismatch")
        print(action,checksum(path),"anchor differences",result["anchor_differences"],flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
