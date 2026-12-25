"""Matched RGB vs RGB + frozen FLUX.2 image features. Offline, CPU only, no pseudo-labels."""
from collections import Counter
import fcntl
import math
from pathlib import Path
import random
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from qwen_rs.change_expert import ChangeDecoder, packed_pair, predict
from qwen_rs.specialist import objective
from scripts import change_encoding as cache
from scripts.map_data import ROOT, CD_SHA, DATA, DIGEST, key, rgb, target, training, validation, write
from scripts.map_specialist import score_change
from scripts.night import checksum, parse, require

OUT = ROOT/"cd-expert"
CACHE = "c2c5170cba7416b5814da74c3f14ba21e1feeca8f6658f00140b69feb57ccb25"
ARMS = ("rgb","rgb_vae")
BATCH,EPOCHS,SEED = 8,8,1225
PARTS,CHUNK = 4,16
TOTAL = EPOCHS*(13200//BATCH)


def guard():
    require(not any((d/"stop").exists() for d in (ROOT,OUT,cache.OUT)), "Paused")
    require(shutil.disk_usage(OUT).free>120*1024**3, "Insufficient disk")


def protocol():
    require(checksum(cache.OUT/"plan.json")==CACHE and parse(cache.OUT/"plan.json")==cache.protocol(),
            "Encoding configuration changed")
    return dict(train=DIGEST,val=CD_SHA,cache=CACHE,seed=SEED,parts=PARTS,chunk=CHUNK,
                threads=cache.THREADS,batch=BATCH,epochs=EPOCHS,steps=TOTAL,crop=512,
                arms=list(ARMS),threshold=.5,params=sum(p.numel() for p in ChangeDecoder().parameters()),
                code={p:checksum(Path(p)) for p in ("scripts/change_expert.py","qwen_rs/change_expert.py",
                    "qwen_rs/specialist.py","scripts/map_specialist.py","scripts/map_data.py")})


def checked_index(rows):
    p = cache.OUT/"index.json"
    sha = checksum(p)
    require(parse(cache.OUT/"checked.json")==dict(plan=CACHE,n=13200,sha=sha), "Unverified feature cache")
    index = parse(p)
    require(len(rows)==len(index)==13200 and set(index)=={key(r) for r in rows}, "Incorrect training keys")
    return index,sha


def crop(frames,z,y,rng):
    h,w = y.shape
    require(h==w and h in (512,1024) and frames.shape==(2,h,w,3) and z.shape==(2,32,h//8,w//8),
            "Mismatched pair")
    i,j = rng.randint(0,(h-512)//8),rng.randint(0,(w-512)//8)
    if h>512 and y.any() and rng.random()<.65:
        a,b = divmod(int(rng.choice(np.flatnonzero(y))),w)
        i = min((h-512)//8,max(0,(a-rng.randint(40,472))//8))
        j = min((w-512)//8,max(0,(b-rng.randint(40,472))//8))
    r,c = slice(i*8,i*8+512),slice(j*8,j*8+512)
    return frames[:,r,c].copy(),z[:,:,i:i+64,j:j+64].copy(),y[r,c].copy()


class Pairs(Dataset):
    def __init__(self,rows,index,epoch):
        require(all(r["split"]=="train" and r["dataset"]=="cd" and r["task"]=="change" for r in rows),
                "Expected training split only")
        self.rows,self.index,self.epoch = rows,index,epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        row = self.rows[i]
        z = cache.load(row,self.index[key(row)])
        return crop(np.stack(rgb(DATA,row)),z,target(DATA,row),random.Random(SEED+1000003*self.epoch+i))


def initialize():
    torch.manual_seed(SEED)
    nets = {k:ChangeDecoder().to(memory_format=torch.channels_last) for k in ARMS}
    nets["rgb_vae"].load_state_dict(nets["rgb"].state_dict())
    opts = {k:torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01) for k,m in nets.items()}
    return nets,opts


def update(nets,opts,batch,step):
    images,z,y = batch
    h = F.avg_pool2d(y.float()[:,None],2)[:,0]
    losses = {}
    for k,net in nets.items():
        opt = opts[k]
        opt.param_groups[0]["lr"] = .001*min(1.,step/200)*(.05+.95*(1+math.cos(math.pi*step/TOTAL))/2)
        opt.zero_grad(set_to_none=True)
        loss = objective(net(packed_pair(images,z if k=="rgb_vae" else None)),h)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses[k] = float(loss.detach())
    return losses


def train(rows):
    index,sha = checked_index(rows)
    cfg = dict(plan=checksum(OUT/"plan.json"),index=sha)
    ckpt = OUT/"epoch.pt"
    require(not (OUT/"inference.json").exists(), "Weights already frozen")
    nets,opts = initialize()
    first = 0
    if ckpt.exists():
        state = torch.load(ckpt,map_location="cpu",weights_only=True)
        first = state["epoch"]
        require(state["config"]==cfg and 1<=first<=EPOCHS, "Checkpoint configuration changed")
        for k in ARMS:
            nets[k].load_state_dict(state["models"][k])
            opts[k].load_state_dict(state["opts"][k])
    for ep in range(first,EPOCHS):
        ds = Pairs(rows,index,ep)
        order = np.random.default_rng(SEED+ep).permutation(len(rows)).tolist()
        batches = DataLoader(ds,sampler=order,batch_size=BATCH,num_workers=3)
        require(len(batches)*EPOCHS==TOTAL, "Unexpected budget")
        for j,batch in enumerate(batches):
            guard()
            step = ep*len(batches)+j+1
            losses = update(nets,opts,batch,step)
            if step==1 or step%50==0 or j+1==len(batches):
                write(OUT/"train.json",dict(**cfg,n=step,total=TOTAL,loss=losses))
                print("train",step,TOTAL,losses,flush=True)
        tmp = OUT/"epoch.tmp"
        torch.save(dict(config=cfg,epoch=ep+1,models={k:v.state_dict() for k,v in nets.items()},
                        opts={k:v.state_dict() for k,v in opts.items()}),tmp)
        tmp.replace(ckpt)
    write(OUT/"inference.json",dict(**cfg,epoch=EPOCHS,weights=checksum(ckpt)))


def frozen(rows):
    _,sha = checked_index(rows)
    ckpt = OUT/"epoch.pt"
    cfg = dict(plan=checksum(OUT/"plan.json"),index=sha)
    marker = OUT/"inference.json"
    require(parse(marker)==dict(**cfg,epoch=EPOCHS,weights=checksum(ckpt)), "Changed frozen weights")
    state = torch.load(ckpt,map_location="cpu",weights_only=True)
    require(state["config"]==cfg and state["epoch"]==EPOCHS, "Premature validation")
    nets = {}
    for k in ARMS:
        net = ChangeDecoder().to(memory_format=torch.channels_last)
        net.load_state_dict(state["models"][k])
        nets[k] = net.eval().requires_grad_(False)
    return nets,checksum(marker)


@torch.inference_mode()
def inference(nets,encoder,frames):
    z = torch.from_numpy(cache.encode(encoder,frames))[None]
    x = torch.from_numpy(np.stack(frames))[None]
    return {k:predict(net,x,z if k=="rgb_vae" else None)[0].numpy() for k,net in nets.items()}


def count(pred,y):
    require(pred.shape==y.shape and pred.dtype==np.bool_, "Wrong prediction geometry")
    p = int(y.sum())
    tp = int((pred & (y>0)).sum())
    return [tp,int(pred.sum())-tp,p-tp,p,int(y.size)]


def validate_chunk(data,idx,rows,digest):
    require(data["inference"]==digest and len(idx)==len(data["records"]), "Changed inference shard")
    for i,r in zip(idx,data["records"],strict=True):
        w,h = rows[i]["size"]
        require(r["i"]==i and r["key"]==key(rows[i]) and set(r["counts"])==set(ARMS), "Pair drift")
        for t,f,g,p,n in r["counts"].values():
            require(t+g==p==r["counts"]["rgb"][3] and n==h*w and 0<=t<=p<=n and 0<=f<=n-p,
                    "Invalid change counts")


def chunks(rows,part):
    require(part in range(PARTS), "Unknown evaluation shard")
    ids = list(range(part,len(rows),PARTS))
    for j in range(0,len(ids),CHUNK):
        yield OUT/f"part{part}-{j:05d}.json", ids[j:j+CHUNK]


def evaluate(nets,digest,root,rows,part):
    require(part in range(PARTS) and all(r["split"]=="val" for r in rows), "Unexpected evaluation split")
    marker = OUT/f"worker{part}.json"
    if marker.exists():
        return
    encoder = None
    hashes = {}
    n = 0
    for path,idx in chunks(rows,part):
        guard()
        if not path.exists():
            if encoder is None:
                encoder = cache.aligned.encoder()
            records = []
            for i in idx:
                guard()
                row = rows[i]
                pred = inference(nets,encoder,rgb(root,row))
                y = target(root,row)
                records.append(dict(i=i,key=key(row),counts={k:count(m,y) for k,m in pred.items()}))
            write(path,dict(inference=digest,records=records))
        validate_chunk(parse(path),idx,rows,digest)
        hashes[path.name] = checksum(path)
        n += len(idx)
        write(OUT/f"progress{part}.json",dict(inference=digest,n=n))
        if n==CHUNK or n%160==0:
            print("validated",part,n,flush=True)
    write(marker,hashes)


def publish(rows,digest):
    records = [None]*len(rows)
    for part in range(PARTS):
        expected = {}
        for path,idx in chunks(rows,part):
            data = parse(path)
            validate_chunk(data,idx,rows,digest)
            expected[path.name] = checksum(path)
            for r in data["records"]:
                records[r["i"]] = r["counts"]
        require(parse(OUT/f"worker{part}.json")==expected, "Worker digest mismatch")
    require(None not in records and len(records)==22248, "Incomplete validation")
    results = {k:score_change([r[k] for r in records]) for k in ARMS}
    write(OUT/"scores.json",dict(train=DIGEST,val=CD_SHA,plan=checksum(OUT/"plan.json"),
          inference=digest,n=len(rows),rows=results,shards=[checksum(OUT/f"worker{p}.json") for p in range(PARTS)]))
    print("Verified",len(records),flush=True)


def smoke(rows):
    # Use two training-only fixtures. Never write trial weights, predictions or metrics.
    chosen = []
    index = {}
    for size in (512,1024):
        row = next(r for r in rows if r["size"]==[size,size] and cache.artifact(r).with_suffix(".json").is_file())
        item = parse(cache.artifact(row).with_suffix(".json"))
        require(item["plan"]==CACHE, "Changed training feature")
        index[key(row)] = item["sha"]
        chosen.append(row)
    ds = Pairs(chosen,index,0)
    batch = next(iter(DataLoader(ds,batch_size=2,num_workers=1)))
    nets,opts = initialize()
    loss = update(nets,opts,batch,1)
    encoder = cache.aligned.encoder()
    for net in nets.values():
        net.eval()
    for r in chosen:
        frames = rgb(DATA,r)
        out = inference(nets,encoder,frames)
        y = target(DATA,r)
        for m in out.values():
            count(m,y)
        require(np.array_equal(cache.encode(encoder,frames),cache.load(r,index[key(r)])), "Encoder drift")
    print("Training smoke passed",loss,flush=True)


def main(task):
    torch.set_num_threads(cache.THREADS)
    require(not torch.cuda.is_available(), "CPU only")
    OUT.mkdir(exist_ok=True,parents=True)
    guard()
    require(task in ("prepare","smoke","train","publish",*map(str,range(PARTS))), "Unknown action")
    with (OUT/f"{task}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = training("change")
        root,val = validation("change",rows)
        require(Counter(tuple(r["size"]) for r in val)=={(512,512):12558,(1024,1024):9690}
                and len({key(r) for r in val})==len(val)
                and not {key(r) for r in val}.intersection(key(r) for r in rows), "Validation set drift")
        cfg = protocol()
        plan = OUT/"plan.json"
        if task=="smoke":
            smoke(rows)
            return
        if task=="prepare" and not plan.exists():
            write(plan,cfg)
        require(parse(plan)==cfg, "Changed experiment plan")
        if task=="prepare":
            print("Ready",cfg["params"],checksum(plan),flush=True)
        elif task=="train":
            train(rows)
        else:
            nets,digest = frozen(rows)
            if task=="publish":
                publish(val,digest)
            else:
                evaluate(nets,digest,root,val,int(task))


if __name__=="__main__":
    main(sys.argv[1])
