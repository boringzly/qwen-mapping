"""Train specialist baselines on RGB only. Export soft targets strictly on the training partition."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import random
import sys

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from safetensors.torch import save_file, load_file

from qwen_rs.specialist import Specialist, objective
from qwen_rs.diagnostics import edge_counts, scores
from scripts.map_data import DATA, ROOT, DIGEST, SAT_SHA, CD_SHA, LABELS, training, validation, target, rgb, key, write
from scripts.night import checksum, parse, require

INITIAL=Path("/models/imagenet/resnet34-b627a593.pth")
PRETRAIN="b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f"
EPOCHS={"land":12,"change":8}
BATCH={"land":12,"change":6}


class Tiles(Dataset):
    def __init__(self,base,rows,epoch=None):
        self.base,self.rows,self.epoch=base,rows,epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        r=self.rows[i]
        frames=np.stack(rgb(self.base,r))
        y=target(self.base,r)
        h,w=y.shape
        require(frames.shape[1:]==(h,w,3),"Geometry mismatch")
        if self.epoch is not None:
            rng=random.Random(self.epoch*1000003+i)
            if min(h,w)<512:
                raise ValueError("Unexpected tile resolution")
            if h>512 or w>512:
                y0,x0=rng.randint(0,h-512),rng.randint(0,w-512)
                if y.any() and rng.random()<.65:
                    a,b=divmod(int(rng.choice(np.flatnonzero(y))),w)
                    y0=min(h-512,max(0,a-rng.randint(40,472)))
                    x0=min(w-512,max(0,b-rng.randint(40,472)))
                frames=frames[:,y0:y0+512,x0:x0+512]
                y=y[y0:y0+512,x0:x0+512]
            if rng.random()<.5:
                frames,y=frames[:,:,::-1],y[:,::-1]
            k=rng.randrange(4)
            frames=np.rot90(frames,k,axes=(1,2)).copy()
            y=np.rot90(y,k).copy()
            if rng.random()<.65:
                j=rng.randrange(len(frames))
                frames[j]=np.clip(frames[j].astype(np.float32)*rng.uniform(.85,1.15)+rng.uniform(-10,10),0,255)
        return i,torch.from_numpy(frames).permute(0,3,1,2),torch.from_numpy(y)


def plan(task):
    return dict(task=task,epochs=EPOCHS[task],batch=BATCH[task],seed=1225,pretrained=PRETRAIN,
                train=DIGEST,val=SAT_SHA if task=="land" else CD_SHA,
                code={f:checksum(Path(f)) for f in ("scripts/map_data.py","scripts/map_specialist.py",
                                                   "qwen_rs/specialist.py")})


def train(task,folder,rows):
    cfg=plan(task)
    if (folder/"checked.json").exists():
        require(parse(folder/"checked.json")["plan"]==cfg,"Different plan")
        return
    require(checksum(INITIAL)==PRETRAIN,"Expected original ImageNet encoder")
    torch.manual_seed(cfg["seed"])
    net=Specialist(task,INITIAL).cuda().train()
    opt=torch.optim.AdamW([{"params":net.encoder.parameters()},{"params":[p for n,p in net.named_parameters()
                                if not n.startswith("encoder.")]}],lr=.0005,weight_decay=.01)
    batch=cfg["batch"]
    steps=math.ceil(len(rows)/batch)
    end=cfg["epochs"]*steps
    ckpt=folder/"resume.pt"
    start=0
    if ckpt.exists():
        state=torch.load(ckpt,weights_only=True,map_location="cpu")
        require(state["plan"]==cfg,"Resume drift")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        start=state["epoch"]
        del state
    for e in range(start,cfg["epochs"]):
        loader=DataLoader(Tiles(DATA,rows,e),batch_size=batch,num_workers=4,pin_memory=True,
                          shuffle=True,generator=torch.Generator().manual_seed(cfg["seed"]+e))
        for step,(_,x,y) in enumerate(loader):
            t=e*steps+step+1
            rate=.0006*min(t/200,1)*(.05+.95*(1+math.cos(math.pi*t/end))/2)
            opt.param_groups[0]["lr"]=rate*.25
            opt.param_groups[1]["lr"]=rate
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=net(x.cuda(non_blocking=True))
            loss=objective(logits,y.cuda(non_blocking=True))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if t==1 or t%100==0 or t==end:
                print(task,t,end,"loss",round(loss.item(),5),flush=True)
                write(folder/"progress.json",dict(step=t,total=end,loss=loss.item()))
        tmp=folder/"epoch.tmp"
        torch.save(dict(plan=cfg,epoch=e+1,net=net.state_dict(),opt=opt.state_dict()),tmp)
        tmp.replace(ckpt)
    f=folder/"expert.safetensors"
    save_file(net.state_dict(),str(f))
    write(folder/"checked.json",dict(sha=checksum(f),plan=cfg,parameters=sum(p.numel() for p in net.parameters())))


def batches(base,rows,task):
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[tuple(r["size"])].append(i)
    def batches_by_size():
        for (w,h),indices in groups.items():
            n=max(1,BATCH[task]*512**2//(w*h))
            for i in range(0,len(indices),n):
                yield indices[i:i+n]
    return DataLoader(Tiles(base,rows),batch_sampler=list(batches_by_size()),num_workers=4,pin_memory=True)


def score_change(counts):
    a=np.array(counts,dtype=np.int64)
    t,f,g,p,n=a.T
    empty=p==0
    small=(p>0)&(p*100<=n)
    tiny=(p>0)&(p*1000<=n)
    require(len(t)==22248 and empty.sum()==12603 and small.sum()==3964 and tiny.sum()==803
            and (t+g==p).all(),"Invalid full validation")
    return dict(cd=float(t.sum()/(t+f+g).sum()),small=float(t[small].sum()/(t+f+g)[small].sum()),
                small_miss=int((t[small]==0).sum()),tiny_miss=int((t[tiny]==0).sum()),
                any_empty=int((f[empty]>0).sum()),medium_empty=int((1000*f[empty]>=n[empty]).sum()),
                large_empty=int((100*f[empty]>=n[empty]).sum()),empty_fp=int(f[empty].sum()),
                small_fp=int(f[small].sum()),fp=int(f.sum()))


def score_land(stats):
    means=[]
    for i in range(1,11):
        c=stats[i]
        require(c["n"]==100 and c["empty"]==20 and c["gold_edges"]>0,"Wrong validation cohort")
        means.append([c["tp"]/(c["tp"]+c["fp"]+c["fn"]),scores(c)["boundary_f1"]])
    return dict(seven=np.mean(means[:7],axis=0).tolist(),ten=np.mean(means,axis=0).tolist(),
                classes=dict(zip(LABELS[1:],means)))


@torch.inference_mode()
def predict(task,folder,base,rows,export):
    record=parse(folder/"checked.json")
    f=folder/"expert.safetensors"
    require(checksum(f)==record["sha"] and record["plan"]==plan(task),"Invalid specialist")
    net=Specialist(task)
    net.load_state_dict(load_file(str(f)),strict=True)
    net.eval().cuda()
    stats=defaultdict(Counter)
    out={}
    if export:
        require(base==DATA and all(r["split"]=="train" for r in rows),"No validation exports")
        (folder/"soft").mkdir(exist_ok=True)
    for ids,x,truth in batches(base,rows,task):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=net(x.cuda(non_blocking=True))
        require(torch.isfinite(z).all().item(),"Nonfinite prediction")
        if export:
            probs=z.softmax(1) if task=="land" else z.sigmoid()
            probs=(probs*255).round().byte().cpu().numpy()
        else:
            preds=(z.argmax(1) if task=="land" else z[:,0]>=0).cpu()
        for j,i in enumerate(ids.tolist()):
            r=rows[i]
            if export:
                k=key(r)
                path=folder/"soft"/(k+".npy")
                with path.with_suffix(".tmp").open("wb") as h:
                    np.save(h,probs[j],allow_pickle=False)
                path.with_suffix(".tmp").replace(path)
                out[k]=checksum(path)
                continue
            y=truth[j]
            if task=="land":
                label=r["foreground"]
                p=preds[j]==label
                g=y==label
                valid=y!=255
                stats[label].update(edge_counts(p,g,valid))
                stats[label].update(n=1,empty=int(not g.any()),tp=int((p&g).sum()),
                          fp=int((p&~g&valid).sum()),fn=int((g&~p).sum()))
                out[i]=True
            else:
                p,g=preds[j],y.bool()
                out[i]=[int((p&g).sum()),int((p&~g).sum()),int((g&~p).sum()),int(g.sum()),g.numel()]
        if len(out)%500<8:
            print(task,"export" if export else "validation",len(out),flush=True)
    require(len(out)==len(rows),"Incomplete inference")
    if export:
        write(folder/"index.json",out)
        write(folder/"export.json",dict(train=DIGEST,teacher=record["sha"],n=len(out),
                                        sha=checksum(folder/"index.json")))
    else:
        metrics=score_land(stats) if task=="land" else score_change(list(out.values()))
        write(folder/"metrics.json",dict(**record,n=len(rows),metrics=metrics))
        print(task,metrics,flush=True)


def run(task,phase):
    torch.set_num_threads(2)
    require(torch.cuda.device_count()==1 and phase in ("train","validate","export"),"Single GPU only")
    rows=training(task)
    base,val=validation(task,rows)
    path=ROOT/task
    path.mkdir(exist_ok=True,parents=True)
    if phase=="train":
        train(task,path,rows)
    elif phase=="validate":
        predict(task,path,base,val,False)
    else:
        predict(task,path,DATA,rows,True)


if __name__=="__main__":
    run(*sys.argv[1:])
