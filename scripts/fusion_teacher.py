"""Export frozen supervised map probabilities for training only, outside the active transfer queue."""
from collections import Counter
import fcntl
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from qwen_rs.data import Instructions, read_target
from qwen_rs.landcover import LABELS
from qwen_rs.map_supervision import MapSupervision, teacher_loss
from scripts import fusion_predict as model, land_fusion as fusion
from scripts.map_data import DATA, DIGEST, ROOT, key, training, validation, write
from scripts.night import checksum, parse, require
from scripts.scale import PAIRS_TRAIN, UNITS

BASE = ROOT/"transfer-fusion"
OUT = BASE/"land"
BATCH = 4


def guard():
    require(not any((f/"stop").exists() for f in (ROOT,BASE,OUT)), "Paused")
    require(shutil.disk_usage(OUT).free>150*1024**3, "Low storage")


def plan():
    require(parse(fusion.OUT/"plan.json")==fusion.plan() and checksum(fusion.OUT/"plan.json")==model.PLAN
            and checksum(fusion.OUT/"epoch.pt")==model.WEIGHTS,"Unknown feature model")
    return dict(source=model.PLAN,teacher=model.WEIGHTS,train=DIGEST,n=9100,batch=BATCH,
                dtype="uint8",classes=list(LABELS),threads=4,torch=str(torch.__version__),
                code={p:checksum(Path(p)) for p in ("scripts/fusion_teacher.py","scripts/fusion_predict.py",
                    "scripts/land_fusion.py","qwen_rs/data.py","qwen_rs/map_supervision.py")})


def probabilities(z):
    require(z.ndim==4 and z.shape[1:]==(11,128,128) and torch.isfinite(z).all(),"Invalid teacher output")
    logits = F.interpolate(z.float(),(512,512),mode="bilinear",align_corners=False)
    return logits.softmax(1).mul(255).round().byte().numpy()


def verify_map(a):
    require(a.shape==(11,512,512) and a.dtype==np.uint8,"Invalid probability tensor")
    mass = a.sum(0,dtype=np.int16)
    require(mass.min()>=250 and mass.max()<=260,"Broken quantization")


def status(phase,n,cfg):
    write(OUT/"status.json",dict(stage=phase,n=n,total=9100,plan=cfg))
    print(phase,n,flush=True)


@torch.inference_mode()
def export(rows,cfg):
    net = model.load_models("fusion")["joint"]
    features = fusion.index(rows)
    index,missing = {},[]
    for i,r in enumerate(rows):
        guard()
        k = key(r)
        path = OUT/"soft"/(k+".npy")
        marker = path.with_suffix(".json")
        if marker.is_file():
            digest = checksum(path)
            require(parse(marker)==dict(plan=cfg,sha=digest,key=k),"Stale teacher output")
            index[k] = digest
        else:
            missing.append(i)
    ds = fusion.Pairs(rows,features,missing)
    batches = DataLoader(ds,batch_size=BATCH,num_workers=0)
    for j,(x,z,q,_) in enumerate(batches):
        guard()
        outputs = probabilities(net(x,z.float(),q.float().contiguous(memory_format=torch.channels_last)))
        for i,a in zip(missing[j*BATCH:(j+1)*BATCH],outputs,strict=True):
            verify_map(a)
            k = key(rows[i])
            path = OUT/"soft"/(k+".npy")
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as h:
                np.save(h,a,allow_pickle=False)
            tmp.replace(path)
            sha = checksum(path)
            write(path.with_suffix(".json"),dict(plan=cfg,sha=sha,key=k))
            index[k] = sha
        if j%50==0 or len(index)==len(rows):
            status("export",len(index),cfg)
    require(len(index)==9100 and set(index)==set(features),"Wrong training cohort")
    write(OUT/"index.json",index)
    write(OUT/"export.json",dict(train=DIGEST,teacher=model.WEIGHTS,n=len(rows),
                                  sha=checksum(OUT/"index.json"),plan=cfg))


def accepted(sample,check_gradient):
    gold = torch.cat([sample["target"],sample["paired_target"]])
    probs = sample["expert_prob"]
    require(gold.shape==probs.shape and probs.dtype==torch.uint8,"Unaligned instruction targets")
    yes = (gold>0)&(probs>=141)
    no = (gold==0)&(probs<=114)
    if check_gradient:
        a,b = [torch.zeros_like(sample[k],requires_grad=True) for k in ("target","paired_target")]
        loss = teacher_loss(dict(output=a,paired=dict(output=b)),sample)
        grad = torch.cat(torch.autograd.grad(loss,(a,b)))
        require(torch.isfinite(grad).all() and torch.equal(grad<0,yes) and torch.equal(grad>0,no),
                "Inconsistent agreement filter")
    return gold,yes,no


def audit(rows,cfg):
    info = parse(OUT/"export.json")
    require(info["plan"]==cfg and info["teacher"]==model.WEIGHTS and info["n"]==9100,"Wrong teacher")
    teacher = MapSupervision(BASE,"land",DIGEST,.3)
    ds = Instructions(DATA,"train",768,True)
    require(ds.pair_queries(42,4)==PAIRS_TRAIN and len(ds)==UNITS,"Training plan drift")
    stats = {k:Counter() for k in LABELS[1:]}
    seen = set()
    for ids in ds.units:
        group = [ds.items[i][0] for i in ids]
        if group[0]["dataset"]!="land-cover-v2":
            continue
        guard()
        a,b = group
        k = key(a)
        require(k not in seen and a["mask"]==b["mask"] and a["foreground"]!=b["foreground"]
                and a["split"]==b["split"]=="train","Unexpected training pair")
        seen.add(k)
        sample = dict(target=read_target(DATA,a,"default",tuple(a["size"])),
                      paired_target=read_target(DATA,b,"default",tuple(b["size"])))
        teacher.attach(sample,group)
        path = OUT/"soft"/(k+".npy")
        full = np.load(path,allow_pickle=False)
        verify_map(full)
        require(np.array_equal(sample["expert_prob"].numpy()[:,0],full[[a["foreground"],b["foreground"]]]),
                "Mismatched question channels")
        gold,yes,no = accepted(sample,len(seen)<=32)
        for j,r in enumerate(group):
            name = LABELS[r["foreground"]]
            require(r["query"]==name,"Unknown label")
            stats[name].update(queries=1,fg=int((gold[j]>0).sum()),bg=int((gold[j]==0).sum()),
                               accept_fg=int(yes[j].sum()),accept_bg=int(no[j].sum()))
        if len(seen)%250==0:
            status("audit",len(seen),cfg)
    require(len(seen)==len(rows)==9100 and seen==set(teacher.index["land"]) and
            sum(v["queries"] for v in stats.values())==18200,"Incomplete paired export")
    result = dict(plan=cfg,train=DIGEST,teacher=model.WEIGHTS,n=len(seen),queries=18200,
                  probes=32,export=checksum(OUT/"export.json"),classes=stats)
    write(OUT/"checked.json",result)
    status("complete",len(seen),cfg)
    print("Checked training support",checksum(OUT/"checked.json"),flush=True)


def main():
    torch.set_num_threads(4)
    require(not torch.cuda.is_available(),"CPU only")
    (OUT/"soft").mkdir(parents=True,exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        tr = training("land")
        _,val = validation("land",tr)
        require(not {key(r) for r in tr}.intersection(key(r) for r in val),"Validation overlap")
        path = OUT/"plan.json"
        config = plan()
        if not path.exists():
            write(path,config)
        require(parse(path)==config,"Plan changed")
        cfg = checksum(path)
        print("Plan",cfg,flush=True)
        if (OUT/"checked.json").exists():
            done = parse(OUT/"checked.json")
            require(done["plan"]==cfg and done["export"]==checksum(OUT/"export.json"),"Changed export")
            return
        if not (OUT/"export.json").exists():
            export(tr,cfg)
        audit(tr,cfg)


if __name__=="__main__":
    main()
