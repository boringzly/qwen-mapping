"""CPU study on the false alarms of the fixed ResNet34 specialist. Only training labels for fitting."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import shutil
import sys

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
import torch

from qwen_rs.change_filter import ARMS, PIXEL_CAP, candidate, examples, filter_masks
from scripts import map_specialist as specialist, specialist_audit as source
from scripts.change_expert import count
from scripts.map_data import ROOT, DATA, DIGEST, CD_SHA, training, validation, key, rgb, target, write
from scripts.night import require, parse, checksum


OUT = ROOT/"cd-screen"
EXPERT = ROOT/"change"
WEIGHT = "2caf3028fc37e85407ed144be3504e104468ef3428262d10dd21971b2cc81f95"
INDEX = "d679a3d2ea8684d5bf19c209562320dd5bee5562a8ad396a660b507452f1f622"
AUDIT = "0651b8468aaedb151f1aaa0fb9c0e5c68fa46b7cd108d31f0527b484478171e1"
PARTS,CHUNK,TRAIN_CHUNK,SEED = 3,16,128,1226
ARGS = dict(max_iter=80,max_leaf_nodes=15,min_samples_leaf=50,learning_rate=.08,
            l2_regularization=2.,early_stopping=False,random_state=SEED)
MODELS = ("region","pixel")


def guard():
    require(__debug__ and not torch.cuda.is_available() and shutil.disk_usage(ROOT).free>300*1024**3 and
            not any((d/"stop").exists() for d in (OUT,ROOT,EXPERT)),"Incorrect device, low disk or paused")


def plan():
    require(sklearn.__version__=="1.8.0" and checksum(source.OUT)==AUDIT,"Specialist audit or library changed")
    rec = parse(source.OUT)["change"]
    require(rec["plan"]==specialist.plan("change") and rec["weights"]==checksum(EXPERT/"expert.safetensors")==WEIGHT
            and checksum(EXPERT/"index.json")==INDEX==rec["export"]["sha"] and
            rec["report"]==checksum(EXPERT/"metrics.json")==source.METRICS["change"],"Changed specialist")
    return dict(train=DIGEST,val=CD_SHA,train_n=13200,n=22248,source=WEIGHT,index=INDEX,audit=AUDIT,
                probability="round(sigmoid(logit)*255), threshold 128",candidate="8-connected",
                region="any overlap",pixel="foreground, inverse probability",cut=.5,cap=PIXEL_CAP,
                precision="cpu bf16, full native image",args=ARGS,arms=list(ARMS),parts=PARTS,chunk=CHUNK,
                sklearn=sklearn.__version__,torch=str(torch.__version__),numpy=np.__version__,
                scipy=scipy.__version__,code={s:checksum(Path(s)) for s in (
                    "scripts/change_screen.py","qwen_rs/change_filter.py","scripts/map_data.py",
                    "scripts/map_specialist.py","qwen_rs/specialist.py","scripts/change_expert.py")})


def sample(i,r,index):
    require(r["split"]=="train" and r["task"]=="change" and r["dataset"]=="cd","Training split only")
    k = key(r)
    path = EXPERT/"soft"/(k+".npy")
    require(checksum(path)==index[k],"Training probabilities changed")
    prob = np.load(path,allow_pickle=False)
    require(prob.shape==(1,*r["size"][::-1]) and prob.dtype==np.uint8,"Invalid score")
    if prob.max()<128:
        return None
    grid = candidate(prob[0],rgb(DATA,r))
    return examples(grid,target(DATA,r),SEED+i)


def combine(items):
    data = [x for x in items if x is not None]
    return {k:np.concatenate([x[k] for x in data]) for k in data[0]} if data else {}


def save_arrays(path,values):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f,**values)
    tmp.replace(path)


def arrays(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def prepare(rows,digest):
    index = parse(EXPERT/"index.json")
    require(len(rows)==len(index)==13200 and set(index)==set(map(key,rows)) and
            all(r["split"]=="train" for r in rows),"Invalid training index")
    blocks = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j in range(0,len(rows),TRAIN_CHUNK):
            guard()
            path = OUT/f"features-{j:05d}.npz"
            marker = path.with_suffix(".json")
            items = rows[j:j+TRAIN_CHUNK]
            if not marker.exists():
                jobs = [pool.submit(sample,i,r,index) for i,r in enumerate(items,j)]
                save_arrays(path,combine(job.result() for job in jobs))
                write(marker,dict(plan=digest,n=len(items),sha=checksum(path)))
            blocks[path.name] = checksum(path)
            require(parse(marker)==dict(plan=digest,n=len(items),sha=blocks[path.name]),"Changed example block")
            write(OUT/"status.json",dict(plan=digest,n=j+len(items),total=len(rows)))
            if not j%1024 or len(items)<TRAIN_CHUNK:
                print("Training pairs",j+len(items),flush=True)
    return blocks


class Predictor:
    """Use numeric trees only. Check against the fitted classifier before validation."""
    def __init__(self,values):
        self.n = int(values["width"])
        self.bias = float(values["bias"])
        no_cats = np.empty((0,8),dtype=np.uint32)
        self.trees = []
        for i in range(ARGS["max_iter"]):
            nodes = values[f"tree{i}"]
            require(not nodes["is_categorical"].any() and nodes["feature_idx"].min()>=0 and
                    nodes["feature_idx"].max()<self.n and np.isfinite(nodes["value"]).all(),"Non-numeric split")
            self.trees.append(TreePredictor(nodes,no_cats,no_cats))
        self.empty = no_cats
        self.mapping = np.zeros(self.n,dtype=np.uint32)

    def score(self,x):
        require(x.shape[1]==self.n and np.isfinite(x).all(),"Feature drift")
        x = np.ascontiguousarray(x,dtype=np.float64)
        z = np.full(len(x),self.bias)
        for tree in self.trees:
            z += tree.predict(x,self.empty,self.mapping,n_threads=1)
        return z

    def __call__(self,x):
        return self.score(x)>=0


def fit(x,y,weights):
    require(len(x)==len(y) and set(np.unique(y))=={0,1} and np.isfinite(x).all(),"Invalid examples")
    clf = HistGradientBoostingClassifier(**ARGS).fit(x,y,sample_weight=weights)
    values = {f"tree{i}":level[0].nodes for i,level in enumerate(clf._predictors)}
    values.update(bias=float(clf._baseline_prediction[0,0]),width=x.shape[1])
    sample_x = x[::max(1,len(x)//8192)]
    require(np.array_equal(Predictor(values).score(sample_x),clf.decision_function(sample_x)),
            "Numeric export differs from fitted classifier")
    return values


def train(rows,digest):
    final = OUT/"inference.json"
    if final.exists():
        return restore(digest)
    blocks = prepare(rows,digest)
    data = combine(arrays(OUT/name) or None for name in blocks)
    bound = {}
    for k in MODELS:
        guard()
        path = OUT/(k+".npz")
        marker = path.with_suffix(".json")
        y = data[k+"_y"]
        if not marker.exists():
            vals = fit(data[k],y,data["weight"] if k=="pixel" else None)
            save_arrays(path,vals)
            write(marker,dict(plan=digest,blocks=blocks,sha=checksum(path),n=len(y),pos=int(y.sum())))
        rec = parse(marker)
        require(rec==dict(plan=digest,blocks=blocks,sha=checksum(path),n=len(y),pos=int(y.sum())),
                "Invalid saved classifier")
        bound[k] = checksum(marker)
        print("Fitted",k,len(y),int(y.sum()),flush=True)
    write(final,dict(plan=digest,models=bound))
    return restore(digest)


def restore(digest):
    path = OUT/"inference.json"
    rec = parse(path)
    require(rec["plan"]==digest and set(rec["models"])==set(MODELS),"Changed inference plan")
    nets = []
    for k in MODELS:
        m = OUT/(k+".json")
        f = m.with_suffix(".npz")
        require(checksum(m)==rec["models"][k] and parse(m)["sha"]==checksum(f) and
                parse(m)["plan"]==digest,"Different fitted classifier")
        nets.append(Predictor(arrays(f)))
    return nets,checksum(path)


def network():
    net = specialist.Specialist("change")
    net.load_state_dict(specialist.load_file(str(EXPERT/"expert.safetensors")),strict=True)
    return net.eval().requires_grad_(False).to(memory_format=torch.channels_last)


@torch.inference_mode()
def infer(net,filters,images):
    pair = torch.from_numpy(np.stack(images))[None].permute(0,1,4,2,3)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        z = net(pair)[0,0]
    require(torch.isfinite(z).all(),"Invalid change logits")
    score = (z.sigmoid()*255).round().byte().numpy()
    require(np.array_equal(score>=128,(z>=0).numpy()),"Changed mask threshold")
    return filter_masks(score,images,*filters)


def chunks(rows,part):
    require(part in range(PARTS),"Invalid shard")
    ids = list(range(part,len(rows),PARTS))
    for j in range(0,len(ids),CHUNK):
        yield OUT/f"part{part}-{j:05d}.json",ids[j:j+CHUNK]


def verify(chunk,ids,rows,digest):
    require(chunk["inference"]==digest and len(ids)==len(chunk["records"]),"Changed inference inputs")
    for i,rec in zip(ids,chunk["records"],strict=True):
        r = rows[i]
        require(i==rec["i"] and rec["key"]==key(r) and set(rec["counts"])==set(ARMS),"Incorrect case")
        v = rec["counts"]
        for k,(t,f,g,p,n) in v.items():
            require(t+g==p==v["raw"][3] and 0<=t<=p<=n and n==int(np.prod(r["size"])) and
                    0<=f<=n-p and t<=v["raw"][0] and f<=v["raw"][1] and
                    v["joint"][0]<=t and v["joint"][1]<=f,"Invalid subset or label counts")


def evaluate(rows,root,part,nets,binding):
    require(len(rows)==22248 and all(r["split"]=="val" for r in rows),"Only fixed validation pairs")
    folder = OUT/f"worker{part}.json"
    if folder.exists():
        return
    model = None
    hashes = {}
    n = 0
    for path,ids in chunks(rows,part):
        guard()
        if not path.exists():
            if model is None:
                model = network()
            records = []
            for i in ids:
                guard()
                r = rows[i]
                pred = infer(model,nets,rgb(root,r))
                y = target(root,r)
                records.append(dict(i=i,key=key(r),counts={k:count(p,y) for k,p in pred.items()}))
            write(path,dict(inference=binding,records=records))
        verify(parse(path),ids,rows,binding)
        hashes[path.name] = checksum(path)
        n += len(ids)
        write(OUT/f"progress{part}.json",dict(inference=binding,n=n))
        if n==CHUNK or n%320==0:
            print("Validated",part,n,flush=True)
    write(folder,hashes)


def audit(rows,digest,binding):
    from scripts import atlas, scale, rescue
    from scripts.night_analysis import paired_iou
    from scripts.scale_change_audit import counts_by_id, breakdown, transitions
    items = [None]*len(rows)
    shards = []
    for part in range(PARTS):
        hashes = {}
        for path,ids in chunks(rows,part):
            block = parse(path)
            verify(block,ids,rows,binding)
            hashes[path.name] = checksum(path)
            for rec in block["records"]:
                items[rec["i"]] = rec["counts"]
        stamp = OUT/f"worker{part}.json"
        require(parse(stamp)==hashes,"Changed validation records")
        shards.append(checksum(stamp))
    require(len(items)==22248 and None not in items,"Incomplete validation")
    data = {k:np.asarray([rec[k] for rec in items],np.int64) for k in ARMS}
    source_file = ROOT/"scale-change-full.json"
    require(checksum(source_file)=="a53b838f1889bbf48ebc6058ca294812a77e4f1fc3d6151c63b9f3beeb721001",
            "Unknown reference study")
    original = parse(source_file)["rows"]
    for k,root in (("tiles",atlas.ROOT),("adapt_query",scale.ROOT)):
        ref = counts_by_id(root/k)
        data[k] = np.asarray([ref[r["id"]] for r in rows],np.int64)
        require(checksum(root/k/"change/result.json")==original[k]["sha"] and
                np.array_equal(data[k][:,3:],data["raw"][:,3:]),"Different change cases")
    p,n = data["raw"][:,3:].T
    small = (p>0)&(p*100<=n)
    masks = dict(all=np.ones(len(p),bool),small=small,large=p*100>n)
    scores = {}
    for k,v in data.items():
        scores[k] = m = specialist.score_change(v)
        if k in original:
            require(all(original[k]["recovery"][field]==value for field,value in m.items()),"Changed baseline")
        m.update(large=breakdown(v[masks["large"],:3]),
                 passed=m["small_miss"]<875 and all(m[f]<=b for f,b in zip(rescue.LIMITS,rescue.BASELINE,strict=True)))
    effects = {}
    for base in ("raw","tiles","adapt_query"):
        for k in ARMS:
            if base==k:
                continue
            pair = np.stack([data[base][:,:3],data[k][:,:3]],1)
            result = effects[k+" - "+base] = dict(transitions=transitions(pair[small,0],pair[small,1]))
            for name,m in masks.items():
                result[name] = [float(x[1]) for x in paired_iou(pair[m,:,0],pair[m].sum(2))]
    return dict(plan=digest,inference=binding,source=AUDIT,train=DIGEST,val=CD_SHA,n=len(items),
                shards=shards,rows=scores,contrasts=effects)


def smoke(rows):
    # No validation labels or images, no artifact reused by the real fit.
    subset = rows[:32]
    index = parse(EXPERT/"index.json")
    require(all(r["split"]=="train" for r in subset),"Unexpected fixture")
    data = combine(sample(i,r,index) for i,r in enumerate(subset))
    models = [Predictor(fit(data[k],data[k+"_y"],data["weight"] if k=="pixel" else None)) for k in MODELS]
    net = network()
    for size in (512,1024):
        r = next(r for r in subset if r["size"]==[size,size] and
                 np.load(EXPERT/"soft"/(key(r)+".npy"),allow_pickle=False).max()>=128)
        images = rgb(DATA,r)
        preds = infer(net,models,images)
        require(set(preds)==set(ARMS) and preds["raw"].any() and
                np.array_equal(preds["joint"],preds["region"]&preds["pixel"]) and
                all(not (v&~preds["raw"]).any() for v in preds.values()),"Rejected candidate reintroduced")
        print("Passed training fixture",size,flush=True)


def main(task):
    torch.set_num_threads(4)
    require(task in ("prepare","smoke","train","publish",*map(str,range(PARTS))),"Unknown command")
    guard()
    OUT.mkdir(exist_ok=True)
    with (OUT/(task+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = training("change")
        root,val = validation("change",rows)
        require(not set(map(key,rows)).intersection(map(key,val)),"Train and validation overlap")
        config = plan()
        path = OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,config)
        require(parse(path)==config,"Changed experiment specification")
        digest = checksum(path)
        print("Plan",digest,flush=True)
        if task=="prepare":
            return
        if task=="smoke":
            smoke(rows)
            write(OUT/"smoke.json",dict(plan=digest,n=32))
            return
        require(parse(OUT/"smoke.json")==dict(plan=digest,n=32),"Run training-only smoke first")
        if task=="train":
            train(rows,digest)
            return
        nets,binding = restore(digest)
        if task=="publish":
            result = audit(val,digest,binding)
            dest = OUT/"scores.json"
            if dest.exists():
                require(parse(dest)==result,"Existing scores changed")
            else:
                write(dest,result)
            print("Verified",checksum(dest),flush=True)
        else:
            evaluate(val,root,int(task),nets,binding)


if __name__=="__main__":
    main(sys.argv[1])
