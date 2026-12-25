"""Post-hoc RGB contrast of small changes. Aggregate reports only, no fitting or threshold selection."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl

import numpy as np

from scripts import query, zoom, shared_errors
from scripts.map_data import CD_SHA, DATA, DIGEST, ROOT, key, rgb, target, training, validation, write
from scripts.night import checksum, parse, read, require
from scripts.night_analysis import load_cases

OUT = ROOT/"change-visibility"
REFERENCE = "bdd08692842c24fc7f823f3d00355a9d1f15cd4ee5d6306dcef153fdffa91247"


def contrast(frames):
    """Sum the 9 x 9 RGB L1 differences. An integer integral image keeps ties exact."""
    require(len(frames)==2 and frames[0].shape==frames[1].shape and
            frames[0].ndim==3 and frames[0].shape[2]==3 and
            all(x.dtype==np.uint8 for x in frames), "Invalid RGB dates")
    a,b = frames
    diff = np.abs(a.astype(np.int16)-b).sum(axis=2,dtype=np.int32)
    padded = np.pad(diff,4,mode="edge")
    require(padded.size*765<2**31,"Integral image may overflow")
    s = np.zeros((padded.shape[0]+1,padded.shape[1]+1),np.int32)
    np.cumsum(padded,axis=0,out=s[1:,1:])
    np.cumsum(s,axis=1,out=s)
    return s[9:,9:]-s[:-9,9:]-s[9:,:-9]+s[:-9,:-9]


def rank_band(response,mask):
    """Rank the median inside the reference mask among all image pixels using mid-ranks."""
    require(mask.shape==response.shape and mask.dtype==np.bool_ and mask.any(), "Missing foreground")
    median = np.median(response[mask])
    twice = 2*int((response<median).sum())+int((response==median).sum())
    if twice<=response.size:
        return "low"
    return "high" if 5*twice>=9*response.size else "middle"


def measure(root,row,positive=None):
    require(not (ROOT/"stop").exists() and not (OUT/"stop").exists(), "Paused")
    y = target(root,row).astype(bool)
    p = int(y.sum())
    require(positive is None or p==positive, "Wrong validation label")
    if not 0<100*p<=y.size:
        return None
    size = "tiny" if 1000*p<=y.size else "mid"
    return size,rank_band(contrast(rgb(root,row)),y)


def training_summary(rows):
    root,digest = zoom.data("fresh")
    require(checksum(root/zoom.TRAIN)==digest, "Training reference drift")
    old = {key(r) for r in read(root/zoom.TRAIN) if r["dataset"]=="cd"}
    require(len(old)==3300 and old<={key(r) for r in rows} and
            all(r["split"]=="train" for r in rows),"Unexpected sample set")
    result = defaultdict(Counter)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(r,info) in enumerate(zip(rows,pool.map(lambda a:measure(DATA,a),rows),strict=True),1):
            if info is not None:
                size,band = info
                result[size+"_"+band]["expanded"] += 1
                result[size+"_"+band]["original"] += int(key(r) in old)
            if i%2000==0:
                print("Checked training",i,flush=True)
    for size,n in (("tiny",360),("mid",690)):
        values = [v for k,v in result.items() if k.startswith(size+"_")]
        require(sum(x["original"] for x in values)==n and sum(x["expanded"] for x in values)==n*4,
                "Different training sizes")
    return result


def validation_summary(root,rows):
    snapshot = query.ROOT/"summary.json"
    data = parse(snapshot)
    require(checksum(snapshot)==REFERENCE and data["done"] and not data["decoder"]["errors"] and
            data["shared"]["n"]==31, "Unverified query study")
    folders = shared_errors.cohort(query)
    names = list(folders)
    require(len(names)==31, "Invalid number of models")
    counts,p,n = load_cases(names,folders=folders)
    require(shared_errors.persistent(counts,p,n)==data["shared"]["change"], "Changed validation counts")
    ref = list(read(folders[names[0]]/"change/review.jsonl"))
    lookup = {r["id"]:r for r in rows}
    require(len(lookup)==len(rows)==len(ref)==22248 and all(r["split"]=="val" for r in rows)
            and set(lookup)=={r["id"] for r in ref},"Changed validation images")
    selected = np.flatnonzero((p>0)&(100*p<=n))
    require(len(selected)==3964, "Unmatched small changes")
    def feature(i):
        r = lookup[ref[i]["id"]]
        require(np.prod(r["size"])==n[i], "Incorrect geometry")
        return measure(root,r,p[i])
    result = defaultdict(Counter)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j,(i,(size,band)) in enumerate(zip(selected,pool.map(feature,selected),strict=True),1):
            t,f,g = counts[i].T
            result[size+"_"+band].update(n=1,missed=int(not t.any()),blank=int(not (t+f).any()),
                                         below10=int(np.all(10*t<t+f+g)))
            if j%1000==0:
                print("Checked validation",j,flush=True)
    for size in ("tiny","mid"):
        ref = data["shared"]["change"][size]
        total = sum((v for k,v in result.items() if k.startswith(size+"_")),Counter())
        require(all(total[a]==ref[b] for a,b in (("n","n"),("missed","missed"),("blank","no_output"),
                ("below10","below_10"))),"Unmatched visibility totals")
    return result


def run():
    rows = training("change")
    root,val = validation("change",rows)
    require(not {key(r) for r in rows}.intersection(key(r) for r in val),"Overlapping image pairs")
    cfg = dict(train=DIGEST,val=CD_SHA,reference=REFERENCE,window=9,models=31,
               script=checksum(Path(__file__)))
    # Nothing from validation enters the independent training-partition description.
    train = OUT/"train.json"
    if not train.exists():
        write(train,dict(config=cfg,rows=training_summary(rows)))
    require(parse(train)["config"]==cfg,"Changed training study")
    report = OUT/"summary.json"
    if not report.exists():
        write(report,dict(config=cfg,train=parse(train)["rows"],val=validation_summary(root,val)))
    require(parse(report)["config"]==cfg and parse(report)["train"]==parse(train)["rows"],"Changed study")
    print(checksum(report),flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
