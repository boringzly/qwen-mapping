"""Check the location hypothesis on training groups excluded from estimating their own shifts."""
from collections import Counter,defaultdict
import fcntl
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import sobel

from qwen_rs.land_offsets import move_labels
from scripts.land_offsets import OUT,guard
from scripts.land_registration import plan,OFFSET_AUDIT,OFFSET_INDEX
from scripts.map_data import DATA,DIGEST,LABELS,key,rgb,target,training,write
from scripts.night import checksum,parse,require


def offsets(groups):
    centers={k:np.median(v,0) for k,v in groups.items() if len(v)>=3}
    require(len(centers)>=3,"Too few training groups")
    return {k:tuple(np.rint(np.median([v for g,v in centers.items() if k!=g],0)).astype(int))
            for k in groups}


def contrast(image,y,offset):
    """Count native annotation boundaries on high luminance gradients in either direction."""
    dy,dx=offset
    require(max(abs(dy),abs(dx))<24,"Too large for the evaluation interior")
    # Luminance Sobel strength differs from the directional adjacent RGB differences used for fitting.
    gray=image.astype(np.int32)@np.array([299,587,114],dtype=np.int32)
    energy=np.abs(sobel(gray,0))+np.abs(sobel(gray,1))
    out=np.zeros((11,4),np.int64)
    for axis in (0,1):
        z=np.roll(y,1,axis=axis)
        r,c=np.nonzero(((y!=255)&(z!=255)&(y!=z))[26:-26,26:-26])
        r+=26
        c+=26
        pair=energy+np.roll(energy,1,axis=axis)
        threshold=np.percentile(pair[2:-2,2:-2],80,method="higher")
        hits=[np.ones(len(r),dtype=bool)]+[pair[r+i*dy,c+i*dx]>threshold for i in (0,1,-1)]
        for j,hit in enumerate(hits):
            # Each boundary contributes one observation for each of its two adjacent classes.
            for side in (y,z):
                out[:,j]+=np.bincount(side[r[hit],c[hit]],minlength=11)
    return out


def sensitivity(y,offset):
    """Label against a displaced copy. This is not a prediction score."""
    z=move_labels(y,offset)
    valid=(y!=255)&(z!=255)
    code=y[valid].astype(np.int32)*11+z[valid]
    table=np.bincount(code,minlength=121).reshape(11,11)
    return np.stack([table.diagonal(),table.sum(0)+table.sum(1)-table.diagonal()],1)


def worker(job):
    guard()
    row,d=job
    require(row["split"]=="train" and row["dataset"]=="land-cover-v2","Training data only")
    y=target(DATA,row)
    return row["group"],contrast(rgb(DATA,row)[0],y,d),sensitivity(y,d)


def run():
    plan()
    rows=training("land")
    index=parse(OUT/"private-index.json")
    groups=defaultdict(list)
    for row in rows:
        cell=index[key(row)]
        hits=groups[row["group"]]
        if cell["accepted"]:
            hits.append(cell["offset"])
    predicted=offsets(groups)
    matrix=np.zeros((11,2),np.int64)
    total=defaultdict(lambda: np.zeros((11,4),np.int64))
    with Pool(8) as pool:
        jobs=[(r,predicted[r["group"]]) for r in rows]
        for j,(g,a,b) in enumerate(pool.imap(worker,jobs,chunksize=16),1):
            total[g]+=a
            matrix+=b
            if j%2000==0:
                print("Held out",j,flush=True)
    by_group=np.stack([total[g] for g in sorted(groups)])
    per_class=by_group.sum(0)
    sums=by_group.sum(1)
    use=sums[:,0]>0
    delta=(sums[use,2]-sums[use,1])/sums[use,0]
    require(len(groups)==len(total)==414 and j==9100 and (per_class[:,0]>0).all() and (matrix[:,1]>0).all(),
            "Incomplete training-set check")
    return dict(train=DIGEST,source=OFFSET_AUDIT,index=OFFSET_INDEX,n=len(rows),groups=len(groups),
                code=checksum(Path("scripts/offset_holdout.py")),n_groups_with_edges=int(use.sum()),
                groups_better=int((delta>0).sum()),mean_group_difference=float(delta.mean()),
                offsets=[dict(dy=int(y),dx=int(x),groups=int(n)) for (y,x),n in sorted(Counter(predicted.values()).items())],
                edges=(per_class.sum(0)//2).tolist(),
                classes={k:dict(edges=per_class[j].tolist(),overlap=matrix[j].tolist()) for j,k in enumerate(LABELS)})


def main():
    with (OUT/"holdout.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=run()
        path=OUT/"holdout.json"
        if path.exists():
            require(parse(path)==result,"Different held-out comparison")
            print("Replayed",checksum(path))
        else:
            write(path,result)
            print("Computed",checksum(path))


if __name__=="__main__":
    main()
