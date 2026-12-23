"""Describe the geometry of small validation masks without using them for training."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import json
import math

import numpy as np
from PIL import Image
from scipy import ndimage

from scripts.coverage import ROOT as COVERAGE
from scripts.coverage_report import HISTORY, LAST, PREVIOUS, PARENTS
from scripts.night import EVAL, atomic, parse, read, require, check_val
from scripts.night_analysis import load_cases
from scripts.weekend_report import read_phase
from scripts.zoom import ROOT


def geometry(mask):
    y,x = np.where(mask)
    require(len(y)>0,"Expected a nonempty label")
    border = bool((y==0).any() or (x==0).any() or (y==mask.shape[0]-1).any() or (x==mask.shape[1]-1).any())
    sub = mask[y.min():y.max()+1,x.min():x.max()+1]
    structure = np.ones((3,3),bool)
    labels,n = ndimage.label(sub,structure)
    sizes = np.bincount(labels.ravel())[1:]
    hist = np.histogram(sizes,bins=[1,17,65,257,np.inf])[0]
    core = ndimage.binary_erosion(sub,structure,iterations=2,border_value=0)
    return (n,int(sizes.max()),int(core.sum()),int(border),*hist)


def measure(item):
    row,positive,pixels = item
    shape = tuple(row["size"])
    require(row["split"]=="val" and row["dataset"]=="cd" and math.prod(shape)==pixels
            and row["foreground"]==255,"Unexpected reference")
    with Image.open(EVAL["change"][0]/row["mask"]) as image:
        require(image.size==shape and image.mode=="L","Invalid mask")
        m=np.asarray(image)
        require((m==255).sum()==positive and (m==0).sum()+positive==pixels,"Label area drift")
        return geometry(m==255)


def compare(left,right,p,area,missed,coverage_missed,quality):
    """Standardize over matching image size and foreground count bins, not a causal estimate."""
    require(not (left&right).any(),"Overlapping contrast")
    groups=defaultdict(list)
    for i,(n,a) in enumerate(zip(p,area,strict=True)):
        groups[int(a),math.floor(math.log(int(n))/math.log(1.25))].append(i)
    def subset(mask):
        return dict(n=int(mask.sum()),miss=int(missed[mask].sum()),local_miss=int(coverage_missed[mask].sum()),
                    good=int(quality[mask].sum()))
    scores = []
    for indices in groups.values():
        ix = np.array(indices)
        x,y = ix[left[ix]],ix[right[ix]]
        weight = min(len(x),len(y))
        if weight>=3:
            scores.append((weight,missed[x].mean(),missed[y].mean()))
    adjusted = None
    if scores:
        w,a,b=np.array(scores).T
        adjusted=dict(groups=len(w),weight=int(w.sum()),left=float(w@a/w.sum()),right=float(w@b/w.sum()))
    return dict(left=subset(left),right=subset(right),adjusted=adjusted)


def audit():
    folder,sha,_=EVAL["change"]
    check_val(folder,sha)
    reference={r["id"]:r for r in read(folder/"instructions_val.jsonl")}
    names=(*HISTORY,"local")
    paths={k:(PREVIOUS if k in PARENTS else LAST)/k for k in HISTORY}
    paths["local"]=COVERAGE/"local"
    hist=parse(LAST/"summary.json")
    cov=parse(COVERAGE/"summary.json")
    for k,path in paths.items():
        previous=(cov if k=="local" else hist)["rows"][k]
        score=read_phase(k,"change",previous["sha256"],root=path.parent)
        require(all(previous[f]==v for f,v in score.items()),"Historical metric drift")
    counts,p,area = load_cases(names,folders=paths)
    select = (p>0)&(p*100<=area)
    labels=list(read(paths["local"]/"change"/"review.jsonl"))
    require(len(reference)==len(labels)==22248 and select.sum()==3964,"Incorrect size")
    tasks = [(reference[labels[i]["id"]],p[i],area[i]) for i in np.flatnonzero(select)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        n,largest,core,border,*bins=np.asarray(list(pool.map(measure,tasks)),dtype=np.int64).T
    require(np.all(np.sum(bins,axis=0)==n),"Unmatched component counts")
    p,area=p[select],area[select]
    tp,fp,_ = counts[select].transpose(2,0,1)
    missed=(tp[:,:-1]==0).all(1)
    cov_missed=tp[:,-1]==0
    quality=10*tp[:,-1]>=p+fp[:,-1]
    require((missed.sum(),cov_missed.sum(),quality.sum())==(684,949,2252),"Different small cases")
    cases={"thin":core==0,"fragment":2*largest<=p,"multiple":n>=3,"border":border==1}
    output={k:compare(mask,~mask,p,area,missed,cov_missed,quality) for k,mask in cases.items()}
    both=cases["thin"]|cases["fragment"]
    output["thin_or_fragment"]=compare(both,~both,p,area,missed,cov_missed,quality)
    report=dict(validation=sha, n=len(p), comparisons=output, components=[int(x.sum()) for x in bins])
    atomic(ROOT/"shape-audit.json",json.dumps(report,allow_nan=False))
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    audit()
