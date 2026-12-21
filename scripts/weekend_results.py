"""Check and compare the completed RGB runs. Keep the case images off the public report."""
import json
import math

from scripts.extension_eval import LABELS, choose_change
from scripts.extension_experiment import ROOT as PREVIOUS, weights
from scripts.extension_scores import masks, paired_masks
from scripts.extension_tables import interval
from scripts.native_report import table
from scripts.night import atomic, checksum, parse, read, require
from scripts.night_analysis import load_cases, paired_iou
from scripts.weekend import ROOT
from scripts.weekend_report import snapshot

PAIRS = [
    ("B","low"), ("B77","low77"), ("B","C"), ("B77","C77"), ("parcel_ref","parcel"),
    ("B","tiny"), ("B","hard"), ("B","combo"), ("repeat","wide"), ("wide","fresh2"),
    ("fresh2","small2"), ("fresh2","border2"), ("loop4","cd4"), ("cd4","full4"),
    ("full4","small4"), ("full4s","small4s"), ("full4","joint4"), ("full4s","joint4s")
]
GALLERY = ("cd4","full4","joint4","small4","combo","tiny","hard","photo2","low","parcel_ref","parcel")


def gallery(rows, names, counts, *, root=ROOT, models=GALLERY, filename="private-weekend.json"):
    anchor = PREVIOUS/"private-extension.json"
    base = parse(anchor)
    require(base["models"]["B"]==weights("B") and len(base["items"])==66,"Gallery reference changed")
    predictions = {}
    for name in models:
        dest = root/"scores"/name
        out = []
        for phase in ("satellite","aerial","change","broad"):
            path = dest/f"private-{phase}.json"
            sample = parse(path)
            require(sample["weight"]==rows[name]["sha256"],"Gallery checkpoint changed")
            if phase=="change":
                require(checksum(path)==parse(dest/"change.checked.json")["result"],"Change images changed")
                selected=choose_change(list(read(root/name/"change/review.jsonl")))
                for (ix,_),item in zip(selected,sample["items"],strict=True):
                    require(counts[ix,names.index(name)].tolist()==item.pop("counts"),"Change examples differ")
            else:
                require(checksum(path)==parse(dest/f"{phase}.json")["example_digest"],"Images changed")
            for item in sample["items"]:
                layer = item.pop("prediction")
                if phase=="broad":
                    item["name"]=item["name"].replace("近红外实验","原卫星")
                original=base["items"][len(out)]
                require(item=={k:v for k,v in original.items() if k not in base["models"]},"Mismatched example")
                out.append(layer)
        require(len(out)==66,"Incomplete examples")
        predictions[name]=out
    result=dict(base=checksum(anchor),models={k:rows[k]["sha256"] for k in predictions},predictions=predictions)
    atomic(root/filename,json.dumps(result,ensure_ascii=False))
    return checksum(root/filename)


def compare(rows,names,counts,positive,pixels):
    groups, gold = {}, {}
    for name in names:
        folder=PREVIOUS if name in ("B","C") else ROOT
        main,groups[name],target=masks(parse(folder/"scores"/name/"satellite.json"),LABELS["satellite"])
        require(gold.setdefault("target",target)==target and rows[name]["satellite"]==main,"Satellite labels differ")
    spatial=paired_masks(groups,LABELS["satellite"],names=names,contrasts=PAIRS)
    t,fp,fn=counts.transpose(2,0,1)
    small=(positive>0)&(positive*100<=pixels)
    tiny=(positive>0)&(positive*1000<=pixels)
    require((small.sum(),tiny.sum())==(3964,803),"Area strata changed")
    stats={}
    for key,mask in (("cd",pixels>0),("small",small),("tiny",tiny)):
        # Use the same draw across all models. Subtract the reference within each draw.
        for ref in dict.fromkeys(a for a,b in PAIRS):
            labels=[ref]+[b for a,b in PAIRS if a==ref]
            indices=[names.index(x) for x in labels]
            ci=paired_iou(t[mask][:,indices],(t+fp+fn)[mask][:,indices])
            for j,target in enumerate(labels[1:],1):
                effect=[float(x[j]) for x in ci]
                require(math.isclose(effect[0],100*(rows[target][key]-rows[ref][key]),abs_tol=1e-8),
                        "Difference disagrees with report")
                stats.setdefault((ref,target),{})[key]=interval(effect)
    result=[]
    for a,b in PAIRS:
        label=b+" − "+a
        found=t[small,names.index(a)]>0
        after=t[small,names.index(b)]>0
        result.append([label,*[interval(spatial[label][k]) for k in ("macro","edge")],
                       *[stats[a,b][k] for k in ("cd","small","tiny")],int((~found&after).sum()),int((found&~after).sum())])
    return table(["对比","新卫星 IoU","新卫星边界 F1","变化 IoU","小变化 IoU","极小变化 IoU","新增命中","失去命中"],result)


def main():
    status=snapshot({})
    require(status["finished"] and status==parse(ROOT/"summary.json"),"Stale weekend dashboard")
    previous=parse(PREVIOUS/"summary.json")
    rows={}
    for name in ("B","C"):
        r=previous["results"][name]
        c=r["change"]
        rows[name]=dict(r,**c,cd=c["iou"],empty=c["empty_area"],det=r["legacy"]["detect"],seed=42,step=2767,
                        sha256=weights(name))
    for name,r in status["rows"].items():
        if r["state"]=="deferred":
            continue
        require(r["state"]=="complete" and (ROOT/f"{name}.done").exists(),"Not verified")
        rows[name]=r
    names=list(rows)
    folders={n:(PREVIOUS if n in ("B","C") else ROOT)/n for n in names}
    counts,pos,pixels=load_cases(names,folders=folders)
    print("Verified",len(names)-2,"completed runs alongside B and C",flush=True)
    main_table=table(["模型","种子","步数","原卫星 IoU","原边界 F1","新卫星 IoU","新边界 F1","航空 IoU","航空边界 F1","旧检测 F1"],
        [[k,r["seed"],r["step"],*[r[g][m] for g in ("broad","satellite","aerial") for m in ("macro","edge")],r["det"]]
         for k,r in rows.items()])
    changes=table(["模型","变化 IoU","小变化 IoU","精确率","召回率","零命中 / 3964","极小 IoU","零命中 / 803","空图预测面积"],
        [[k,*[r[f] for f in ("cd","small","small_precision","small_recall","small_miss","tiny","tiny_miss","empty")]]
         for k,r in rows.items()])
    tables=["## 大类分割与旧检测",main_table,"## 变化检测",changes,
            "精确率与召回率仅统计小变化。零命中表示预测与标注没有一个重合像素。空图面积为 12,603 对空标注图上的预测像素占比。",
            "## 同图配对差值及 95% 区间",
            "差值单位为百分点。按新卫星 79 个空间组或变化图对配对重采样 2,000 次。区间描述固定权重下验证样本的波动，未包含训练随机性和多重比较校正。新增和失去命中均按小变化图对统计。",
            compare(rows,names,counts,pos,pixels)]
    for domain,title in (("satellite","新卫星"),("broad","原卫星")):
        focus=["B","cd4","full4","small4","joint4","joint4s"]
        tables.extend(["## "+title+"分地类",
            table(["地类",*[n+" IoU" for n in focus],*[n+" 边界" for n in focus]],
                  [[label,*[rows[n][domain]["classes"][label][k] for k in ("iou","edge") for n in focus]]
                   for label in LABELS[domain]])])
    tables.extend(["## 联合增量校验",table(["模型","SHA-256"],[[n,r["sha256"]] for n,r in rows.items()])])
    atomic(ROOT/"RESULTS.md","\n\n".join(tables)+"\n")
    print("Public tables ready",flush=True)
    gallery(rows,names,counts)
    print("Private comparison layers ready",flush=True)


if __name__=="__main__":
    main()
