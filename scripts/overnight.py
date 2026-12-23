"""CPU-only matched comparisons for the two 4B queues. Never write into a run."""
from datetime import datetime, timedelta, timezone
from itertools import product
from statistics import mean
import argparse
import time
import traceback

import numpy as np

from scripts import atlas, zoom
from scripts.extension_scores import LABELS, masks, paired_masks
from scripts.night import atomic, checksum, parse, require
from scripts.night_analysis import load_cases, paired_iou
from scripts.weekend_report import read_phase

FOCUS = ("耕地","林地","水域","草地","居民地","道路","大棚")
ZOOM = ("fresh","land","change","both","guard","combined","guardcd","fresh77","combined77")
ROOTS = {**dict.fromkeys(ZOOM,zoom.ROOT), **dict.fromkeys(atlas.JOBS,atlas.ROOT)}
CROPS = {"fresh":(0,0),"land":(1,0),"change":(0,1),"both":(1,1)}
MODULES = {"fresh":(0,0,0),**{k:v for k,v in atlas.JOBS.items() if atlas.ref(k)=="fresh"}}
OUTPUT = atlas.ROOT/"OVERNIGHT.md"


def contrasts(cells, axis):
    """Every pair differs in one switch. Do not average an incomplete design."""
    lookup = {v:k for k,v in cells.items()}
    width = len(next(iter(lookup)))
    require(len(cells)==len(lookup) and set(lookup)==set(product((0,1),repeat=width)),
            "Incomplete factorial design")
    return [(name,lookup[v[:axis]+(1,)+v[axis+1:]]) for name,v in cells.items() if not v[axis]]


def effect(pairs, values):
    if any(a not in values or b not in values for a,b in pairs):
        return "待验证"
    diffs = [values[b]-values[a] for a,b in pairs]
    return f"{mean(diffs):+.3f} [{min(diffs):+.3f}, {max(diffs):+.3f}]"


def transitions(counts, positive, pixels):
    """Compare one baseline and one trial. Each row is a matched image pair."""
    tp,fp,fn=counts.transpose(2,0,1)
    require(tp.shape==(len(positive),2) and np.all(tp+fn==positive[:,None]),
            "Inconsistent change labels")
    small=(positive>0)&(100*positive<=pixels)
    tiny=small&(1000*positive<=pixels)
    empty=positive==0
    hit=tp>0
    good=10*tp>=tp+fp+fn
    gained=small&~hit[:,0]&hit[:,1]
    lost=small&hit[:,0]&~hit[:,1]
    def diff(mask,flag):
        return int(flag[mask,1].sum()-flag[mask,0].sum())
    return dict(gained=int(gained.sum()),useful=int((gained&good[:,1]).sum()),
                lost=int(lost.sum()),miss=diff(small,~hit),tiny=diff(tiny,~hit),
                reached=diff(small,good),empty=diff(empty,fp>0),
                large=diff(empty,100*fp>=pixels[:,None]))


def checked(name,row,cache):
    root=ROOTS[name]
    require((root/f"{name}.train.done").is_file() and
            parse(root/name/"checked.json")["sha256"]==row["sha256"],"Unverified weights")
    for phase,metric in (("segment","satellite"),("change","small"),("legacy","det")):
        if metric not in row:
            continue
        require((root/f"{name}.{phase}.done").is_file(),"Incomplete phase")
        key=(name,phase,row["sha256"])
        if key not in cache:
            cache[key]=read_phase(name,phase,row["sha256"],root=root)
        require(all(row[k]==v for k,v in cache[key].items()),"Score disagreement")
    path=root/"scores"/name/"satellite.json"
    require(checksum(path)==parse(path.with_suffix(".checked.json"))["result"],"Changed scores")
    report=parse(path)
    main,groups,gold=masks(report,LABELS["satellite"])
    require(report["weight"]==row["sha256"] and main==row["satellite"] and
            main["n"]==1000 and len(groups)==79,"Wrong satellite evaluation")
    return groups,gold


def interval(v):
    return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"


def table(lines,headers,rows):
    lines.extend(["","| "+" | ".join(headers)+" |","|"+"---|"*len(headers)])
    for row in rows:
        require(len(row)==len(headers),"Table width mismatch")
        lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")


def report(rows,cache):
    now=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    lines=["# 4B 夜间实验对照","",f"北京时间 {now}。仅使用已核验的阶段，空缺项等待验证。",
           "A 批对照为 fresh，B 批对照为 fresh77。两批分别比较。各组均从 local 出发。",
           "重点七类为"+"、".join(FOCUS)+"。分割按新卫星原指令计算，边界容差为原图 2 像素。"]
    groups={}
    truth=None
    scores={}
    for name,r in rows.items():
        groups[name],gold=checked(name,r,cache)
        if truth is None:
            truth=gold
        require(truth==gold,"Different spatial truth")
        def focus(key):
            return 100*mean(r["satellite"]["classes"][k][key] for k in FOCUS)
        scores[name]=dict(miou=focus("iou"),edge=focus("edge"))
        if "small" in r:
            scores[name].update(small=r["small"]*100,miss=r["small_miss"])
    def fmt(r,k):
        return f"{100*r[k]:.3f}%" if k in r else "—"
    table(lines,["组别","七类 mIoU","七类边界 F1","十类 mIoU","小变化 IoU","完全漏检","极小全漏","原检测 F1@50"],
          [(n,f"{scores[n]['miou']:.3f}%",f"{scores[n]['edge']:.3f}%",fmt(r["satellite"],"macro"),
            fmt(r,"small"),r.get("small_miss","—"),r.get("tiny_miss","—"),fmt(r,"det")) for n,r in rows.items()])
    pairs=[("fresh77" if n.endswith("77") else "fresh",n) for n in rows if n not in ("fresh","fresh77")]
    require(all(a in rows for a,b in pairs),"Control not available")
    seg=paired_masks(groups,FOCUS,names=list(rows),contrasts=pairs)
    lines+=["## 相对同批对照的差值","",
            "单位为百分点。方括号为 95% 配对区间，按 79 个空间组或 3,964 对小变化重采样 2,000 次。"]
    cd=[n for n,r in rows.items() if "small" in r]
    deltas={}
    moves=[]
    if cd:
        c,pos,area=load_cases(cd,folders={n:ROOTS[n]/n for n in cd})
        small=(pos>0)&(100*pos<=area)
        require((len(pos),small.sum(),((pos>0)&(1000*pos<=area)).sum(),(pos==0).sum())==
                (22248,3964,803,12603),"Wrong evaluation strata")
        for ref in ("fresh","fresh77"):
            arms=[n for a,n in pairs if a==ref and n in cd]
            if not arms:
                continue
            subset=c[small][:,[cd.index(n) for n in [ref,*arms]]]
            ci=paired_iou(subset[:,:,0],subset.sum(2))
            for j,n in enumerate(arms,1):
                require(abs(ci[0][j]-(scores[n]["small"]-scores[ref]["small"]))<1e-8,"Small IoU mismatch")
                deltas[n]=interval([x[j] for x in ci])
                t=transitions(c[:,[cd.index(ref),cd.index(n)]],pos,area)
                require(t["miss"]==rows[n]["small_miss"]-rows[ref]["small_miss"] and
                        t["tiny"]==rows[n]["tiny_miss"]-rows[ref]["tiny_miss"],"Miss counts differ")
                moves.append((n,t["gained"],t["useful"],t["lost"],t["miss"],t["tiny"],t["reached"],t["empty"],t["large"]))
    table(lines,["组别","七类 mIoU","七类边界 F1","小变化 IoU"],
          [(n,interval(seg[n+" − "+a]["macro"]),interval(seg[n+" − "+a]["edge"]),deltas.get(n,"—")) for a,n in pairs])
    lines+=["## 找回质量和空标注响应","",
            "小变化正样本占图幅不超过 1%，极小变化不超过 0.1%。命中至少需要一个重合像素。",
            "前 3 列数量为图对数，后 5 列为相对对照的净增减。空标注中的预测需复核，变化以建设用地为主。"]
    table(lines,["组别","找回","其中 IoU ≥10%","丢失","全漏差","极小全漏差","达 10% 差","空图响应差","空图预测达 1% 差"],moves)
    lines+=["## 同一改动在不同组合中的表现","",
            "只比较 A 批。固定其他开关后对比开关前后，列出各组合的平均差值和 [最小值, 最大值]。"
            "这里的范围体现搭配差异，不是置信区间。正负方向不一致时应逐组查看。",
            "分数用百分点，全漏用图对数。每项指标等全部配对齐全才计算。"]
    effects=[]
    for cells,names in [(CROPS,("分割放大","变化放大")),(MODULES,("多类辅助","方向边界","小变化解码"))]:
        for axis,label in enumerate(names):
            switches=contrasts(cells,axis)
            effects.append((label,len(switches),*(effect(switches,{n:r[f] for n,r in scores.items() if f in r})
                                                  for f in ("miou","edge","small","miss"))))
    table(lines,["开关","所需配对","七类 mIoU","七类边界 F1","小变化 IoU","完全漏检"],effects)
    lines+=["## 七类边界 F1 差值（百分点）"]
    table(lines,["组别",*FOCUS],[(n,*(f"{100*(rows[n]['satellite']['classes'][k]['edge']-rows[a]['satellite']['classes'][k]['edge']):+.3f}"
                                      for k in FOCUS)) for a,n in pairs])
    lines+=["结果来自固定验证集。未校正多重比较与训练随机性，不能替代独立区域测试。"]
    return "\n".join(lines)+"\n"


def main(hours):
    cache={}
    previous=None
    deadline=time.monotonic()+hours*3600
    while True:
        try:
            reports={root:parse(root/"summary.json") for root in set(ROOTS.values())}
            available={n:reports[root]["rows"][n] for n,root in ROOTS.items()}
            rows={n:r for n,r in available.items() if "satellite" in r}
            if rows!=previous:
                atomic(OUTPUT,report(rows,cache))
                print(datetime.now().isoformat(),"verified segments",len(rows),"change",
                      sum("small" in r for r in rows.values()),flush=True)
                previous=rows
            if not hours or all(r["done"] for r in reports.values()):
                return
        except Exception:
            if not hours:
                raise
            traceback.print_exc()
        if time.monotonic()>=deadline:
            return
        time.sleep(180)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--hours",type=int,default=0)
    main(parser.parse_args().hours)
