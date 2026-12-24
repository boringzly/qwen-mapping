"""Publish aggregate metrics only after verification. Private examples stay under runs/."""
from datetime import datetime, timedelta, timezone
import json
import sys
import time
import traceback

import numpy as np

from scripts.dashboard import DEST, render
from scripts.extension_eval import LABELS
from scripts.extension_scores import masks, paired_masks
from scripts.native_report import table
from scripts.night import atomic, checksum, parse, require
from scripts.night_analysis import load_cases, paired_iou
from scripts.refine import ROOT, PREVIOUS, PARENTS, PILOT, STEPS
from scripts.weekend_report import read_phase
from scripts.weekend_results import gallery

PANEL = "5ceaa14cc430d162176451f03eef235a107a23cbab4cb4e6e5353a492cfc01a0"
COLUMNS = ("macro","edge","small","precision","recall","miss","tiny_miss","empty","routed")
FIELDS = ("cd","small","small_precision","small_recall","small_miss","tiny","tiny_miss","empty")
ARMS_ORDER = ("control","loss","refined")


def progress(name,total,*,root=None):
    root = ROOT if root is None else root
    step = 0
    state = root/(name+".state")
    log = root/name/"logging.jsonl"
    status = state.read_text().strip() if state.exists() else "queued"
    if log.exists():
        for line in reversed(log.read_text().splitlines()):
            if "global_step/max_steps" in line and line.endswith("}"):
                step = int(json.loads(line)["global_step/max_steps"].split("/")[0])
                break
    if (root/(name+".train.done")).exists():
        step = total
        if status=="train":
            status = "trained"
    return dict(state=status,step=step,total=total)


def panel_result(name,row,*,root=None):
    root = ROOT if root is None else root
    if not (root/(name+".panel.done")).exists():
        return
    path = root/(name+".panel.json")
    require(checksum(path)==path.with_suffix(".sha256").read_text(),"Panel changed")
    r = parse(path)
    require(r["sha256"]==row["sha256"] and r["panel"]==PANEL,"Unmatched panel")
    row.update({k:r[k] for k in COLUMNS})
    row["state"] = "complete"


def get_phase(cache,root,name,phase,sha):
    key = (root,name,phase,sha)
    if key not in cache:
        cache[key] = read_phase(name,phase,sha,root=root)
    return cache[key]


def snapshot(cache):
    short,rows = {},{}
    expanded = any((ROOT/f"sides{i}.queued").exists() for i in range(2))
    arms = (*ARMS_ORDER,"sides") if expanded else ARMS_ORDER
    cutoff = (ROOT/"pause-full").exists()
    extra = cutoff or any(ROOT.glob("*-pilot_sides.panel.done"))
    for parent,sha in PARENTS.items():
        base = dict(sha256=sha,state="parent",step=0,total=0)
        row = rows[parent] = base.copy()
        for phase in ("segment","change","legacy"):
            row.update(get_phase(cache,PREVIOUS,parent,phase,sha))
        short[parent] = base.copy()
        short[parent]["state"] = progress(parent,0)["state"]
        panel_result(parent,short[parent])
        for arm in (arms if extra else ("control","refined")):
            name = parent+"-pilot_"+arm
            r = short[name] = progress(name,PILOT)
            if (ROOT/(name+".train.done")).exists():
                r.update(parse(ROOT/name/"checked.json"))
                panel_result(name,r)
        for arm in arms:
            name = parent+"-"+arm
            r = rows[name] = progress(name,STEPS)
            if cutoff and arm in ("loss","sides") and not (ROOT/(name+".plan.json")).exists():
                r["state"] = "paused"
                continue
            if not (ROOT/(name+".train.done")).exists():
                continue
            r.update(parse(ROOT/name/"checked.json"))
            for phase in ("segment","change","legacy"):
                if (ROOT/(name+"."+phase+".done")).exists():
                    r.update(get_phase(cache,ROOT,name,phase,r["sha256"]))
    finished = all((ROOT/f"lane{i}.finished").exists() for i in range(2))
    if expanded:
        finished = finished and all((ROOT/f"sides{i}.finished").exists() for i in range(2))
    if cutoff:
        finished = all((ROOT/f"cutoff{i}.finished").exists() for i in range(2))
    done = finished and all("small" in r or r["state"]=="deferred" for r in short.values()) and all(
        r["state"] in ("parent","complete") and all(k in r for k in ("satellite","small","det"))
        for r in rows.values())
    return dict(done=done,finished=finished,cutoff=cutoff,short=short,rows=rows)


def overlap_levels(counts):
    """Cumulative per-pair overlap tests on nonempty change labels."""
    hit,fp,fn = counts.transpose(2,0,1)
    union = hit+fp+fn
    require(((hit+fn)>0).all(),"Overlap requires positive pairs")
    return (hit>0,10*hit>=union,4*hit>=union,2*hit>=union)


def review_counts(levels,empty_fp,area,i):
    return dict(overlap=[int(test[:,i].sum()) for test in levels],
                any_empty=int((empty_fp>0).sum()),
                medium_empty=int((1000*empty_fp>=area).sum()),
                large_empty=int((100*empty_fp>=area).sum()))


def review_budget(counts,pos,area,budgets=(5000,8000,10000)):
    """Order by predicted area only. Ground truth is used after the queue is frozen."""
    tp,fp,fn = counts.T
    fraction = (tp+fp)/area
    order = np.argsort(-fraction,kind="stable")
    available = int((fraction>0).sum())
    small = (pos>0)&(100*pos<=area)
    summary = {}
    for limit in budgets:
        idx = order[:min(available,limit)]
        summary[str(limit)] = dict(
            reviewed=len(idx),small_hit=int((small[idx] & (tp[idx]>0)).sum()),
            small_10=int((small[idx] & (10*tp[idx]>=(tp+fp+fn)[idx])).sum()),
            big_hit=int((~small[idx] & (tp[idx]>0)).sum()),empty=int((pos[idx]==0).sum()))
    return available,summary


def comparisons(rows,cache,*,root=None,contrasts=(),filename="private-refine.json",references=None):
    """Pair all available evaluated models by ground truth. Rebuild when a new model is ready."""
    root = ROOT if root is None else root
    names = [k for k,r in rows.items() if "cd" in r]
    references = references or {}
    key = (root,filename,tuple(contrasts),tuple(references.items()),tuple((k,rows[k]["sha256"]) for k in names))
    if key in cache:
        return cache[key]
    folders = {k:references.get(k,PREVIOUS if k in PARENTS else root)/k for k in names}
    counts,pos,area = load_cases(names,folders=folders)
    hit,fp,fn = counts.transpose(2,0,1)
    small = (pos>0)&(100*pos<=area)
    empty = pos==0
    levels = overlap_levels(counts[small])
    out = {}
    groups,gold = {},{}
    for i,k in enumerate(names):
        require("satellite" in rows[k],"Change before segmentation")
        source = folders[k].parent/"scores"/k/"satellite.json"
        main,groups[k],truth = masks(parse(source),LABELS["satellite"])
        require(gold.setdefault("truth",truth)==truth and main==rows[k]["satellite"],"Satellite mismatch")
        out[k] = review_counts(levels,fp[empty,i],area[empty],i)
        out[k].update(fp=int(fp[:,i].sum()), empty_fp=int(fp[empty,i].sum()), small_fp=int(fp[small,i].sum()))
        out[k]["nonempty"],out[k]["budget"] = review_budget(counts[:,i],pos,area)
        require(out[k]["overlap"][0]+rows[k]["small_miss"]==int(small.sum()),"Inconsistent hit count")
    pairs = [(a,b) for a,b in contrasts if a in names and b in names]
    for parent in PARENTS:
        control,loss,refined = [parent+"-"+arm for arm in ARMS_ORDER]
        pairs.extend((a,b) for a,b in [(parent,control),(parent,loss),(parent,refined),
                                       (control,loss),(control,refined),(loss,refined)] if a in names and b in names)
        sides = parent+"-sides"
        if sides in names:
            pairs.extend([(parent,sides),(refined,sides)])
    delta = paired_masks(groups,LABELS["satellite"],names=names,contrasts=pairs) if pairs else {}
    for a,b in pairs:
        i,j = names.index(a),names.index(b)
        r = delta[b+" − "+a]
        old,new = hit[small,i]>0,hit[small,j]>0
        recovered = [int((~old & test[:,j]).sum()) for test in levels]
        r.update(gained=recovered[0],lost=int((old&~new).sum()),recovered=recovered)
        ci = paired_iou(hit[small][:,[i,j]],(hit+fp+fn)[small][:,[i,j]])
        r["small"] = [float(x[1]) for x in ci]
        require(abs(r["small"][0]-100*(rows[b]["small"]-rows[a]["small"]))<1e-8,
                "Paired estimates disagree")
    models = [k for k in names if k not in PARENTS and k not in references]
    digest = gallery(rows,names,counts,root=root,models=models,filename=filename) if models else None
    cache[key] = dict(detail=out,delta=delta,gallery=digest)
    return cache[key]


def markdown(data, *, title="4B 分割边界和小变化对照"):
    rows = {k:v for k,v in data["rows"].items() if v["state"] in ("parent","complete")}
    blocks = ["# "+title]
    if data.get("short"):
        blocks += ["## 160 步独立短测",
            table(["模型","新卫星 IoU","边界 F1","小变化 IoU","精确率","召回率","零命中 / 224",
                   "极小零命中 / 96","空图面积","正确路由 / 584"],
                  [[k,*[r[f] for f in COLUMNS]] for k,r in data["short"].items() if "small" in r])]
    if data["done"] or (data.get("finished") and data.get("cutoff")):
        blocks += ["## 正式验证",
            table(["模型","新卫星 IoU","边界 F1","原卫星 IoU","边界 F1","航空 IoU","边界 F1","旧检测 F1"],
                  [[k,*[r[g][f] for g in ("satellite","broad","aerial") for f in ("macro","edge")],r["det"]]
                   for k,r in rows.items()]),
            table(["模型","变化 IoU","小变化 IoU","精确率","召回率","零命中 / 3964","极小 IoU","零命中 / 803",
                   "空图面积","空图预测 ≥1% / 12603"],
                  [[k,*[r[f] for f in FIELDS],data["detail"][k]["large_empty"]] for k,r in rows.items()]),
            "## 线索命中与范围质量",
            "前四列按 3,964 对小变化逐对统计，后三列按 12,603 对空标注的预测面积统计。各列为累计图对数，不能相加。"
            "空标注中的预测需人工核实，不能直接认定为误报。",
            table(["模型","任意重合","IoU ≥10%","IoU ≥25%","IoU ≥50%","空图有响应","空图 ≥0.1%","空图 ≥1%"],
                  [[k,*r["overlap"],r["any_empty"],r["medium_empty"],r["large_empty"]]
                   for k,r in data["detail"].items() if k in rows]),
            "下表限定在原先完全漏检、本次至少命中一个标注像素的图对内。差值方向为前者相对后者。",
            table(["对比","新增命中","其中 IoU ≥10%","其中 IoU ≥25%","其中 IoU ≥50%"],
                  [[k,*r["recovered"]] for k,r in data["delta"].items()]),
            "## 相同复核量下的模拟",
            "在全部 22,248 对中，排除预测为空的影像对，按预测变化面积占图幅比例降序排列，同分沿用验证顺序。"
            "截取队列后再对照标注。未用真值排序，未修改掩膜阈值。小变化与较大变化命中均要求至少一个标注像素重合。"
            "这只是按图对计的模拟，未实测人工耗时，不能推算其他地区的误报率。",
            table(["队列上限","模型","全部有提示","模拟入选","小变化命中","其中 IoU ≥10%","较大变化命中","空标注"],
                  [[limit,k,r["nonempty"],*[r["budget"][str(limit)][field] for field in
                        ("reviewed","small_hit","small_10","big_hit","empty")]]
                   for limit in (5000,8000,10000) for k,r in data["detail"].items() if k in rows]),
            "## 配对差值",
            "差值为百分点，括号内为配对重采样 2,000 次的 95% 区间。分割按 79 个空间组，变化按图对重采样。",
            table(["对比","新卫星 IoU","新边界 F1","小变化 IoU","新增命中","失去命中"],
                  [[k,*[f"{r[f][0]:+.3f} ({r[f][1]:+.3f}, {r[f][2]:+.3f})" for f in ("macro","edge","small")],
                    r["gained"],r["lost"]] for k,r in data["delta"].items()])]
    return "\n\n".join(blocks)+"\n"


def publish(cache):
    path = DEST/"index.html"
    html = path.read_text(encoding="utf8")
    require("data:image/" not in html and 'id="private-review"' not in html,"Private dashboard")
    d = json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    require(d["weekend"]["finished"],"Previous study incomplete")
    data = snapshot(cache)
    for name,sha in PARENTS.items():
        ref = d["weekend"]["rows"][name]
        require(ref["sha256"]==sha and all(data["rows"][name][k]==ref[k] for k in (*FIELDS,"satellite")),
                "Parent result mismatch")
    data.update(comparisons(data["rows"],cache))
    d["refine"] = data
    d["updated"] = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    if all("small" in r or r["state"]=="deferred" for r in data["short"].values()):
        atomic(ROOT/"RESULTS.md",markdown(data))
    atomic(ROOT/"summary.json",json.dumps(data,ensure_ascii=False,allow_nan=False))
    atomic(path,render(d))
    print(d["updated"],[(k,r["state"],r["step"]) for k,r in {**data["rows"],**data["short"]}.items()
                        if r["state"] not in ("queued","complete")],flush=True)
    return data["done"] or (data.get("cutoff") and data["finished"])


if __name__=="__main__":
    cache = {}
    if "--watch" not in sys.argv:
        publish(cache)
    else:
        for _ in range(2160):
            try:
                if publish(cache):
                    break
            except Exception:
                traceback.print_exc()
            time.sleep(60)
