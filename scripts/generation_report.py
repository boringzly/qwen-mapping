"""CPU-only, sealed summaries. No validation images or per-pair identifiers in server reports."""
from datetime import datetime
from pathlib import Path
import fcntl
import json
import re
import sys
import time

from scripts.refinement_report import CN,STATUS,check,digest,read,row,table
from scripts.joint_report import sealed
from scripts.generation_series import ROOT,GEN,GEN_PLAN,OLD,SERIES

PREV=Path("runs/joint-v1")
NAMES=dict(expanded="上轮 DINOv3 扩量",continued="原结构续训",combined="联合改进",
           draw="联合改进＋标签扩散",direct="联合改进＋直接预测",thaw="仅解冻两层",
           deep="解冻与深层融合",native="解冻、融合与高分辨率",mined="仅困难区域监督",
           onepass="整图直接预测",categorical="整图离散流生成",
           flow="对齐式整流流 · 固定引导",feedback="对齐式整流流 · 动态指令")


if SERIES=="holiday":
    labels=dict(major="七大类平衡",tiny="小变化召回",border="地类贴边",quiet="困难负样本",
                roads="道路中心线与路宽",balanced="小变化与误报联合",change_edge="变化贴边",joint="联合监督")
    NAMES.update({k+"_"+mode:v+" · "+NAMES[mode] for k,v in labels.items() for mode in OLD})


def state(key):
    p=ROOT/(key+".state")
    return p.read_text().strip() if p.exists() else "queued"


def steps(key,total):
    if (ROOT/(key+".train.done")).exists():
        return total
    path=ROOT/(key+".train.log")
    if path.exists():
        with path.open("rb") as f:
            f.seek(max(0,path.stat().st_size-65536))
            matches=re.findall(rb"'global_step/max_steps': '(\d+)/(\d+)'",f.read())
            if matches:
                current,n=map(int,matches[-1])
                check(n==total and current<=n)
                return current
    return 0


def collect(pin):
    check(digest(ROOT/"ready.json")==pin)
    plan=read(ROOT/"ready.json")
    prior=sealed(PREV,"expanded",plan["previous"])
    check(prior and digest(PREV/"expanded.audit.json")==plan["reference"]
          and prior["row"]["weights"]==plan["parent"])
    names,progress,reports,paired=[],{},{},{}
    for lane,arms in enumerate(plan["lanes"]):
        for k in arms:
            names.append(k)
            phase=state(k)
            result=sealed(ROOT,k,pin)
            if result:
                check(result["job"]==k and result["control"]=="expanded" and
                      result["weights"]=={"expanded":plan["parent"],k:result["row"]["weights"]}
                      and result["row"]["weights"]==read(ROOT/k/"checked.json")["sha256"])
                reports[k]=result
                phase="complete"
            elif phase=="complete":
                phase="scoring"
            progress[k]=dict(name=NAMES[k],gpu=lane,state=phase,step=steps(k,plan["steps"]),total=plan["steps"])
    sources=dict(reports)
    if OLD:
        check(digest(GEN/"ready.json")==plan["raster" if SERIES=="holiday" else "generation"]==GEN_PLAN)
        for k in OLD:
            ref=sealed(GEN,k,GEN_PLAN)
            if ref:
                check(ref["weights"]["expanded"]==plan["parent"] and
                      ref["row"]["weights"]==read(GEN/k/"checked.json")["sha256"])
                sources[k]=ref
    for a,b in plan["contrasts"]:
        if a not in sources or b not in sources:
            continue
        key=a+"--"+b
        result=sealed(ROOT,key,pin)
        if result:
            check(result["job"]==b and result["control"]==a and result["row"]==reports[b]["row"]
                  and result["weights"]=={k:sources[k]["row"]["weights"] for k in (a,b)})
            paired[key]=dict(left=a,right=b,effects=result["effects"],localization=result["localization"])
    lanes=[state("lane0"),state("lane1")]
    ready=(len(reports)==len(names) and len(paired)==len(plan["contrasts"]) and lanes==["complete"]*2)
    return dict(plan=pin,reference=plan["parent"],updated=datetime.now(CN).strftime("%Y-%m-%d %H:%M"),
                progress=progress,lanes=lanes,reports=reports,comparisons=paired,done=ready)


def publish(pin):
    data=collect(pin)
    content="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>4B 扩量续训</title>
<style>body{font:16px/1.6 system-ui;margin:4%;color:#16363c}table{border-collapse:collapse;width:100%}
td,th{padding:9px;border-bottom:1px solid #dde7ed;text-align:right}th{background:#165856;color:white}
td:first-child,th:first-child{text-align:left}</style><h1>4B 扩量续训与标签生成</h1>"""
    content+="<p>北京时间 "+data["updated"]+" 更新。各卡独立等待前序实验完成。仅展示已复核的结果。</p>"
    content+=table(["方案","显卡","阶段","步数"],[[v["name"],v["gpu"],STATUS.get(v["state"],v["state"]),
                    f'{v["step"]:,} / {v["total"]:,}'] for v in data["progress"].values()])
    arms={"expanded":read(PREV/"expanded.audit.json"),**data["reports"]}
    content+=table(["模型","七类 mIoU","边界 F1","变化 IoU","小变化 IoU","达标","全漏","预测为空","空白误报","检测 F1@50"],
                   [row(NAMES[k],v["row"]["satellite"],v["row"]["change"],v["row"]["detector"]) for k,v in arms.items()])
    for suffix,body in (("html",content+"</html>"),("json",json.dumps(data,ensure_ascii=False,allow_nan=False))):
        dest=ROOT/("status."+suffix)
        temp=dest.with_suffix("."+suffix+".tmp")
        temp.write_text(body,encoding="utf8")
        temp.replace(dest)
    print(data["updated"],data["lanes"],len(data["reports"]),len(data["comparisons"]),flush=True)
    return data["done"]


if __name__=="__main__":
    with (ROOT/"status.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for _ in range(10080 if SERIES=="holiday" else 3200):
            if (ROOT/"stop").exists() or publish(sys.argv[1]) or "--watch" not in sys.argv:
                break
            time.sleep(90)
