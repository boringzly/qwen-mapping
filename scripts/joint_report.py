"""Publish local summaries from sealed joint-v1 comparisons without exposing samples."""
from datetime import datetime
import fcntl
import json
from pathlib import Path
import re
import sys
import time

from scripts.refinement_report import CN, STATUS, check, digest, read, row, table

ROOT=Path("runs/joint-v1")
PREV=Path("runs/geo-v1")
PIN="b85bac433dc97811adb50570dafb0995317c26d9d137eb39ac3bf3ad0f75202c"
NAMES=dict(sat="联合与 DINOv3",both="联合",expanded="联合与 DINOv3 扩量",
           replay="联合与 DINOv3 重复",words="语义与同义指令",video="双时相联合编码",
           semantic="地类语义解码",ssl="联合与 SSL4EO",freq="双时相与频域对齐",
           satfreq="DINOv3 扩量与频域对齐",map_4ep="第四轮地图融合",geo_4ep="第四轮卫星与补检")


def phase(k):
    f=ROOT/(k+".state")
    return f.read_text().strip() if f.exists() else "queued"


def steps(k,n):
    if (ROOT/f"{k}.train.done").exists():
        return n
    f=ROOT/f"{k}.train.log"
    if f.exists():
        with f.open("rb") as stream:
            stream.seek(max(0,f.stat().st_size-65536))
            hits=re.findall(rb"'global_step/max_steps': '(\d+)/(\d+)'",stream.read())
            if hits:
                value,end=map(int,hits[-1])
                check(end==n and 0<=value<=n)
                return value
    return 0


def sealed(root,key,plan):
    seal=root/(key+".verified.json")
    if not seal.exists():
        return None
    report=root/(key+".audit.json")
    stamp=read(seal)
    check(stamp==dict(sha=digest(report),plan=plan))
    v=read(report)
    check(v["plan"]==plan)
    return v


def collect():
    path=ROOT/"ready.json"
    check(digest(path)==PIN)
    plan=read(path)
    controls=sealed(PREV,"paired",plan["control"])
    links={}
    if controls:
        links.update({k:v["weights"] for k,v in controls["rows"].items()})
    results,progress,tests={},{},{}
    lanes=[phase("lane"+str(i)) for i in (0,1)]
    for lane,names in enumerate(plan["lanes"]):
        for k in names:
            limit=plan["steps"][k]
            p=phase(k)
            info=sealed(ROOT,k,PIN)
            if info:
                w=info["row"]["weights"]
                check(info["job"]==k and w==read(ROOT/k/"checked.json")["sha256"] and
                      info["weights"]=={a:links[a] for a in ("map_4ep","geo_4ep")}|{k:w})
                links[k]=w
                results[k]=info
                p="complete"
            elif p=="complete":
                p="scoring"
            progress[k]=dict(state=p,name=NAMES[k],gpu=lane,step=steps(k,limit),total=limit)
    for a,b in plan["contrasts"]:
        if a in results and b in results:
            info=sealed(ROOT,a+"--"+b,PIN)
            if info:
                check(info["job"]==b and info["weights"]=={k:links[k] for k in (a,b)}
                      and info["row"]==results[b]["row"])
                tests[a+"--"+b]=dict(left=a,right=b,effects=info["comparisons"][a]["effects"])
    done=(len(tests)==len(plan["contrasts"]) and len(results)==len(plan["steps"]) and lanes==["complete"]*2)
    return dict(plan=PIN,updated=datetime.now(CN).strftime("%Y-%m-%d %H:%M"),lanes=lanes,progress=progress,
                reports=results,comparisons=tests,done=done,reference=links)


def report():
    data=collect()
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>4B 联合实验</title>
<style>body{font:16px/1.6 system-ui;margin:4%;color:#16363c}table{border-collapse:collapse;width:100%}
td,th{padding:9px;border-bottom:1px solid #dde7ed;text-align:right}th{background:#165856;color:white}
td:first-child,th:first-child{text-align:left}h2{color:#165856}</style><h1>4B 语义与双时相联合实验</h1>"""
    html+=f'<p>北京时间 {data["updated"]} 更新。前两组完成评测和复核后自动接续。当前只显示已复核的成绩。</p>'
    html+=table(["方案","显卡","阶段","步数"],[[x["name"],x["gpu"],STATUS.get(x["state"],x["state"]),
                 f'{x["step"]:,} / {x["total"]:,}'] for x in data["progress"].values()])
    results=[]
    for k in ("map_4ep","geo_4ep"):
        if k in data["reference"]:
            r=read(PREV/"paired.audit.json")["rows"][k]
            results.append(row(NAMES[k],r["satellite"],r["change"],r["detector"]))
    for k,v in data["reports"].items():
        r=v["row"]
        results.append(row(NAMES[k],r["satellite"],r["change"],r["detector"]))
    html+="<h2>同一验证集的精度</h2>"+table(["方案","七类 mIoU","边界 F1","变化 IoU","小变化 IoU",
            "达标对数","全漏对数","其中预测为空","空白误报","检测 F1@50"],results)
    for name,content in (("status.html",html+"</html>"),("status.json",json.dumps(data,ensure_ascii=False,allow_nan=False))):
        tmp=ROOT/(name+".tmp")
        tmp.write_text(content,encoding="utf8")
        tmp.replace(ROOT/name)
    print(data["updated"],data["lanes"],len(data["reports"]),len(data["comparisons"]),data["done"],flush=True)
    return data["done"]


if __name__=="__main__":
    with (ROOT/"status.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for _ in range(2920):
            if (ROOT/"stop").exists() or report() or "--watch" not in sys.argv:
                break
            time.sleep(90)
