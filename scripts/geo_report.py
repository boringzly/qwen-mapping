"""Workspace-independent offline summary. Only aggregate verified results leave the evaluator."""
from datetime import datetime
import fcntl
import json
from pathlib import Path
import re
import sys
import time

from scripts.refinement_report import CN, STATUS, check, digest, read, row, table

ROOT = Path("runs/geo-v1")
PIN = "c116dbb74ccdcb3ae2e4f56748a9f492b28200ffbe07325cb00fcf113a9b132f"
BASE = Path("runs/ablation-v1/map_3ep.audit.json")
NAMES = dict(map_3ep="三轮地图融合",map_4ep="四轮地图融合",geo_4ep="四轮卫星编码器与补检")
ARMS = ("map_4ep","geo_4ep")


def progress(i,k):
    state = (ROOT/f"lane{i}.state").read_text().strip()
    if state=="running" and (ROOT/f"{k}.state").exists():
        state = (ROOT/f"{k}.state").read_text().strip()
    step = 0
    log = ROOT/f"{k}.train.log"
    if (ROOT/f"{k}.train.done").exists():
        step = 6792
    elif log.exists():
        with log.open("rb") as stream:
            stream.seek(max(0,log.stat().st_size-65536))
            found = re.findall(rb"'global_step/max_steps': '(\d+)/6792'",stream.read())
            if found:
                step = int(found[-1])
    return [NAMES[k],i,STATUS.get(state,state),f"{step:,} / 6,792"]


def collect():
    plan = ROOT/"ready.json"
    check(digest(plan)==PIN and digest(BASE)==read(plan)["reference"])
    rows = {"map_3ep":read(BASE)["rows"]["map_3ep"]}
    check(rows["map_3ep"]["weights"]==read(plan)["init"])
    changes = []
    complete = False
    for key in (*ARMS,"paired"):
        stamp = ROOT/f"{key}.verified.json"
        if not stamp.exists() or (key=="paired" and len(rows)<3):
            continue
        file = ROOT/f"{key}.audit.json"
        check(read(stamp)==dict(plan=PIN,sha=digest(file)))
        rec = read(file)
        a,b = ARMS if key=="paired" else ("map_3ep",key)
        check(rec["plan"]==PIN and rec["control"]==a and rec["job"]==b and rec["rows"][a]==rows[a])
        if key=="paired":
            check(rec["rows"][b]==rows[b])
            complete = True
        else:
            rows[b] = rec["rows"][b]
            check(rows[b]["weights"]==read(ROOT/b/"checked.json")["sha256"])
        e = rec["effects"]
        c = e["change"]
        changes.append([NAMES[b]+" 相对 "+NAMES[a],*[f"{v[0]:+.2f}" for v in
                        (e["satellite"]["macro"],e["satellite"]["edge"],c["all"],c["small"])],
                        c["transition"]["gain"][0],c["transition"]["loss"][0],
                        c["empty"]["added"],c["empty"]["removed"],c["fp_delta"]["fp"]])
    scores = [row(NAMES[k],v["satellite"],v["change"],v["detector"]) for k,v in rows.items()]
    return dict(updated=datetime.now(CN).strftime("%Y-%m-%d %H:%M"),complete=complete,plan=PIN,
                progress=[progress(i,k) for i,k in enumerate(ARMS)],scores=scores,changes=changes,
                headers=["方案","七类 mIoU","边界 F1","变化 IoU","小变化 IoU","达标对数","全漏对数",
                         "其中预测为空","空白误报","检测 F1@50"],
                delta=["比较","七类","边界","变化","小变化","找回","新增全漏","新增空白误报","消除空白误报","误报像素净增"])


def report():
    data = collect()
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>4B 第四轮进度</title>
<style>body{font:16px/1.6 system-ui;margin:4%;color:#16363c}table{border-collapse:collapse;width:100%}
td,th{padding:10px;border-bottom:1px solid #dde7ed;text-align:right}th{background:#165856;color:white}
td:first-child,th:first-child{text-align:left}h2{color:#165856}</style><h1>4B 第四轮 · 卫星编码器与小变化补检</h1>"""
    html += f'<p>北京时间 {data["updated"]} 更新。两组使用相同的三轮地图融合权重和 37,000 条训练指令。</p>'
    html += table(["实验","卡号","阶段","步数"],data["progress"])
    html += "<h2>已复核的验证结果</h2>"+table(data["headers"],data["scores"])
    html += "<p>小变化共 3,964 对，单对 IoU 达到 50% 计为达标。空白误报按 12,603 对空标注影像统计。</p>"
    html += "<h2>精度差和逐对得失</h2><p>前四列为百分点，找回和新增全漏按小变化影像对统计。</p>"
    html += table(data["delta"],data["changes"]) if data["changes"] else "<p>等待完整评测及两次复算。</p>"
    for name,body in (("status.html",html+"</html>"),("status.json",json.dumps(data,ensure_ascii=False,allow_nan=False))):
        tmp = ROOT/(name+".tmp")
        tmp.write_text(body,encoding="utf8")
        tmp.replace(ROOT/name)
    print(data["updated"],len(data["scores"]),data["complete"],flush=True)
    return data["complete"]


if __name__=="__main__":
    with (ROOT/"status.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for _ in range(960):
            if (ROOT/"stop").exists() or report() or "--watch" not in sys.argv:
                break
            time.sleep(90)
