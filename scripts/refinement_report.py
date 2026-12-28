"""Offline server report. Publish metrics only after checking independent audit seals."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path("runs/refinement-v1")
NIGHT = Path("runs/ablation-v1")
PREVIOUS = Path("runs/maps-v1/evidence-audit")
ARMS = {ROOT:("context_3ep","refined_3ep"),NIGHT:("map_3ep","candidate_3ep")}
NAMES = dict(rgb_context="上轮上下文",rgb_aligned="上轮同位置",context_3ep="原结构续训",
             refined_3ep="双分支",map_3ep="仅地图融合",candidate_3ep="仅小变化分支")
PINS = {"rgb_context":"a09864aff6a6530c967db6d680396e278ea274c1a1b888fa177b79a94f485d7d",
        "rgb_aligned":"1e6fb23953f71b23ac11db1e909697f1ce38ad8f8947a0d6190d26fd72364207"}
STATUS = dict(waiting="等待上一组",train="训练",segment="分割验证",change="变化验证",legacy="目标检测验证",
              complete="完成",scoring="复核",incomplete="中断",paused="暂停",blocked="未满足启动条件")
CN = timezone(timedelta(hours=8))


def check(ok):
    if not ok:
        raise ValueError("Different model, report or sample set")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def publish(name,data):
    path = ROOT/name
    tmp = path.with_suffix(".part")
    tmp.write_text(data,encoding="utf8")
    tmp.replace(path)


def progress(root,i,k):
    lane = (root/f"lane{i}.state").read_text().strip()
    flag = root/(k+".state")
    if lane=="running" and flag.exists():
        lane = flag.read_text().strip()
    step = 0
    path = root/(k+".train.log")
    if (root/(k+".train.done")).exists():
        step = 13584
    elif path.exists():
        with path.open("rb") as stream:
            stream.seek(max(0,path.stat().st_size-65536))
            found = re.findall(rb"'global_step/max_steps': '(\d+)/13584'",stream.read())
            if found:
                step = int(found[-1])
    return [NAMES[k],i,STATUS.get(lane,lane),f"{step:,} / 13,584"]


def row(name,seg,change,det):
    a = change["areas"]["small"]
    check(a["n"]==3964 and det["n"]==2784 and seg["n"]==1000)
    return [name,*[f"{v:.2%}" for v in [*seg["seven"],change["cd"],change["small"]]],
            a["half"],change["small_miss"],change["blank"],change["any_empty"],f'{det["f1"]:.2%}']


def table(head,values):
    def cells(items,tag):
        return "<tr>"+"".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in items)+"</tr>"
    return ("<table><thead>"+cells(head,"th")+"</thead><tbody>"+
            "".join(cells(v,"td") for v in values)+"</tbody></table>")


def report():
    scores,experts,progresses,links = [],[],[],{}
    done = True
    for root,arms in ARMS.items():
        ready = digest(root/"ready.json")
        plan = read(root/"ready.json")
        check(plan["controls"]==PINS and plan["steps"]==13584 and list(sorted(plan["plans"]))==sorted(arms))
        for i,k in enumerate(arms):
            progresses.append(progress(root,i,k))
        paired = root/"paired.verified.json"
        if paired.exists():
            check(read(paired)==dict(plan=ready,sha=digest(root/"paired.audit.json")))
        else:
            done = False
        keys = (*PINS,*arms) if root==ROOT else arms
        for k in keys:
            if k in PINS:
                src,ref = PREVIOUS/(k+".json"),PINS[k]
            else:
                marker = root/(k+".verified.json")
                if not marker.exists():
                    done = False
                    continue
                check(read(marker)["plan"]==ready)
                src,ref = root/(k+".audit.json"),read(marker)["sha"]
            check(digest(src)==ref)
            links[k] = ref
            info = read(src)["rows"][k]
            scores.append(row(NAMES[k],info["satellite"],info["change"],info["detector"]))
            stamp = root/"expert"/(k+".verified.json")
            if not stamp.exists():
                done = False
                continue
            f = root/"expert"/(k+".json")
            check(digest(f)==read(stamp)["sha"])
            e = read(f)
            check(e["source"]==ref and e["weights"]==info["weights"] and sum(e["routes"])==22248)
            for arm,label in (("vote","专家表决"),("rescue","表决加补检")):
                experts.append(row(NAMES[k]+" · "+label,e["segment"],e[arm]["change"],e["detector"]))
    now = datetime.now(CN).strftime("%Y-%m-%d %H:%M")
    head = ["方案","七类 mIoU","边界 F1","变化 IoU","小变化 IoU","达标对数","全漏对数","其中预测为空","空白误报","检测 F1@50"]
    sheet = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>千问 4B 实验进度</title>
<style>body{font:16px/1.65 system-ui,sans-serif;color:#173443;margin:4%;background:#fafcfd}h2{color:#116259}
table{width:100%;border-collapse:collapse;background:white}td,th{text-align:right;padding:10px;border-bottom:1px solid #dde7ed}
td:first-child,th:first-child{text-align:left}th{background:#104f63;color:white}tbody tr:hover{background:#e2f4f0}</style>
<h1>千问 4B 遥感解译实验</h1>"""
    sheet += f"<p>北京时间 {now} 更新。每组从同一上下文权重出发，再训练两轮。表中只展示复核通过的结果。</p>"
    sheet += table(["实验","显卡","阶段","更新步数"],progresses)
    sheet += "<h2>单模型验证</h2>"+table(head,scores)+"<h2>同一权重与外部专家联合</h2>"
    sheet += table(head,experts) if experts else "<p>等待专家联合复算。</p>"
    sheet += "<p>卫星 500 幅、1,000 条指令。变化 22,248 对，其中小变化 3,964 对，单对 IoU 达到 50% 计为达标。补检为独立诊断实验。</p></html>"
    publish("status.html",sheet)
    publish("status.json",json.dumps(dict(updated=now,complete=done,progress=progresses,headers=head,
            scores=scores,experts=experts,sources=links),ensure_ascii=False,allow_nan=False))
    print(now,len(scores),len(experts),done,flush=True)
    return done


if __name__=="__main__":
    for _ in range(1800 if "--watch" in sys.argv else 1):
        if (ROOT/"stop").exists() or report() or "--watch" not in sys.argv:
            break
        time.sleep(90)
