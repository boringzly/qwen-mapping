"""Offline comparison of the verified models, including held-out class queries."""
from html import escape

from scripts.night import BASE, FLAGS, OUT, atomic, parse, reference, summary
from scripts.ratio_data import require


LABELS = dict(full768="原 768", equal="正负 1:1", double="正负 2:1", match="局部匹配",
              detail="细节门控", presence="整图监督", deep="视觉 8 层", temporal="匹配＋整图",
              combined="匹配＋整图＋细节")


def row(name):
    folder = BASE if name == "full768" else OUT/name
    def load(phase):
        path = reference(phase) if folder == BASE else folder/phase/"result.json"
        return parse(path)
    report, legacy = load("change"), load("legacy")
    change = report["metrics"]["change/default"]
    areas = report["change_by_area"]
    tasks = legacy["metrics"]
    q = parse(folder/"query-check.json")
    require(q["seed"] == 42 and q["size"] == 768 and q["threshold"] == .3, "Query protocol changed")
    for source, count in [("segment/3", 400), ("detect/22", 176), ("detect/11", 1)]:
        s = q["sources"][source]
        require(s["pairs"] == s["wins"]+s["ties"]+s["losses"] == count, "Query counts changed")
    seg, det = (q["sources"][k] for k in ("segment/3", "detect/22"))
    return dict(
        change=change["foreground_iou"], precision=change["tp"]/max(1, change["tp"]+change["fp"]),
        recall=change["tp"]/(change["tp"]+change["fn"]), false=change["empty_false_pixel_rate"],
        small=areas["cd/le_1pct"]["foreground_iou"], large=areas["cd/gt_1pct"]["foreground_iou"],
        false_n=areas["cd/empty"]["fp_ge_1pct"], seg=tasks["segment/default"]["foreground_iou"],
        old=tasks["change/default"]["foreground_iou"], det=tasks["detect/default"]["f1_at_50"],
        wind=legacy["by_source"]["detect/default/12"]["f1_at_50"],
        water=legacy["by_source"]["segment/default/35"]["foreground_iou"],
        seg_q=seg["matched"], seg_swap=seg["swapped"], seg_wins=seg["wins"],
        det_q=det["matched"], det_swap=det["swapped"], det_wins=det["wins"],
    )


SECTIONS = [
    ("新变化验证", "22,248 对影像 · 小面积组的真值占图幅不超过 1%。误报率按负样本总像素计算，最后一列统计误报面积达到图幅 1% 的负样本数，共 12,603 对。",
     dict(change="变化 IoU", precision="精确率", recall="召回率", small="小面积 IoU", large="大面积 IoU",
          false="负图误报率 ↓", false_n="误报 ≥1% ↓")),
    ("原三任务验证", "9,412 条指令 · 原变化集只有正样本。水体和风机为各自任务的子集。",
     dict(seg="分割 IoU", water="水体 IoU", old="变化 IoU", det="检测 F1", wind="风机 F1")),
    ("同图换指令", "每图查询两个类别，比较对应真值与互换真值的表现。分割使用 400 张全分类影像，检测使用 176 张汽车与井盖影像。胜出表示对应分高于交换分。交换分只作诊断。",
     dict(seg_q="分割对应", seg_swap="分割交换", seg_wins="分割胜出", det_q="检测对应",
          det_swap="检测交换", det_wins="检测胜出")),
]


def render(rows):
    def table(title, note, columns):
        headers = "".join(f"<th>{label}</th>" for label in columns.values())
        body = []
        for name, values in rows.items():
            cells = []
            for k in columns:
                v = values[k]
                best = min if k in ("false", "false_n") else max
                highlight = "swap" not in k and v == best(r[k] for r in rows.values())
                style = ' class="best"' if highlight else ""
                value = f"{v:,}" if isinstance(v, int) else f"{v:.3%}"
                cells.append(f"<td{style}>{value}</td>")
            label = escape(LABELS[name])
            body.append(f'<tr><th scope="row">{label}<small>{name}</small></th>{"".join(cells)}</tr>')
        return (f'<section><h2>{title}</h2><p>{note}</p><div><table><thead><tr><th>模型</th>{headers}'
                f'</tr></thead><tbody>{"".join(body)}</tbody></table></div></section>')
    cards = []
    for metric, label in [("change", "新变化 IoU"), ("false", "负图误报率"), ("det", "原检测 F1")]:
        name = (min if metric == "false" else max)(rows, key=lambda n: rows[n][metric])
        value = rows[name][metric]
        diff = (value-rows["full768"][metric])*100
        cards.append(f"<article>{label}<strong>{value:.2%}</strong>{LABELS[name]}　{diff:+.2f} 个百分点</article>")
    tabs = "".join(f'<input type="radio" name="tab" id="t{i}" {"checked" if i==0 else ""}>'
                   f'<label for="t{i}">{s[0]}</label>' for i, s in enumerate(SECTIONS))
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>遥感联合解译 · 4B 模型对照</title>
<style>
body{background:#f2f5f3;color:#163337;margin:0;font:15px/1.55 system-ui,"Microsoft Yahei",sans-serif}
main{max-width:1170px;margin:auto;padding:36px 4%}header,small,p,footer{color:#50696a}
header{letter-spacing:.09em;font-weight:650}h1{font-size:clamp(25px,4vw,39px);margin:.25em 0}
aside{display:flex;gap:14px;margin:24px 0 32px;flex-wrap:wrap}
article,section{background:white;padding:22px;border-radius:14px;border:1px solid #dbe4df}
article{flex:1;min-width:205px;font-size:14px}strong{display:block;font-size:32px;color:#006957}
section{display:none;margin-top:14px}h2{margin:0;font-size:21px}div{overflow:auto}
table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;width:100%;white-space:nowrap}
td,th{border-bottom:1px solid #e5ece8;padding:9px 11px;text-align:right}
th:first-child{position:sticky;left:0;background:white;text-align:left}
thead th{color:#536869;background:#f6f9f8}tbody tr:hover,tbody tr:hover th{background:#eef6f3}
small{display:block;font-weight:400;font-size:11px}td.best{font-weight:bold;background:#ddf5e9;color:#00594a}
input{position:absolute;opacity:0}label{display:inline-block;padding:8px 14px;cursor:pointer;border-radius:9px}
input:checked+label{background:#17444a;color:white}input:focus-visible+label{outline:3px solid #2aab92}
#t0:checked~section:nth-of-type(1),#t1:checked~section:nth-of-type(2),#t2:checked~section:nth-of-type(3){display:block}
footer{font-size:13px;margin-top:18px}@media print{section{display:block;break-inside:avoid}label{display:none}
td,th{padding:4px;font-size:10px}main{padding:0}article{min-width:120px}}
</style><main><header>QWEN3-VL-4B　/　遥感智能解译　/　2026.12.16–17</header>
<h1>八组联合训练对照</h1><p>下方列出各项最优观测值及相对原 768 的变化。切换验证集查看完整对照，绿色表示该列最优。</p>
<aside>""" + "".join(cards) + "</aside>" + tabs + "".join(table(*s) for s in SECTIONS) + """
<footer>八组续训各 6,000 条指令　·　1,300 步　·　种子 42　·　掩膜阈值 0.5　·　检测置信度 0.3　·　框 IoU ≥ 0.5<br>
数据来自开发验证集。各实验共享初始化，单次最优不保证跨地区或不同种子仍然领先。原 768 为未续训基线。</footer></main></html>"""


if __name__ == "__main__":
    require((OUT/"complete").exists(), "Incomplete queue")
    require((OUT/"REPORT.md").read_text(encoding="utf8").startswith(summary()), "Result table changed")
    data = {name: row(name) for name in ("full768", *FLAGS)}
    atomic(OUT/"4B-comparison.html", render(data))
    for name, values in data.items():
        print(name, *(v if isinstance(v, int) else f"{v:.3%}" for k, v in values.items()
                      if k.startswith(("seg_", "det_"))))
