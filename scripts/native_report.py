"""Aggregate-only report. Check matching labels and cases before comparing models."""
from html import escape
from collections import Counter

import numpy as np

from scripts.native_experiment import (CONTROL, EVAL, PREVIOUS, ROOT, VARIANTS, atomic, check_spatial,
                                       checksum, parse, require)
from scripts.night import check_result, reference
from scripts.night_analysis import load_cases, paired_iou
from qwen_rs.diagnostics import scores

MODELS = (*CONTROL, *VARIANTS)
FOLDERS = {name: (PREVIOUS if name in CONTROL else ROOT)/name for name in MODELS}


def checked(folder, phase):
    path = folder/phase/"result.json"
    require(parse(path.with_name("checked.json")) == {"manifest": EVAL[phase][1], "result": checksum(path)},
            f"Unverified {folder} {phase}")
    report = parse(path)
    require(check_result(phase, report) == check_result(phase, parse(reference(phase))), "Target mismatch")
    return report


def table(headers, rows):
    def format_cell(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.3%}"
        return str(v)
    lines = [headers, ["---"]+["---:"]*(len(headers)-1)]
    for row in rows:
        require(len(row) == len(headers), "Table width changed")
        lines.append([format_cell(x) for x in row])
    return "\n".join("| "+" | ".join(row)+" |" for row in lines)


def report():
    summary, masks, small_boxes, probes, queries, edges = [], [], [], [], [], []
    segmentation_rows, detectors, pilots = [], [], []
    edges_n = set()
    for name, folder in FOLDERS.items():
        require(checksum(folder/"final/rs.safetensors") == parse(folder/"checked.json")["sha256"],
                "Parameters changed")
        old = checked(ROOT/name, "legacy")
        pilot, cd = checked(folder, "pilot"), checked(folder, "change")
        edges_n.add(check_spatial(old))
        spatial, tasks = old["spatial_diagnostics"], old["metrics"]
        main = cd["metrics"]["change/default"]
        seg, det = spatial["segment/default"], spatial["detect/default"]
        summary.append([name, tasks["segment/default"]["foreground_iou"], seg["boundary_f1"],
                        tasks["detect/default"]["f1_at_50"], det["small_recall"],
                        tasks["change/default"]["foreground_iou"], main["foreground_iou"]])
        areas = cd["change_by_area"]
        masks.append([name, main["tp"]/(main["tp"]+main["fp"]), main["tp"]/(main["tp"]+main["fn"]),
                      areas["cd/le_1pct"]["foreground_iou"], areas["cd/gt_1pct"]["foreground_iou"],
                      main["empty_false_pixel_rate"], areas["cd/empty"]["fp_ge_1pct"]])
        small_boxes.append([name, det["small_hit"], *(spatial["detect/default/"+src]["small_hit"]
                            for src in ("22", "13", "12", "17", "11"))])
        edges.append([name, seg["boundary_precision"], seg["boundary_recall"],
                      *(spatial["segment/default/"+src]["boundary_f1"] for src in ("3", "16", "30", "32", "35"))])
        others = Counter()
        for src in ("3", "16", "30", "35"):
            values = spatial["segment/default/"+src]
            others.update({k: values[k] for k in ("pred_hit", "pred_edges", "gold_hit", "gold_edges")})
        segmentation_rows.append([name, *(old["by_source"]["segment/default/"+src]["foreground_iou"]
                                           for src in ("3", "16", "30", "32", "35")), scores(others)["boundary_f1"]])
        boxes = tasks["detect/default"]
        detectors.append([name, boxes["precision_at_50"], boxes["recall_at_50"],
                          *(old["by_source"]["detect/default/"+src]["f1_at_50"]
                            for src in ("22", "13", "12", "24"))])
        pilots.append([name, pilot["by_source"]["change/default/cd"]["foreground_iou"],
                       pilot["by_source"]["change/default/1"]["foreground_iou"],
                       pilot["metrics"]["segment/default"]["foreground_iou"],
                       pilot["metrics"]["detect/default"]["f1_at_50"]])
        for label, record in [("原问法", pilot), ("新问法", parse(ROOT/name/"wording.json"))]:
            sources = record["by_source"]
            require(record["threshold"] == .3 and not record["smoke"], "Wording settings changed")
            if record is not pilot:
                require(record["manifest"] == EVAL["pilot"][1], "Wording data changed")
                for k, truth in pilot["by_source"].items():
                    x = sources[k]
                    require((x["n"], x["tp"]+x["fn"]) == (truth["n"], truth["tp"]+truth["fn"]),
                            "Wording targets changed")
            probes.append([f"{name} {label}", sum(r["routed"] for r in sources.values()),
                           record["metrics"]["segment/default"]["foreground_iou"],
                           record["metrics"]["detect/default"]["f1_at_50"],
                           sources["change/default/cd"]["foreground_iou"]])
        q = parse(folder/"query-check.json")
        require(q["size"] == 768 and q["seed"] == 42 and q["threshold"] == .3, "Query settings changed")
        s, d = q["sources"]["segment/3"], q["sources"]["detect/22"]
        require(s["pairs"] == 400 and d["pairs"] == 176, "Query sample changed")
        queries.append([name, s["matched"], s["swapped"], s["wins"], d["matched"], d["swapped"], d["wins"]])
    require(len(edges_n) == 1, "Native boundary population changed")
    counts, pos, pixels = load_cases(MODELS, folders=FOLDERS)
    tp, fp, fn = counts.transpose(2, 0, 1)
    tiny = (pos > 0) & (1000*pos <= pixels)
    small = (pos > 0) & (100*pos <= pixels)
    require(tiny.sum() == 803 and small.sum() == 3964, "Area cohorts changed")
    micro, intervals = [], []
    for i, name in enumerate(MODELS):
        hit, extra, missed = counts[tiny, i].sum(0)
        micro.append([name, hit/(hit+extra+missed), hit/(hit+missed), (tp[tiny, i] == 0).sum(),
                      (tp[small, i] == 0).sum(), (tp[(pos > 0), i] == 0).sum()])
    for title, subset in (("全部", np.ones_like(tiny)), ("≤1%", small), ("≤0.1%", tiny)):
        delta, lo, hi = paired_iou(tp[subset], (tp+fp+fn)[subset])
        for j, name in enumerate(MODELS[1:], 1):
            intervals.append([f"{title} · {name}", *(f"{v:+.3f}" for v in (delta[j], lo[j], hi[j]))])
    return "\n\n".join([
        "# Qwen3-VL-4B 原图局部特征融合对照",
        "equal 与 deep 为上轮末 4 层和末 8 层。native 在 equal 上增加原图特征分支，focus 另加局部监督。"
        "四组均从原 768 版出发。掩膜阈值为 0.5，框置信度为 0.3，匹配 IoU ≥ 0.5。",
        "## 三任务与原图细节",
        "原验证集有 9,412 条指令，新增变化集有 22,248 对影像。原变化集只有正样本。两套结果分开比较。",
        table(["模型", "分割 IoU", "边界 F1", "检测 F1", "小框召回", "原变化 IoU", "新变化 IoU"], summary),
        "## 完整新增变化验证",
        "小变化按前景面积占有效图幅的比例划分。误报面积按全部负图像素汇总。最后一列为误报面积达到图幅 1% 的负图数量。",
        table(["模型", "精确率", "召回率", "≤1% IoU", "＞1% IoU", "负图误报面积", "误报 ≥1% / 12,603"], masks),
        "## 微小变化",
        "漏检表示该图的预测掩膜与真值没有任何前景交集。后两列为包含最小面积组的累计数。",
        table(["模型", "≤0.1% IoU", "≤0.1% 召回", "漏检 / 803", "漏检 / 3,964", "漏检 / 9,645"], micro),
        "## 小框命中数",
        "面积不超过原图 1,024 平方像素。在全部真值框完成匹配后统计命中数。各列标出对应真值框数。",
        table(["模型", "总数 / 914", "汽车及井盖 / 598", "桥梁 / 289", "风机 / 22", "尾矿库 / 3", "厂区 / 2"], small_boxes),
        "前两列统计全部检测框，其余列为各来源的检测 F1。小目标召回提高时也需检查整体精确率。",
        table(["模型", "检测精确率", "检测召回率", "汽车及井盖", "桥梁", "风机", "运动场"], detectors),
        "## 分割边界",
        "前两项为总体精确率和召回率，其余为各来源的边界 F1。相邻有效像素类别变化的两侧计为边界，容差为原图 2 个像素。",
        table(["模型", "精确率", "召回率", "30 类", "光伏", "温室大棚", "树冠", "水体"], edges),
        "## 分割来源与边界构成",
        "下表前五项为分来源的前景 IoU。树冠数据占全部标注边界像素约 57%，最后一列去除该来源后重新汇总其他四个来源的边界 F1。",
        table(["模型", "30 类", "光伏", "温室大棚", "树冠", "水体", "去掉树冠的边界 F1"], segmentation_rows),
        "## 固定诊断子集",
        table(["模型", "新变化 512 对 IoU", "原变化 48 对 IoU", "分割 64 条 IoU", "检测 64 条 F1"], pilots),
        "## 同图换指令",
        "每张图分别查询两类。交换两类真值重算分数，胜出表示正确对应的得分更高。分割为逐图 IoU，检测为逐图 F1。",
        table(["模型", "分割对应", "分割交换", "胜出 / 400", "检测对应", "检测交换", "胜出 / 176"], queries),
        "## 同图换措辞",
        "两种问法使用同一批 688 条指令。路由覆盖全部，空间指标分别使用 64 条分割、64 条检测和 512 对新增变化影像。"
        "这批数据与完整验证有重叠。路由错误的请求按空预测计分。",
        table(["模型与问法", "路由正确 / 688", "分割 IoU", "检测 F1", "变化 IoU"], probes),
        "## 变化 IoU 相对 equal 的差值",
        "单位为百分点，按影像对重采样 2,000 次，随机种子 42。区间只反映本次固定模型与验证样本的波动，未校正地区相关性、多次比较或训练种子。",
        table(["范围与模型", "差值", "2.5% 分位", "97.5% 分位"], intervals),
    ])+"\n"


def html(markdown):
    blocks = []
    for chunk in markdown.strip().split("\n\n"):
        if chunk.startswith("|"):
            rows = chunk.splitlines()
            table_rows = []
            for i, row in enumerate(rows):
                if i == 1:
                    continue
                cells = []
                for j, cell in enumerate(row.strip("|").split("|")):
                    tag = "th" if i == 0 or j == 0 else "td"
                    cells.append(f"<{tag}>{escape(cell.strip())}</{tag}>")
                table_rows.append("<tr>"+"".join(cells)+"</tr>")
            blocks.append("<div><table>"+"".join(table_rows)+"</table></div>")
        else:
            tag = "h1" if chunk.startswith("# ") else "h2" if chunk.startswith("## ") else "p"
            blocks.append(f"<{tag}>{escape(chunk.lstrip('# '))}</{tag}>")
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>4B 原图融合对照</title>
<style>body{color:#162f41;background:#f4f7f9;margin:28px auto;max-width:1100px;padding:0 4%;
font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}h1{font-size:clamp(24px,4vw,36px)}
h2{margin:32px 0 0;font-size:21px;color:#006857;border-left:4px solid #13967c;padding-left:10px}
p{margin:8px 0 14px;color:#435968}div{overflow:auto;border:1px solid #d7e4ea;border-radius:10px}
table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums;white-space:nowrap}
tr:first-child{background:#163a4c;color:white}th,td{text-align:right;padding:9px 12px}
tr+tr{border-top:1px solid #e5ebee}th:first-child{text-align:left}tr:not(:first-child):hover{background:#d9f4ed}
@media print{body{margin:0;padding:0;font-size:11px}tr:first-child{color:black}th,td{padding:4px}
div{break-inside:avoid}h2,p{break-after:avoid}}</style><main>"""+"".join(blocks)+"</main></html>"


if __name__ == "__main__":
    require((ROOT/"complete").exists(), "Queue incomplete")
    md = report()
    atomic(ROOT/"RESULTS.md", md)
    atomic(ROOT/"4B-native.html", html(md))
    print(md)
