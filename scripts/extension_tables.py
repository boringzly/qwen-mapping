"""Aggregate-only Markdown for the frozen RGB extension study."""
from scripts.extension_scores import NAMES
from scripts.native_report import table

LABELS = {"broad":"原卫星","satellite":"新卫星","aerial":"航空"}
ALTS = {"broad":"reword","satellite":"satellite_alt","aerial":"aerial_alt"}


def interval(values):
    d,lo,hi=values
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def markdown(data):
    results=data["results"]
    effects=data["effects"]
    tables=[]
    for group,title in LABELS.items():
        rows,classes,contrasts=[],[],[]
        for n in NAMES:
            main=results[n][group]
            other=results[n][ALTS[group]]
            rows.append([n,main["macro"],main["edge"],main["iou"],main["empty_area"],other["macro"],
                         str(main["routed"])+" / "+str(main["n"]),str(other["routed"])+" / "+str(other["n"])])
        for label in data["labels"][group]:
            parts=[results[k][group]["classes"][label] for k in NAMES]
            classes.append([label,parts[0]["n"],parts[0]["empty"],*(v["iou"] for v in parts),*(v["edge"] for v in parts)])
        for pair,e in effects[group].items():
            contrasts.append([pair,interval(e["macro"]),interval(e["edge"])])
        tables.extend(["## "+title+"分割",
                       table(["方案","类均 IoU","边界 F1","像素 IoU","空图预测占比 ↓","改写均值","路由正确","改写路由正确"],rows),
                       table(["差值（百分点）","类均 IoU 及 95% 区间","边界 F1 及 95% 区间"],contrasts),
                       table(["地类","指令","空图",*(k+" IoU" for k in NAMES),*(k+" 边界" for k in NAMES)],classes)])
        if group=="aerial":
            shared=[]
            for n in NAMES:
                counts=results[n]["aerial"]["classes"]
                steel=counts["彩钢房"]
                def avg(phase,field):
                    rows=results[n][phase]["classes"]
                    return sum(r[field] for k,r in rows.items() if k!="彩钢房")/6
                shared.append([n,avg("aerial","iou"),avg("aerial","edge"),avg("aerial_alt","iou"),
                               steel["routed"],steel["iou"],results[n]["aerial_alt"]["classes"]["彩钢房"]["iou"]])
            tables.extend(["### 航空六类与彩钢房分开复查",
                           "以下为观察到任务选择错误后补充的诊断。六类是建筑、道路、水体、林地、耕地、大棚。原七类和改写验证均保留错路由，按空掩膜计。",
                           table(["方案","六类均值","六类边界 F1","改写六类均值","彩钢房原指令路由正确 / 63","彩钢房原 IoU","彩钢房改写 IoU"],shared)])
            omission=[]
            for pair,e in effects[group].items():
                vals=e["macro_omissions"]
                edges=e["edge_omissions"]
                require_coverage=len(vals)
                if require_coverage:
                    omission.append([pair,require_coverage, f"{min(vals):+.3f} 至 {max(vals):+.3f}",
                                     f"{min(edges):+.3f} 至 {max(edges):+.3f}"])
            tables.extend(["航空验证只有四个图幅组。每次拿掉一组重新计算差值，仅保留七类都有前景的子集。",
                           table(["差值（百分点）","有效子集","类均 IoU 范围","边界 F1 范围"],omission)])
    sizes,empty,pairs,transition,extra=[],[],[],[],[]
    for n in NAMES:
        c=results[n]["change"]
        sizes.append([n,c["iou"],c["small"],c.get("small_precision","—"),c["small_recall"],c["small_miss"],c["tiny"],
                      c["tiny_recall"],c["tiny_miss"]])
        empty.append([n,c["precision"],c["recall"],c["mid"],c["large"],c["empty_area"],c["large_empty"]])
        fine,old=results[n]["fine"],results[n]["legacy"]
        extra.append([n,fine["macro"],fine["iou"],fine["routed"],old["segment"],old["change"],old["detect"]])
    for pair,r in effects["change"].items():
        pairs.append([pair,*(interval(r[k]) for k in ("iou","small","tiny"))])
        transition.append([pair,*(r[k] for k in ("small_found","small_lost","tiny_found","tiny_lost"))])
    tables.extend(["## 双时相变化",
       "完整验证 22,248 对。小变化为标注占比大于 0、至多 1% 的 3,964 对，包含占比至多 0.1% 的 803 对极小变化。"
       "零命中指预测与真值完全没有交集。总体 IoU 计入所有空标注图上的前景预测。",
       table(["方案","整体 IoU","小变化 IoU","小变化精确率","小变化召回","零命中 / 3964","极小 IoU","极小召回","零命中 / 803"],sizes),
       table(["方案","整体精确率","整体召回率","0.1% 至 1% IoU","大于 1% IoU","空图预测占比 ↓","预测占比 ≥1% 的空图 / 12603"],empty),
       table(["差值（百分点）","整体 IoU 及 95% 区间","小变化 IoU 及 95% 区间","极小 IoU 及 95% 区间"],pairs),
       "逐对比较是否有交集。新增命中表示原来完全漏检、本次至少分到一个真值像素。仅衡量有无交集，需与像素 IoU 一起看。",
       table(["对比","小变化新增命中","小变化失去命中","极小新增命中","极小失去命中"],transition),
       "## 旧任务保留",
       "原 30 类验证的 800 条指令实际覆盖 26 个细类。原三任务验证共 9,412 条，含 6,228 条分割、400 对变化和 2,784 条检测指令。检测为 IoU 0.5 下的 F1，置信度阈值 0.3。",
       table(["方案","细类均值","细类像素 IoU","细类路由正确 / 800","旧分割 IoU","旧变化 IoU","旧检测 F1"],extra),
       "## 联合增量核验",
       "训练及验证清单摘要文件的 SHA-256 为 `"+data["audit"]+"`。",
       table(["方案","联合增量文件 SHA-256"],[[k,data["weights"][k]] for k in NAMES])])
    return "\n\n".join(tables)+"\n"
