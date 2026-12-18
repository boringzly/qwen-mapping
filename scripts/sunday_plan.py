"""Matched follow-up comparisons. Each column is a serial GPU lane."""
from pathlib import Path
import json

from scripts.night import atomic, require

DATA = Path("/data/seg-1218-v1/sunday")
AUDIT = "8da1976e29a72e01729a940df27eef6841d1e7577c42745b6e8c7aa16e8ae3c8"
SCALES = dict(fresh2=2, small2=2, loop4=4, cd4=4, full4=4, small4=4)
JOINT = ["--land-d4","--land-exclusion",".25","--land-contour",".15",
         "--date-jitter","--change-tversky",".25"]
# Identifier, cohort, seed, independent changes to the RGB training command, label, reference.
ROWS = [
    (("fresh2","fresh2",42,[],"双倍 · 换新变化图","wide"),
     ("small2","small2",42,[],"双倍 · 增加小变化","fresh2")),
    (("loop4","loop4",42,[],"四倍 · 重复图对照","wide"),
     ("cd4","cd4",42,[],"四倍 · 扩充变化图","loop4")),
    (("full4","full4",42,[],"四倍 · 扩充分割和变化","cd4"),
     ("small4","small4",42,[],"四倍 · 增加小变化","full4")),
    (("geom2","fresh2",42,["--land-d4"],"分割旋转翻转","fresh2"),
     ("photo2","fresh2",42,["--date-jitter"],"单期亮度扰动","fresh2")),
    (("exclude2","fresh2",42,["--land-exclusion",".25"],"同图异类误分惩罚","fresh2"),
     ("border2","fresh2",42,["--land-contour",".15"],"分割轮廓 Dice","fresh2")),
    (("precise2","fresh2",42,["--change-tversky",".25"],"变化精确率损失","fresh2"),
     ("weight2","fresh2",42,["--change-pos-weight","4"],"变化正权重减半","fresh2")),
    (("full4s","full4",77,[],"四倍 · 扩充复验","full4"),
     ("small4s","small4",77,[],"四倍 · 小变化复验","full4s")),
    (("align2","fresh2",42,["--temporal-align"],"原图局部对齐","fresh2"),
     ("match2","fresh2",42,["--local-match"],"全局特征局部对齐","fresh2")),
    (("joint4","full4",42,JOINT,"四倍 · 预设联合增强","full4"),
     ("joint4s","full4",77,JOINT,"四倍 · 联合增强复验","full4s")),
    (("fresh2s","fresh2",77,[],"双倍 · 换图复验","fresh2"),
     ("small2s","small2",77,[],"双倍 · 小变化复验","fresh2s")),
    (("geomB","B",42,["--land-d4"],"原预算 · 分割旋转翻转","B"),
     ("photoB","B",42,["--date-jitter"],"原预算 · 单期亮度扰动","B")),
    (("borderB","B",42,["--land-contour",".15"],"原预算 · 分割轮廓","B"),
     ("preciseB","B",42,["--change-tversky",".25"],"原预算 · 变化精确率","B")),
    (("excludeB","B",42,["--land-exclusion",".25"],"原预算 · 同图异类","B"),
     ("weightB","B",42,["--change-pos-weight","4"],"原预算 · 低变化正权重","B")),
]
MAIN = 9
EXTRA = {a[0]:a[1:5] for pair in ROWS for a in pair}
REFERENCE = {a[0]:a[5] for pair in ROWS for a in pair}
RESERVE = {a[0] for pair in ROWS[MAIN:] for a in pair}


def prepare():
    from scripts.weekend import ROOT, JOBS, info, args, weights
    require(len(EXTRA)==2*len(ROWS) and not set(EXTRA).intersection(JOBS),"Duplicate job")
    weights("prior")
    plan = {}
    for name in EXTRA:
        meta = info(name)
        plan[name] = dict(steps=meta["units"]//4,train=meta["train"],args=args(name))
    ROOT.mkdir(exist_ok=True,parents=True)
    def freeze(path,payload):
        if path.exists():
            require(path.read_text()==payload,"Queue drift")
        else:
            atomic(path,payload)
    freeze(ROOT/"sunday.json",json.dumps(plan,sort_keys=True))
    for gpu in (0,1):
        lines = []
        for pair in ROWS:
            name = pair[gpu][0]
            lines.append(f'{name} {plan[name]["steps"]} {int(name in RESERVE)}\n')
        freeze(ROOT/f"sunday{gpu}.queue","".join(lines))
    print("Prepared",len(EXTRA),"jobs including",len(RESERVE),"reserves")


if __name__=="__main__":
    prepare()
