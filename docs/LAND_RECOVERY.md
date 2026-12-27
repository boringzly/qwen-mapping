# 126 版 · 新分支找回哪些共同漏检

[15 个固定候选](MASK_LIMITS.md) · [共同错误](LAND_CONSENSUS.md) · [复算代码](../scripts/land_recovery.py)

先冻结 15 个候选，再分别对照[四个生成地图读出器](REGISTERED_READER.md)及[两个独立解码器](LAND_PATHS.md)。所有新增方案对照同一批旧预测。不会把一个新方案加入其他方案的参考集合。只读取已封存的类别图，加入额外模型不会改变原图、标注、阈值或约定指标。

## 按原指令统计得失

对每个有效像素，检查 15 个旧候选有几个报出指令要求的地类。分三种情况，全部未报、部分报出、全部报出。再按是否属于该地类划分成六组。计数均在固定原位验证指令上计算。

| 真值 | 旧候选 | 新图观察项 | 字段 |
|---|---|---|---|
| 属于该类 | 全部未报 | 找回多少共同漏检 | `recovered` |
| 属于该类 | 部分报出 | 有分歧的位置仍漏多少 | `disputed_fn` |
| 属于该类 | 全部报出 | 新增多少漏检 | `lost` |
| 非该类 | 全部报出 | 消除多少共同误报 | `cleared` |
| 非该类 | 部分报出 | 有分歧的位置仍误报多少 | `disputed_fp` |
| 非该类 | 全部未报 | 新增多少误报 | `new_fp` |

六组总数按上表顺序保存在 `support`。找回和消除两项按原距离分档，依次为 1–2、3–8、超过 8 像素、图内缺少同类参照。修正数量永远不应大于 125 版各档共同错误。对有分歧的位置不定义新增错误。不能把几个改对改错数简单相减当作 IoU 的变化。每份预测重新核验 TP、FP、FN、空标误报像素和七类 mIoU。

## 运行

负对照使用原候选之一 `to_center_boundary`，四个相对全体一致位置的变化量必须全部为零。已通过 18 项测试。计划和结果只覆盖对照，两个新实验均须等各自独立复核。

- `control` 为原候选，`reader` 为 121 版，`paths` 为 124 版。各自目录和文件锁均独立。
- 先核对对应模型的七项摘要，按各自交接重放验证，比较引用的原始分数。后运行本项。只有正式模型计划摘要匹配且七项文件通过核验才可进入统计。
- 首次按以下顺序，已有结果只需 `check`。服务器项目目录执行。暂停可放置 `work/runs/maps-v1/land-recovery/stop`。

```bash
set -eu
study=control
for action in prepare score check; do
  bash tools/maps-1227-126/scripts/flux_container.sh env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    nice -n 16 python -m scripts.land_recovery "$study" "$action"
done
(cd "work/runs/maps-v1/land-recovery/$study" && sha256sum plan.json audit.json checked.json)
```

[负对照](LAND_RECOVERY_CONTROL_AUDIT.json)已独立重算，10 类相对全体一致位置的四项变化量均为零。七类 mIoU 与 123 版实测参照一致，为 55.45%。两个后续模型的计划与部署版本一致。负对照计划 `229f6e4994abd8c4db80341bb2e664e14e4b1647e3516f1a63df260ebba6804b`，结果 `ef7eeb35a182d5715ebae6894b8aaba2cc27659d4c92daeedf56247da1eaaf60`，复核 `8f734d34fc3143ffd7f809d4cc02535bd751096b5c7423663eda47238fbc413f`。
