# 144 版 · 同一个 4B 调用生成地图与变化表决

[本机三任务看板](http://127.0.0.1:17869/#mpPathDispatch) · [生成地图与真值](http://127.0.0.1:17869/#mpPathReview) · [六项误报](http://127.0.0.1:17869/#mpChangeVote) · [完整复核](CONSENSUS_DISPATCH_AUDIT.json)

[146 版五分支对照](CHANGE_OVERLAP.md)能压低六项误报，但整体 IoU 下降、小变化多漏 54 对。此选项继续使用原有的小斑块保护与三张候选表决。

**适合优先压低变化误报的对照。** 固定 p_visual_kd 的同一份 4B 联合权重。千问先输出原预测，再根据任务、输入尺寸和指令调用外部专家。新增 `--experts auto-consensus`，默认推理不变。部署仍要挂载外部专家的权重，尚未将专家合并到千问内部。

## 在项目镜像中运行

```bash
export CKPT=runs/transfer-v1/p_visual_kd/final
python mapping.py predict --checkpoint "$CKPT" --experts auto-consensus --threshold 0.3 \
  --prompt "提取水体" --images /inputs/scene.png --out runs/vote-water
python mapping.py predict --checkpoint "$CKPT" --experts auto-consensus --threshold 0.3 \
  --prompt "检测两期影像的变化区域" --images /inputs/before.png /inputs/after.png --out runs/vote-change
python mapping.py predict --checkpoint "$CKPT" --experts auto-consensus --threshold 0.3 \
  --prompt "框出所有风机" --images /inputs/scene.png --out runs/vote-wind
```

- 单地类分割沿用 [auto-generated](GENERATED_DISPATCH.md)。512 × 512 RGB 原图通过千问视觉、SAM 3.1、FLUX.2 VAE 和训练好的地图头生成标签，再用直接分类图做局部检查。
- 通用二分类变化检测要求两期已配准 RGB 均为 512 × 512 或 1024 × 1024。共享一次编码，运行原双时相联合解码、局部匹配和两份不同前景权重的续训分支。按 [143 版](CHANGE_CONSENSUS.md)的附加对照，只有千问、原调度与候选面积都超过图幅 1% 且通过替换条件时，才在保护小斑块后做逐像素表决。空掩膜或面积超出原预测时保留原调度结果。
- 查看 `result.json` 下的 `experts.selected`。变化检测采用 `mask-consensus.png`，四个候选见 `experts.proposals`。原调度结果见 `experts.prior`，与表决的差异图见 `consensus-difference.png`。原始 `mask.png` 保留。
- 检测继续使用千问原框。未支持的指令和尺寸保留原输出。专家选项要求原生 RGB，不接收附加近红外输入。增加解码计算，生产时延未测。

## 固定验证

| 选项 | 七类 mIoU | 边界 F1 | 变化 IoU | 小变化 IoU | 小变化全漏 | 小变化达标 | 检测 F1@50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| auto-generated | 56.21% | 27.27% | 43.07% | 23.45% | 622 | 676 | 58.02% |
| auto-consensus | 56.21% | 27.27% | 43.11% | 24.07% | 621 | 680 | 58.02% |

卫星固定 500 幅、79 个空间组、1,000 条原指令及其改写，变化 22,248 对，检测 2,784 张。共有 3,605 对符合表决条件，实际修改 3,409 对掩膜。小变化 3,964 对，达标指单对 IoU ≥50%。表决后小变化 IoU 差值 +0.612 个百分点，95% 配对区间 [+0.493, +0.732]。整体变化 IoU 差值 +0.039 [−0.062, +0.132]，跨过零。

六项误报都没有增加。误报空图、面积至少 0.1% 和至少 1% 的空图分别保持在 2,278、1,392 和 327 对。空图、小变化、全部误报分别减少 388,844、764,307 和 9,176,323 个像素。小变化召回率从 52.90% 降至 52.57%，较大变化召回率从 62.48% 降至 60.54%。新增命中的 1 对小变化 IoU 不到 10%。这套规则仍需独立区域评估，不能据此认定已解决漏检。

## 复核方式

项目 CPU 镜像内 42 项相关测试通过。三类任务各运行一条原命令和一条新命令。变化样本按验证顺序取第一对由预测确定且确实发生像素改动的样本，核对候选、原选择和最终掩膜。原命令的输出保持不变。全量评估重放冻结预测，并在可能替换的位置调用新的像素决策函数，按原标注汇总，逐项匹配 139 版分割与检测和 143 版变化对照。六条实际命令单独用于接入核验。

[变化推理](../scripts/consensus_change_predict.py) · [重算程序](../scripts/consensus_dispatch.py) · 部署 `tools/maps-1228-144` · 目录 `work/runs/maps-v1/auto-consensus`。计划 `5f7a827c96ab2c8fb1bbb40bf14b03685f1682e973476845620fc3647e41b3ee`，结果 `2ecce40ce032fb48c8d5a1f0a011736a1a10d01dd1cb22d52e95aa38617ed26c`，独立复算 `a0fbf840fb582a1182ddef478b45f991a895f87c1ea8364d56a20a0c3762b2bf`。历史实验保留原部署的文件摘要，按原位置复核，不用新版 CLI 覆盖旧脚本。

```bash
bash tools/maps-1228-144/scripts/flux_container.sh env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  nice -n 17 python -m scripts.consensus_dispatch check
```
