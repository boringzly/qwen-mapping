# 129 版 · 用一份千问 4B 权重自动调用多尺度地图专家

[本机结果](http://127.0.0.1:17869/#mpPathDispatch) · [分割模型](LAND_PATHS.md) · [自动调度验证](../scripts/path_dispatch.py) · [匿名汇总](PATH_DISPATCH_AUDIT.json)

后续 [139 版生成地图复核](GENERATED_DISPATCH.md)新增 `auto-generated` 选项，同一份 4B 的直接分类、生成复核以及原调度均可在上方看板比较。

## 在项目镜像中使用

在已有模型和检查点挂载的项目目录下调用。示例中的影像路径换成镜像内可读路径。原有命令与默认输出保持不变。

```bash
export CKPT=runs/transfer-v1/p_visual_kd/final
python mapping.py predict --checkpoint "$CKPT" --experts auto-paths --threshold 0.3 \
  --prompt "提取水体" --images /inputs/scene.png --out runs/water-paths
python mapping.py predict --checkpoint "$CKPT" --experts auto-paths --threshold 0.3 \
  --prompt "检测两期影像的变化区域" --images /inputs/before.png /inputs/after.png --out runs/change-paths
python mapping.py predict --checkpoint "$CKPT" --experts auto-paths --threshold 0.3 \
  --prompt "框出所有风机" --images /inputs/scene.png --out runs/wind-paths
```

三条命令共用同一份 4B 联合增量。专家另有权重，部署时也要挂载。属于推理阶段的显式调度，未将专家参数合并到千问或训练千问内部的 MoE 路由。

- 千问先给出任务和原结果。对支持的 512 × 512 RGB 单地类正向指令，新模式用 [方形多尺度分割分支](../scripts/path_land_predict.py)。它使用原图、SAM 3.1 双分支、FLUX.2 VAE 和千问视觉层，不经过生成地图再按颜色读出。保存 `map-classes.png`、`map-legend.png` 和独立二值掩膜 `mask-path-square.png`。
- 对 512 × 512 或 1024 × 1024 且两期尺寸一致、已配准的通用变化指令，沿用 `auto-compact` 的两个变化专家和面积选择。没有启用 128 版新增的面积策略。
- 目标检测直接使用千问的框。未支持的尺寸、否定、多类别等指令保留原输出。需要原生 RGB 模型，使用专家选项时不接受附加近红外输入。
- 查看 `result.json` 的 `experts.selected` 确认最终采用的文件或框。原始 `mask.png` 不覆盖。单类别的“未支持”取决于现有调度规则，其他地物不在本次精度范围内。

## 核验结果

使用 p_visual_kd 完整验证的同一权重及检查点。先按两种问法核对 500 幅图的 1,000 条指令均正确路由，再用每个地类的冻结预测逐像素重算。变化检测逐对重算 22,248 对的原自动调度，检测核对 2,784 张图与原始框评测。没有把不同检查点的强项拼成一行。

| 选项 | 七类 mIoU | 边界 F1 | 十类 mIoU | 变化 IoU | 小变化 IoU | 小变化全漏 | 检测 F1@50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| auto-compact | 55.45% | 25.93% | 47.03% | 43.07% | 23.45% | 622 | 58.02% |
| auto-paths | 55.96% | 26.83% | 46.96% | 43.07% | 23.45% | 622 | 58.02% |

七类 mIoU 的配对差值 +0.509 个百分点，按 79 个空间组做 2,000 次重采样，95% 区间 [−0.117, +1.154]，包含零。边界 F1 的差值 +0.903 [+0.102, +1.735]。此处对照是已经使用专家的原推理方式，区别于 124 版与原分类图的比较。两次比较使用同一批验证图，仍需独立区域测试。变化检测选择千问 13,034 对、联合解码 6,089 对、匹配解码 3,125 对。六项误报和小变化全漏均与原调度逐项一致。

17 项相关单元测试通过。另从三类任务各取一个固定样本，分别执行无专家及有专家两条真实 CLI 命令。原始输出和原始掩膜不变，新分割类别图与验证封存图逐像素相同，变化选择符合原两专家规则，目标框保持一致。完整评估使用已封存的预测重放，三例命令仅用于检查接入。未测量生产时延。默认推理不变。

## 复核与版本

- 新部署 `tools/maps-1228-129`，输出 `work/runs/maps-v1/auto-paths`。计划 `35cb766b67f618b0709550f9ae03ee58a623020ae0760cb217dbbace4843d9cc`，结果 `8c2020afde6ff609b404dee907bf045f7dffab2c5bec8beca7bc28b4c7532235`，独立重算 `415d1fa564bc5de448d5b545b4a3158f5d1df29bf954657393c491f484bf0117`。
- 原有历史方案按各自部署复算，部分脚本校验旧版 `mapping.py` 和 `expert_predict.py` 哈希。入口变更前的 Git 版本为 `bacc3df`，历史复算不应改写计划文件。
- 首次执行 prepare、score、check。已完成后只需下列复核。原生影像、预测文件和权重均留在私有环境。

```bash
bash tools/maps-1228-129/scripts/flux_container.sh env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  nice -n 16 python -m scripts.path_dispatch check
```
