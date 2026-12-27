# 139 版 · 千问按指令调用生成地图复核

[同一份 4B 的三种调度](http://127.0.0.1:17869/#mpPathDispatch) · [对照原图、生成图、真值与误差](http://127.0.0.1:17869/#mpPathReview) · [匿名评分](GENERATED_DISPATCH_AUDIT.json)

**使用同一份千问 4B 联合权重，额外挂载地图和变化专家。** 千问先识别任务并返回原预测，程序按任务、指令和输入尺寸选择分支。此轮新增选项 `--experts auto-generated`，没有改变默认命令，没有训练内部 MoE 路由。专家推理有额外计算开销，尚未测量生产时延。

## 在项目镜像内使用

```bash
export CKPT=runs/transfer-v1/p_visual_kd/final
python mapping.py predict --checkpoint "$CKPT" --experts auto-generated --threshold 0.3 \
  --prompt "提取水体" --images /inputs/scene.png --out runs/water-generated
```

- 对支持的 512 × 512 RGB 单地类正向指令，[多尺度分支](LAND_PATHS.md)给出直接分类图。[生成分支](PATH_PALETTE.md)将千问视觉、SAM 3.1 特征和图像编码用于生成标签，由 FLUX.2 VAE 解码成 RGB。训练的是小型地图生成头，未微调整个 FLUX.2 模型。
- [局部复核](PATH_REVIEW.md)仅在生成色距图例不超过 48、直接分类图的 9 × 9 邻域内也有该类时采纳生成类别。其余像素保留直接分类。全程使用原始像素坐标，推理无需标注。
- 通用变化检测沿用 [auto-paths](PATH_DISPATCH.md) 的两个时相专家和选择规则。两张已配准 RGB 须同为 512 × 512 或 1024 × 1024。目标检测直接采用千问原框。未支持的指令或尺寸保留原输出。专家选项不接受附加近红外输入。
- 以 `result.json` 的 `experts.selected` 确认实际使用的文件或框。分割复核命中时，`mask-generated-local.png` 为最终指令掩膜，原始 `mask.png` 不变。`map-generated-rgb.png` 是生成原色，`map-generated-classes.png` 为最近图例类别，`map-direct-classes.png` 为直接分类，`map-classes.png` 为复核后的类别编号，`map-legend.png` 为对应的规范配色。

## 固定验证

| 选项 | 七类 mIoU | 边界 F1 | 十类 mIoU | 变化 IoU | 小变化 IoU | 小变化全漏 | 检测 F1@50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| auto-compact | 55.45% | 25.93% | 47.03% | 43.07% | 23.45% | 622 | 58.02% |
| auto-paths | 55.96% | 26.83% | 46.96% | 43.07% | 23.45% | 622 | 58.02% |
| auto-generated | 56.21% | 27.27% | 47.09% | 43.07% | 23.45% | 622 | 58.02% |

相对 auto-paths，按 79 个空间组配对重采样，七类 mIoU 差值为 +0.251 个百分点，95% 区间 [+0.106, +0.398]，边界 F1 为 +0.436 [+0.130, +0.754]。生成图单独按最近图例色分类仅 54.44% 和 25.95%。提升来自结合两份预测，还需要独立区域验证。多次对照使用了同一批验证样本。

保留 p_visual_kd 的同一检查点。全量重放校验 500 张卫星图、1,000 条指令及改写，逐图从冻结 RGB 和分类图重建复核类别，核对每个像素。22,248 对变化中 3,964 对为小变化，达到 50% IoU 的有 676 对。六项误报依次为有误报的空图 2,278 对、空图误报面积 ≥0.1% 有 1,392 对、≥1% 有 327 对、空图误报 8,040,240 像素、小变化误报 13,489,374 像素、全部误报 90,677,398 像素，均与原调度一致。检测使用原 2,784 张图的框评测。

25 项相关单元测试通过。另从三类任务各取一例，分别运行默认和新选项的真实 CLI，检查原始输出、实际选择、生成图与掩膜。完整验证重放与这六次命令分别核对。代码见[推理](../scripts/generated_land_predict.py)和[复核](../scripts/generated_dispatch.py)。

## 接续

部署 `tools/maps-1228-139`，输出 `work/runs/maps-v1/auto-generated`。计划 `348fba34d3d713b257f2722d02e2fb06463b0a5e874b0fe1669f096b191527c8`，评分 `b4a12813164a7890283e5b381e5816fa66807b9303fcbb62756fd28944dafb1b`，独立重算 `85ec6fa85d6467f1f17bac08f88daf63ea1ec1c3c2db168e76a390921c216ec0`。历史实验继续使用各自固定的部署与计划。139 版沿用旧部署中部分脚本的 CRLF 换行。已逐一核对 15 个文件。复算用原部署，重新部署时按 `code` 表核对字节摘要。仅换行改变也会触发新计划。已完成 prepare、score、check，再核验仅需执行以下命令。

```bash
bash tools/maps-1228-139/scripts/flux_container.sh env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  nice -n 16 python -m scripts.generated_dispatch check
```

## 141 版 · 换用查询解码 4B 的预定复核

变更 4B 检查点，保持生成地图、变化专家和阈值不变。既有 [22 组试验](TRANSFER.md)显示查询解码的 q_visual_all 在调用时相专家后，比原 p_visual_kd 少漏 9 对小变化，误报空图增加 108 对。此为已有 auto-compact 固定调度的观察，仍需检查生成地图分支和新检查点能否正确配合。本次属于对同一批验证集的复核。

1. 以 q_visual_all 替换 p_visual_kd 为主比较。另以 q_visual_kd 和 p_visual_all 为对照，分别固定解码器或监督方式。
2. 复查四组训练和三任务验证摘要。对查询模型实际运行三类指令，逐一对比无专家和自动调度。生成 RGB、类别图和指令掩膜须与固定分割结果逐像素一致。
3. [按影像对复核](../scripts/generated_query.py)全量变化 IoU、小变化 IoU、全漏、达到 50% IoU 的数量和六项误报。分成两次都选中同一外部专家、都选中千问、选择改变三组，分别数新增命中、转为全漏和误报像素差。保留检测 F1@50。

运行位置 `tools/maps-1228-141`，输出 `work/runs/maps-v1/generated-query`，计划 `1184695643722c561827be5c36c356318dae7a9ad8103897ef9521f264457468`。按 prepare、score、check 顺序执行，每个阶段在同一位置复查输入摘要。查看日志与完成标记，锁尚未释放时不重复执行。
