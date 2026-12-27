# 131 版 · 用多尺度分割特征引导地图生成

[本机进度和比较](http://127.0.0.1:17869/#mpPathPalette) · [训练和复算](../scripts/path_palette.py) · [构造初始编码](../qwen_rs/path_palette.py)

[107 版](MAP_REGISTRATION.md)将部分训练标签与影像对齐后，生成图的七类边界 F1 提高了 1.260 个百分点。其校正分支的七类 mIoU 为 54.04%，边界 F1 为 24.03%。[124 版](LAND_PATHS.md)独立多尺度分类的边界 F1 为 26.83%。这里检验更强的分类引导能否改善生成标签，同时分辨地物边界混色和类别判错。

## 对照设计

输入始终为原位 512 × 512 RGB。千问 4B 视觉、SAM 3.1、FLUX.2 VAE 和新的 `path_square` 均冻结。保留 107 版的校正训练标签、损失、学习率、批次顺序和生成头初值。9,100 张训练图仅 3,177 张使用原先估计的偏移，验证标签不移动。每个新分支只训练 54,560 个参数，批量 8，4 轮 4,552 步。两个分支使用同一套 FLUX.2 VAE 标签编码、解码和图例，完整的 FLUX.2 文生图模型未做微调。

| 对照 | 作用 |
|---|---|
| `path_square` | 多尺度分类直接取最高分，检查生成环节带来的得失 |
| `map_center` | 107 版原位置校正生成器，使用原分类引导 |
| `path_soft` | 换成多尺度分类引导，初始编码沿用温度 0.5 的概率加权 |
| `path_hard` | 保留同一概率细节输入，每个 2 × 2 小格仅用最高分类的编码参与初始值 |

**主比较为 path_hard 减 path_soft 的七类 mIoU。** 每个 8 × 8 像素单元内，16 个小格分别选择类别后取编码平均，细线与背景均可贡献。仅改变初始编码的构造，两份生成头随后独立训练。概率细节、千问投影和原图的 VAE 特征保持一致。生成 32 通道地图编码后，由 FLUX.2 VAE 还原 RGB，再按最近图例色判类。图例色距不超过 48 只表示颜色接近，同时报告颜色接近但判错的像素及边界带错误。

冻结后验证 500 幅、79 个空间组、1,000 条指令。每图先核查引导预测与封存的 `path_square` 逐像素相同，保存生成 RGB 与类别图后再用标注计分，保留 10 组配对。地图生成单独评估，未改动三任务调度。

## 运行与验证

20 项测试通过。训练集试跑为两批共 16 张图，8 张校正、8 张原位，检查条件张量与旧方法一致、两组损失有别、反向更新和冻结状态、保存重载及真实 RGB 解码。控制器北京时间 12 月 28 日 02:28 启动。部署 `tools/maps-1228-131`，日志 `logs/maps-path-palette-131.log`。按完整轮次和逐图进度接续，控制器持有 run.lock 时不要再次启动。尚未取得验证结论。

- 计划 `6e8b0176f6a6bcc24004526b6cc2aeba7e2d556b0dc1abb02e178014fa46805a`
- 试跑 `c8d27a89727444b5db1d2855e81a67f41ff78e53320f6ba55d7c947179dfa158`

完成后核验八项文件与独立重算，核对两个历史对照、像素统计和十组差值。只归档匿名汇总，路径为 `docs/PATH_PALETTE_AUDIT.json`。

```bash
set -eu
(
  cd work/runs/maps-v1/path-palette
  test "$(wc -l < verified.sha256)" -eq 8
  flock -n run.lock sha256sum -c verified.sha256
)
bash tools/maps-1228-131/scripts/flux_container.sh env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  nice -n 17 python -m scripts.path_palette check
```
