# 138 版 · 用生成编码修正地类分数

[本机进度](http://127.0.0.1:17869/#mpPathReader) · [输入生成器](PATH_PALETTE.md) · [读出结构](../qwen_rs/path_reader.py) · [训练与核验](../scripts/path_reader.py)

[137 版](PATH_REVIEW.md)在原多尺度分类图上有条件地采用了生成标签。131 版采用最高类别的生成图中，59.35% 的错分像素已经接近标准图例色。此处检验直接读取 FLUX.2 VAE 解码之前的 32 通道地图编码，能否用生成环节增加的信息改善分类。

## 预先固定的对照

| 方式 | 读出器输入 | 最终分数 |
|---|---|---|
| prior_skip | 仅由多尺度分类计算的初始地图编码 | 多尺度分类分数加读出器修正量 |
| map_skip | 生成器进一步结合影像与视觉特征后的完整地图编码 | 多尺度分类分数加读出器修正量 |
| map_only | 同一份完整地图编码 | 只用读出器输出 |

**主比较为 map_skip 减 prior_skip 的七类 mIoU。** 这两个读出器只改变输入，在训练开始时都精确复现原多尺度分类分数。另查 map_only 相对直接按最近图例色读取的效果。三组均有 29,744 个可训练参数，初始权重、样本次序、有效区、损失和优化器设置一致。末层权重和偏置全部从零开始。

沿用 131 版的 path_hard 生成头和 124 版 path_square 分类器，冻结原分类、生成器、SAM 3.1、FLUX.2 VAE 和千问 4B 视觉特征。读出器从 64 × 64 × 32 的编码得到 256 × 256 × 11 的分数，最后插值回 512 × 512。只使用 RGB 推理。训练集 9,100 幅，3,177 幅沿用训练集估计的相对位置校正。批量 8，4 轮 4,552 步，AdamW 峰值学习率 0.001。

验证集保持 500 幅原位图像、79 个空间组、1,000 条指令。按图核对原分类和生成 RGB 逐像素一致，再检查两组原始结果、三个读出器和十组差值。该实验不更新 4B 权重，也不改变变化和检测的默认调度。

## 接续

12 项测试和 16 张训练图两批试跑通过。检查初始输出、损失分化、冻结状态、保存和恢复。北京时间 12 月 28 日 05:33 启动，部署 `tools/maps-1228-138`，日志 `logs/maps-path-reader-138.log`，私有目录 `work/runs/maps-v1/path-reader`。计划 `44e82992b9f4de06ecfcc680802171662b2c4f0794567a361031cdef4997dd69`，试跑 `6ff451b04ee85d1f3faf915e8c94db7bdd5c26509bbe258252e25e50264ef34e`。

控制器 `scripts/run_path_reader.sh` 持有独立锁，按轮次保存训练，验证按图保存。不重复启动。等七项摘要和独立复算通过后，才将匿名结果归档到 `docs/PATH_READER_AUDIT.json`。

```bash
set -eu
(
  cd work/runs/maps-v1/path-reader
  test "$(wc -l < verified.sha256)" -eq 7
  flock -n run.lock sha256sum -c verified.sha256
)
bash tools/maps-1228-138/scripts/flux_container.sh env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  nice -n 17 python -m scripts.path_reader check
```
