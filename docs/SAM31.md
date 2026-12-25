# SAM 3.1 对 4B 遥感解译的补充效果

[本机看板](http://127.0.0.1:17869/#sam)展示进度、对照表和 13 个事先固定的案例。目标是量出 SAM 能否改善地类边界，能否在控制空图误报的同时找回小变化。4B 仍使用一份联合增量权重，SAM 冻结，仅参与本项独立推理试验。线上默认流程和训练标签保持原样。

## 模型与运行环境

- 从用户指定的 [GitCode 镜像](https://gitcode.com/hf_mirrors/facebook/sam3.1/tree/master)下载 `sam3.1_multiplex.pt`，镜像提交 `616acbee0b9ed4177f1f389e3c13594a0a1f6398`。对照 [Meta 官方模型](https://huggingface.co/facebook/sam3.1/tree/daa63191845a41281374e725f4c9e51c7a824460) 和镜像的 LFS 记录，实测文件大小 3,502,755,717 字节，SHA-256 为 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`。本地许可证随权重保留在服务器项目下的 `models/sam3.1/`。权重和第三方源码包均不入库。
- 按 [Meta 代码固定版本](https://github.com/facebookresearch/sam3/tree/8a0d491a3db545df8ef4a72893a01dbb5de8a33d) 构造 3.1 的图像检测与掩膜分支。读取前校验文件，使用 `weights_only=True`，严格加载 `detector.` 的 1,166 项，模型共 853,556,534 个参数。双时相分别编码，不使用 `tracker.` 的 457 项视频跟踪权重。[官方版本说明](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md)的多目标视频性能不能推导出遥感精度。
- [Dockerfile.sam31](../Dockerfile.sam31) 在已有 4B 镜像上单独构建推理镜像。仅在 Docker 内安装依赖、调整默认 CUDA 张量位置及 CPU 上的锁页内存和 ROI 运算精度。图像使用官方预处理，CPU BF16 自动混合精度。容器禁用网络、无 GPU 设备，权重、源码和输入只读。训练卡同时运行其他实验。

## 固定对照

沿用 [SAM 2.1 试验](SAM.md)的验证子集和同一批 4B CPU 预测。10 类卫星各 20 条分割指令。384 对双时相包括 96 对极小变化、128 对其他小变化和 160 对空标注。固定原始阈值 0.5。自动路由错误统一记空。七类为耕地、林地、水域、草地、居民地、道路和大棚。边界容差为原图 2 像素。全漏指预测与变化真值零交集。每对只要出现前景就计入空图响应，另计误报面积。子集没有较大变化，不能验证全库六项误报约束，也不能直接和全库 875 对漏检比较。

1. **同一份千问预测**。原始前景 logit 和路由逐条校验。各方案只读取 RGB 图像、指令与千问输出。先完成掩膜推理，再以标注计分。按空间组和图对分别做 2,000 次配对重采样。
2. **3.1 框提示**。复用 2.1 的候选、接收和边界规则。每张影像只编码一次。根据原图尺寸把外接框转换成归一化中心坐标与宽高，逐框重置提示。按原区域 IoU 乘以 SAM 置信度选出单个掩膜。对照仅修边、整块替换、修边与弱变化复核三种策略。2.1 同时使用点和框，3.1 使用框。两者的评分定义和模型尺寸也有差异，不能把差异都归因于版本。
3. **3.1 文字提示**。每期单独运行，取评分大于 0.5 的掩膜并集。由指令中的地类名称查[固定英文字典](../scripts/sam31.py)。变化检测用 `building`，提取双向新增和消失的建筑，允许 2 像素位置偏移，滤除少于 16 像素的八连通区域。这只覆盖了变化的一部分。即使千问无候选，也会运行文字提示。
4. **修边与文字融合**。单时相仅在有文字响应且千问 logit 绝对值小于 0.75 的像素采用文字预测。双时相在修边结果上补充千问 logit 至少为 −1.5 的建筑差异，保留其他地类变化。
5. **发布**。六个分片均完成，校验协议、各条预测摘要、4B 基线计数与 2.1 试验完全一致、固定样例的原图和真值一致后生成汇总。看板按 SHA-256 校验汇总与本机私有图库，显示千问及另外八种策略。没有完成时只展示对应进度和已核验的旧结果。

## 接续与复现

训练服务器项目根目录中已有权重、镜像和验证先验。先查看 `logs/sam31-part{0..5}.log`、`logs/sam31-publish.log` 和 `work/runs/sam31-v1/`。正在运行或已完成的任务无需再启动。评测脚本版本为 `tools/sam31-1225-02`。回归测试使用 `tools/sam31-1225-04`，增加旧演示数据只读挂载，协议内五个 Python 文件逐一对比无差异。Windows 本机复用一个 `scripts/Sync-Dashboard.ps1 -ThroughScale -Watch` 同步进程。

以下命令用于在新的工作区复现实验。准备同一份 [4B 先验与 2.1 基准](SAM.md)，按许可取得上述权重和 [固定源码包](https://codeload.github.com/facebookresearch/sam3/tar.gz/8a0d491a3db545df8ef4a72893a01dbb5de8a33d)，最小构建目录只放 Dockerfile.sam31 和改名为 sam31.tar.gz 的源码包。构建文件内已固定校验值。运行目录应包含 `work/runs`、`models`、`data`、`inputs` 及脚本目录。

```bash
docker build --pull=false -t qwen-mapping:sam31-cpu-1225 -f build-sam31/Dockerfile.sam31 build-sam31
runner=scripts/sam31_container.sh
bash "$runner" python -u -m scripts.sam31_panel prepare
for part in 0 1 2 3 4 5; do
  bash "$runner" python -u -m scripts.sam31_panel "$part" &
done
wait
bash "$runner" python -u -m scripts.sam31_panel publish
```

中断时只恢复没有进程且缺少 worker 标记的分片。保持同一代码和协议，已校验的中间结果自动复用。发布器等待超时后先排查分片和旧基准状态。完成后检查 `summary.json` 与 `private-sam.json` 的摘要对应关系。原始样本、先验、逐图统计和图库只供项目内部使用。
