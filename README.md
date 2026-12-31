# Qwen 遥感指令解译

[元旦 4B 连续实验](docs/HOLIDAY.md) · [本机队列与只读温度](http://127.0.0.1:17869/#mpHoliday) · [16 组配置](docs/HOLIDAY_PLAN.json)

两张卡分别比较一步制图和四步生成，聚焦大类分割、道路连续性、变化贴边和误报抑制。已排队的正式组在各自前序实验之后接续。

[12 月 31 日 · 建筑轮廓、道路连续性、变化贴边与直接矢量试验](docs/CARTOGRAPHY.md) · [几何判读看板](http://127.0.0.1:17869/#mpCarto) · [正式计划](docs/CARTO_PLAN.json)

冻结 4B 的几何小试已完成。支持用 `predict --vector` 输出指令对应的栅格、直接预测的线段和栅格矢量化的面。航空建筑标注包含成片村落，暂不能据此评价逐栋轮廓。两组正式对比已排在各自的整图试验之后。

[12 月 31 日 · 整幅地类图、双时相变化图斑与离散流匹配](docs/RASTER.md) · [本机制图看板](http://127.0.0.1:17869/#mpRaster) · [方法调研](docs/RASTER_RESEARCH.md)

完成冻结 4B 的三轮小试，整图生成改善了部分边界，面积重叠与道路连续性仍有不足。两组正式联合续训已在服务器排队，等待本卡前序任务。支持输出带空间参考的分类 GeoTIFF。小试权重单独保留，未切换默认模型。

[12 月 31 日 · 新增两组流匹配与动态指令实验](docs/FLOW.md) · [本机看板](http://127.0.0.1:17869/#mpGeneration)

在八组续训之后，每张卡追加一组。比较在生成掩膜时始终使用固定引导和根据当前掩膜逐步更新指令的差异，重点观察七类分割、边界、小变化漏检和空白误报。

[12 月 31 日 · 4B 扩量续训与生成式解译](docs/GENERATION.md) · [实验队列和同图对照](http://127.0.0.1:17869/#mpGeneration) · [完整参数](docs/GENERATION_PLAN.json)

八组均从 DINOv3 扩量模型出发，按卡等待上一批任务结束。比较 DINOv3 末两层微调、三层视觉特征融合、高分辨率分割、变化困难区域监督，以及相同参数量的四步标签扩散和直接预测。默认推理权重保持不变。

[12 月 30 日 · 地类语义、同义指令、Change3D 式联合编码与 DINOv3 卫星版](docs/JOINT.md) · [十组实验进度和同图比较](http://127.0.0.1:17869/#mpJoint)

截至 12 月 31 日上午，十组中七组已复核。DINOv3 扩量组的七类 mIoU 为 50.79%，整体变化 IoU 为 43.76%。相对上轮补检组，小变化全漏从 546 对降至 542 对，空白误报少 91 对，但空白误报像素增加 10.98%。[查看同训练量对照与误报明细](docs/JOINT.md)。

[12 月 30 日 · 卫星预训练编码器和小变化补检](docs/GEO.md) · [第四轮进度及同图掩膜](http://127.0.0.1:17869/#mpGeo) · [三轮实验结论](docs/REFINEMENT.md)

第四轮对照已复核。相对三轮，卫星特征与补检使七类 mIoU 提高 0.70 个百分点，小变化全漏从 584 对降至 546 对，空白误报从 1,982 对升至 2,110 对。默认推理保持不变。

[12 月 28 日 · 同一份 4B 调用多尺度地图专家](docs/PATH_DISPATCH.md) · [三任务验证对照](http://127.0.0.1:17869/#mpPathDispatch)

可选 `--experts auto-paths`。在 p_visual_kd 上相对 `auto-compact`，七类 mIoU 从 55.45% 到 55.96%（差异仍有不确定性），边界 F1 从 25.93% 到 26.83%，十类 mIoU 从 47.03% 到 46.96%。变化 IoU 保持 43.07%，小变化全漏 622 对，六项误报不变，检测 F1@50 保持 58.02%。需要单独挂载专家权重，默认推理不变。

[12 月 27 日 · 同一份 4B 权重自动调用专家](docs/AUTO_EXPERTS.md) · [本机三任务对照](http://127.0.0.1:17869/#mpAuto) · [单模型训练结果](docs/TRANSFER.md)

`python mapping.py predict` 加 `--experts auto` 可以按千问判断的任务选择专家。支持的单地类分割指令由千问视觉、SAM 3.1 和 FLUX.2 VAE 联合处理。通用双时相变化检测调用变化专家复核小面积预测。目标检测沿用原始框。查看 `result.json` 的 `experts.selected` 获取最终结果。开启此模式需要额外权重。默认仍为单模型。

在固定预测重放中，q_all 开启专家前后的七类 mIoU 为 45.90% 和 55.45%，边界 F1 为 18.45% 和 25.93%。整体变化 IoU 从 36.74% 到 36.92%，误报空图减少 302 对，小变化全漏增加 143 对。检测 F1@50 保持 58.17%。当前只验证固定问法和原有数据范围。

`--experts auto-review` 在准备替换小面积变化掩膜时，额外调用 RGB 与 FLUX.2 编码变化专家。对 q_all 固定预测重放，相对 `auto`，小变化全漏从 682 对降到 609 对，误报空图从 2,540 对增至 2,742 对。原千问单模型全漏为 539 对。原自动模式和单模型都保留。[使用方法与误报对照](docs/AUTO_EXPERTS.md)

[12 月 27 日 · 影像生成地图与颜色校核](docs/LAND_CODE_LOSS.md) · [逐类混淆与同图掩膜](http://127.0.0.1:17869/#mpLatentStudy) · [SAM 训练监督的单模型对照](docs/TRANSFER.md)

在 500 张卫星图、1,000 条指定地类指令上，加强跨地类单元的训练权重后，FLUX.2 VAE 生成图七类 mIoU 从 51.55% 提至 52.46%，边界 F1 从 15.29% 提至 21.36%。用同一专家的分类分支校核邻域和颜色后，两项分别为 54.88% 和 23.43%。可选 `--experts latent-boundary` 保留原始千问结果并额外输出校核前后地图与掩膜。使用原生 512×512 单张 RGB 和支持的单地类提取指令。

同一清单上，千问与 SAM 3.1 的独立分类分支也可以校核生成地图。局部偏移分支 `--experts sam-flux` 七类 mIoU 为 55.49%，边界 F1 为 25.35%。相对校正分支 `--experts sam-flux-centered` 两项分别为 55.45% 和 25.93%。两者的区域精度相对各自分类分支均无明确提升，默认模式保持不变。

[12 月 26 日 · 4B 三任务完整对照](docs/SCALE_CHANGE_FULL.md) · [独立专业模型](docs/SPECIALIST.md) · [同图判读](http://127.0.0.1:17869/#maps)

四组扩量后的 4B 均比原模型少漏小变化，并且六项误报都下降。等权组整体变化 IoU 最高（36.85%）。提高学习率后小变化全漏最少（735 对）。再加查询解码的七类 mIoU（45.76%）和小变化 IoU（20.54%）最高。可用 `--experts temporal` 同时查看千问与变化专业模型的预测，保留千问主结果。

[12 月 26 日 · 大类分割四组续训](docs/LAND_SUPPORT.md) · [查看联合监督前后掩膜](http://127.0.0.1:17869/#maps)

同样续训四轮，外接专家加逐图 Dice 和缺席类别抑制后，七类边界 F1 从 22.54% 提到 23.07%，七类 mIoU 从 54.65% 到 54.71%，区域增益尚不确定。可用 `--experts support` 试用联合监督。SAM 3.1 整图特征融合另做三组对照。

[12 月 26 日 · SAM 3.1 修边与误差范围](docs/FUSION_SAM.md)

在原融合专家上，两侧确认使七类边界 F1 从 20.75% 提高到 21.19%，七类 mIoU 几乎不变。局部修边无法找回周围缺失的道路等地物。优先改善整片识别，再细化边界。

[12 月 26 日 · 四组 4B 分割对照](docs/SCALE_SEGMENT_FULL.md) · [FLUX.2 同图纠错](docs/FLUX_DRAFT.md) · [本机看板](http://127.0.0.1:17869/#maps)

在同一扩量训练集上，主干与视觉学习率一起提高后，七类 mIoU 提高 2.12 个百分点，边界 F1 提高 1.62 个百分点。另在 178 张卫星影像上验证用 FLUX.2 修正专家初稿的效果。

[12 月 26 日 · 高分辨率融合专家与空标误报](docs/MAP_PYRAMID.md) · [查看边界、真值与误差](http://127.0.0.1:17869/#maps)

在固定的 500 张卫星图上，外接高分辨率专家的七类 mIoU 为 54.35%，边界 F1 为 22.16%。相对原融合，空标误报多 142,948 个像素。使用 `predict --experts pyramid` 可以保留 4B 原始掩膜，同时导出专家掩膜、类别图和彩色地图。限原生 512×512 单张 RGB 的已支持单类分割指令。

[12 月 26 日 · 两组 4B 联合权重的完整三任务对照](docs/SCALE_CHANGE.md) · [小变化漏检和六项误报](http://127.0.0.1:17869/#maps)

固定验证集的小变化全漏从 875 对降至常规解码 735 对、查询解码 753 对。两组六项误报都减少，但较大变化的像素召回率和检测 F1 有回退。

[12 月 26 日 · 千问视觉与 FLUX 编码融合及三图投票](docs/MAP_FUSION.md) · [查看掩膜和分歧区](http://127.0.0.1:17869/#maps)

固定卫星验证集上，外接融合地图专家七类 mIoU 为 53.78%，三图投票为 53.90%。使用 `predict --experts fusion` 或 `predict --experts vote` 试用。两者需要额外权重，适用于 512×512 RGB 单图和已支持的单地类提取指令。原 4B 默认推理保持不变。

[周末 · 千问、SAM 3.1、FLUX.2 地图标签与专业模型](docs/MAP_WEEKEND.md) · [地图专家看板](http://127.0.0.1:17869/#maps) · [六组联合解码实测](docs/CASCADE_RESULTS.md)

[12 月 25 日 · 4B 与 SAM 3.1 同图对照](docs/SAM31.md) · [本机实时看板](http://127.0.0.1:17869/#sam) · [联合解码](docs/CASCADE.md) · [掩膜查询](docs/QUERY.md) · [扩量实验](docs/SCALE.md) · [训练交接](docs/HANDOFF.md)

千问联合模型继续使用单份权重。看板按验证阶段更新七类分割、边界 F1、小变化找回质量和空标注响应。固定子集上的 SAM 3.1 辅助推理单独比较，默认推理保持不变。

[12 月 24 日 · 4B 指令边界、多尺度解码和双时相对齐](docs/DETAIL.md) · [上轮结构实测](docs/ATLAS_EFFECTS.md)

[4B 分割边界与小变化续训](docs/REFINE.md) · [实测对照](docs/REFINE_RESULTS.md) · [离线指标看板](docs/4B-refine.html) · [原工作区图像看板](http://127.0.0.1:17869/#refine)

本轮从 joint4 和 small4 独立出发。4 组正式验证、8 组独立短测已完成。与相同步数的直接续训相比，加强监督并细化掩膜的小变化完全漏检分别少 205、168 对，但小变化像素精确率和 IoU 均下降。保留原模型。

[周末 34 组实测](docs/WEEKEND_RESULTS.md) · [周末离线交互看板](docs/4B-weekend.html) · [卫星与航空三组实测](docs/EXTENSION_RESULTS.md) · [周末首批](docs/WEEKEND.md) · [追加分割与变化实验](docs/SUNDAY.md) · [换账号接续](docs/HANDOFF.md)

4B 等步数比较中，新增卫星样本让新区域十类平均 IoU 提高 0.738 个百分点，边界 F1 提高 0.391 个百分点。加入 15% 航空图后，航空七类平均 IoU 提高 10.436 个百分点。小变化仍需改善精确率。

[4B 近红外七组实测](docs/NIR_RESULTS.md) · [训练与纯 RGB 部署](docs/NIR.md) · [新增卫星和航空数据](docs/EXTENSION.md)

186 景实验中，近红外辅助蒸馏未稳定提高纯 RGB 的十类平均 IoU。默认推理只需要 RGB。

[固定实验看板](docs/RESULTS.md) · [大类分割与变化实测](docs/LAND_RESULTS.md) · [大类映射](docs/LAND.md) · [变化与边界结构](docs/MASKS.md) · [十类补充与多尺寸实测](docs/OBJECTS_RESULTS.md) · [4B 自适应局部融合与小目标头](docs/ADAPTIVE.md) · [整景分割实测](docs/SCENE_RESULTS.md)

[新账号与新会话接手指南](docs/HANDOFF.md) · [4B 原图局部与全局融合](docs/NATIVE.md) · [4B 八组实测](docs/NIGHT_RESULTS.md) · [夜间实验配置](docs/NIGHT.md) · [变化检测正负样本实验](docs/CHANGE.md) · [512 与 768 对照](docs/COMPARISON.md) · [实验记录](docs/EXPERIMENTS.md) · [768 全量运行脚本](scripts/run768.sh)

一个模型接收中文指令和影像，输出二值掩膜或矩形框。默认底座为 [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)。训练直接使用已有标注，无需教师模型。训练入口使用 [MS-SWIFT](https://github.com/modelscope/ms-swift) 4.6.2 的 Python Trainer，推理只依赖 PyTorch、Transformers 和图像处理库。

近期实验包括 [4B 原图融合结果](docs/NATIVE_RESULTS.md)、[112 类转 30 类的整景分割对照](docs/SCENES.md)和[逐类实测及跨任务变化](docs/SCENE_RESULTS.md)。`--native-fusion` 保持全局输入尺寸并增加原始 RGB 局部分支。旧权重仍可加载。

| 指令示例 | 输入 | 输出 |
|---|---|---|
| 提取水体 | 一张影像 | 原图大小的水体掩膜 |
| 检测两期影像的变化区域 | 前后两张对齐影像 | 原图大小的变化掩膜 |
| 框出所有风机 | 一张影像 | 像素坐标 xyxy 和置信度 |

示例对应内置训练标签。模型仅学习训练集覆盖的任务和类别。新增类别需要相应的指令与标注。路由器在三个任务中选择一个，暂不支持一条指令同时请求多个任务，也不会可靠拒绝未见过的类别。

## 快速开始

以下命令从仓库根目录运行。仓库不含用户影像、标注、模型权重或训练结果。使用已包含 CUDA、PyTorch、torchvision 和 uv 的基础镜像构建训练镜像。将 `BASE_IMAGE` 设为该镜像的名称和标签。构建时只向 Docker 传递 Dockerfile，不会把本地样本放进镜像。

```bash
docker build --build-arg BASE_IMAGE="${BASE_IMAGE:?}" -t qwen-mapping:4b - < Dockerfile
mkdir -p runs
run_mapping() {
  docker run --rm --gpus all --network none --shm-size 4g --cap-drop ALL \
    -v "$PWD:/project:ro" -v "$PWD/runs:/project/runs" -v "${MODELS_DIR:?}:/models:ro" \
    -e PYTHONDONTWRITEBYTECODE=1 -w /project qwen-mapping:4b "$@"
}
export MODELS_DIR=/path/to/models
run_mapping python -m unittest -v test_instruction test_swift_training
```

下文的 Python 与 torchrun 命令在容器内执行，在宿主机可用上面的 Bash 函数 `run_mapping` 作为命令前缀。准备数据时还需单独挂载原始数据目录和可写的输出目录。训练与推理使用本地模型目录。集成测试会在临时目录创建合成影像、三类指令和小型 MoE，验证 MS-SWIFT 的训练、恢复检查点和参数更新。无需下载预训练权重。旧版数据测试使用 `python -m unittest -v test_pipeline`。

### 准备训练集

可复用旧版 `data/demo`，或按下面任意一种方法准备新数据。

**已有三种 ZIP**。参见 [压缩包结构](BASELINES.md#从小样本开始)。命令默认抽取小样本，三个数量参数设为 0 则读取整包。`--change-groups` 接收带 `sample_id,source_group` 两列的 CSV。省略后仅按样本编号划分变化检测数据，不能据此宣称跨区域泛化。

```bash
python prepare.py /path/to/archives --out data/demo
python prepare.py /path/to/archives --wind 0 --water 0 --change 0 \
  --change-groups /path/to/groups.csv --out data/full
```

内置样本在读取时生成不同措辞。同图监督包含水体与非水体、变化与未变化、全部风机与仅完整风机。反选只适用于完整标注且没有忽略像素的二值掩膜。验证和测试使用保留措辞。自定义记录可以精确控制每条指令对应的标签。

**自定义 JSONL**。在 `--data` 目录提供 `instructions_train.jsonl` 和 `instructions_val.jsonl`。有独立测试集时再提供 `instructions_test.jsonl`，此时可用 `--split test`。每行一个样本，split 与文件名中的 train、val、test 一致。训练集必须含三种任务。

```jsonl
{"id":"s1","group":"scene-1","split":"train","task":"segment","instruction":"提取水体","images":["img/s1.png"],"size":[512,512],"mask":"label/s1.png","foreground":1}
{"id":"c1","group":"scene-2","split":"train","task":"change","instruction":"标记两期之间发生变化的区域","images":["A/c1.tif","B/c1.tif"],"size":[1024,1024],"mask":"label/c1.png","foreground":255}
{"id":"d1","group":"scene-3","split":"train","task":"detect","instruction":"框出全部风机","images":["img/d1.png"],"size":[512,512],"boxes":[{"xyxy":[64,128,256,384]}]}
```

- 路径相对数据目录，size 顺序为宽、高。影像为 8 位 RGB，掩膜为单通道 8 位图。默认背景为 0，前景取 foreground。
- 同一多类掩膜可以按指令查询不同类别。例如 `"class_ids":[0,1,2],"foreground":2,"ignore_index":255` 将 2 作为目标，0 和 1 作为背景，255 不计入损失和指标。请列全合法编码，未声明的值会报错。
- 框按原图像素边界给出，右下边界可等于图宽、图高。空目标用空数组。当前为单指令查询检测，框的类别由指令限定。
- 同一原景或同一区域切出的样本应使用同一 group。程序检查跨集合的组名和路径重复。相邻区域、重命名副本和两期配准仍需单独核查。
- 同一影像可以对应多条不同指令，每条指令应提供自己的真值。建议按场景划分后再扩写指令，加入无目标、无变化和难区样本。

### 训练

先用小型随机权重跑通数据、反向传播和保存。`--smoke` 只在 CPU 上验证代码，使用简化字表，不适合评判模型效果。

```bash
python mapping.py train --smoke dense --data data/demo --epochs 1 --out runs/demo
python mapping.py train --smoke moe --expert-layers 1 --max-steps 6 --out runs/demo-moe
```

正式示例使用同机两张卡，每个进程一次处理一条指令，梯度累积 4 步。先用 `--max-steps 5` 测量显存。模型目录需要包含完整的配置、分词器和分片权重。省略 `--model` 时使用默认 Hugging Face 模型 ID。离线使用本地目录并设置 `HF_HUB_OFFLINE=1`。

```bash
export MODEL=/models/Qwen3-VL-4B-Instruct
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 mapping.py train \
  --model "$MODEL" --data data/full --size 512 --rank 8 --text-layers 4 \
  --accumulate 4 --lr 0.0002 --epochs 3 --out runs/4b
```

单卡把 `torchrun --standalone --nproc-per-node=2` 换成 `python`。`--size` 表示输入长边，按 32 的倍数缩放并尽量保持宽高比。小目标或微小变化需要对比更高分辨率。默认保存最近两个 epoch 检查点和末轮 `final`。续训使用同一训练参数并增加 `--resume runs/4b/checkpoint-N`，其中 N 替换为实际步数。Windows 无法创建符号链接时，直接使用编号目录。正式检查点只保存可训练参数，推理时需要同一底座。`final` 用于推理，带优化器状态的编号目录用于续训。

前景稀少时，可通过 `--segment-pos-weight` 和 `--change-pos-weight` 分别调整语义分割与变化检测的二元交叉熵正样本权重。两者默认均为 1，不影响 Dice 项和检测损失。增大权重可能带来更多误报，请固定验证集与阈值比较前景 IoU。

### 从小规模试训扩展到 512 分辨率

已有同底座的小规模联合检查点时，以下命令从该权重开始一个新训练阶段。训练集来自 `data/full/instructions_train.jsonl`，验证集来自 `data/full/instructions_val.jsonl`。请先确认旧检查点没有使用本次验证影像训练。从原始底座开始时去掉 `--init-from` 即可。

```bash
torchrun --standalone --nproc-per-node=2 mapping.py train \
  --model /models/Qwen3-VL-4B-Instruct --init-from runs/pilot/final \
  --data data/full --size 512 --epochs 1 --accumulate 2 --workers 2 \
  --vision-layers 2 --vision-lr 5e-6 --lr 1.5e-4 --warmup-ratio 0.03 \
  --segment-pos-weight 2 --change-pos-weight 8 --balance-sources \
  --box-iou-weight 1 --center-pos-weight 2 --no-checkpoint-text \
  --save-steps 500 --out runs/full512
```

- `--init-from` 加载已训练的参数，重新建立优化器和学习率计划。允许修改分辨率和增加解冻的视觉块。底座路径、LoRA 秩、语言层数、专家层数须匹配。新增的视觉块从底座初始化。若同一次训练中断，用 `--resume runs/full512/checkpoint-N` 替换 `--init-from runs/pilot/final`，保持其他训练参数和数据不变。
- 解冻的视觉块保留 FP32 参数，CUDA 前向使用混合精度。视觉学习率默认是主学习率的 5%，两组使用同一预热和衰减计划。示例关闭语言层梯度检查点以加速，显存紧张时可删除 `--no-checkpoint-text`。
- 每条指令可用 `dataset` 指定来源。启用 `--balance-sources` 后，空间损失权重与「任务内来源数 × 该来源的指令数」的平方根成反比，按全训练集均值归一化。缺少来源字段时按原始任务名分组。此项只影响训练损失，保留所有指令，验证按原始计数汇总。
- `--box-iou-weight` 增加正样本中心处的 GIoU 损失，默认 0。`--center-pos-weight` 缩放检测中心正样本的 focal loss，默认 1。二者不改变推理阈值。
- `--save-steps` 按优化器步数保存可恢复检查点，最近两份自动保留。训练结束后另存 `final`。调整卡数时，可通过梯度累积控制每步的总指令数。

### 自然语言推理与评测

推理时只提供检查点、指令和影像，无需任务 ID。各命令使用新的输出目录。

```bash
export CKPT=runs/4b/final
python mapping.py predict --checkpoint "$CKPT" --prompt "提取水体" \
  --images /path/to/s1.png --out runs/water-result
python mapping.py predict --checkpoint "$CKPT" --prompt "检测两期影像的变化区域" \
  --images /path/to/before.tif /path/to/after.tif --out runs/change-result
python mapping.py predict --checkpoint "$CKPT" --prompt "框出所有风机" \
  --images /path/to/d1.png --threshold 0.3 --out runs/wind-result
python mapping.py evaluate --checkpoint "$CKPT" --data data/full --split val --out runs/validation
```

`result.json` 记录指令、路由和结果信息。像素任务同时导出 `mask.png`，前景为 255，输出不带空间参考。检测结果为经非极大值抑制的框。一个网格位置仅能表示一个中心，同格密集目标仍可能漏检。图数与预测任务不符会报错，请检查输入和路由。路由概率与检测置信度均未校准。

训练日志中的验证损失使用真实任务选择解码器。单独执行 `evaluate` 才会按预测任务走完整路径，统计按不同措辞去重的指令准确率、错误指令、混淆矩阵、前景 IoU/F1、检测 F1@0.5 及空图错误数。评测按任务和指令变体分别汇总。建议按验证集表现选检查点和检测阈值，最后用 `--split test` 评测。

多卡评测按记录序号分片，末尾不足时不补重复样本。各进程汇总命中、误报和漏报计数后再计算指标。`by_source` 提供分来源结果，`detector_thresholds` 可额外比较多个检测阈值，`metrics` 始终使用 `--threshold` 指定的主阈值。

```bash
torchrun --standalone --nproc-per-node=2 mapping.py evaluate \
  --checkpoint runs/full512/final --data data/full --split val \
  --threshold 0.3 --extra-thresholds 0.15 0.2 0.25 0.4 --out runs/full512/validation
```

## 模型和扩展点

1. `qwen_rs/backbone.py` 先加载完整官方检查点，再取图文主干。前向顺序为用户文字、影像、助手前缀。视觉编码器只运行一次，保留中间层和末层合并前的空间特征。Qwen 的图像 token 同时保留指令上下文。
2. `qwen_rs/model.py` 用因果注意力下仅包含文字上下文的指令特征选择任务。视觉特征与图像 token 融合，指令和助手位置的图文特征调节每个通道。变化检测融合两期特征的绝对差与均值。分割和变化检测使用 BCE 与 Dice，检测采用中心热图和偏移、宽高回归。
3. `qwen_rs/swift_trainer.py` 扩展 MS-SWIFT 的 Trainer 和 Template。路由交叉熵按类别频率加权，与空间损失联合反向传播。默认训练路由器、融合层、三个解码器和末尾四个语言层的 Q/V LoRA。`--rank 0` 可关闭 LoRA。`--vision-layers 2` 可解冻最后两个视觉块。默认使用非重入式文字层梯度检查点。
4. 切换 MoE 时用 `--model /models/Qwen3-VL-30B-A3B-Instruct` 开始新训练。模型根据 `config.json` 选择 Dense 或 MoE 实现并推导维度。MoE 默认参与前向，`--expert-layers 1` 额外解冻最后一个稀疏层的整组专家参数，专家门控保持冻结。不同底座的适配器不能直接互换。当前多卡采用数据并行，每卡需要容纳底座副本，未配置跨卡参数分片。请根据单卡显存实测。
5. `pixels.py` 和 `wind.py` 保留为[独立基线](BASELINES.md)。联合模型直接训练像素与目标框，不需要生成描述文本。

CPU 测试覆盖缩小版 Dense 和 MoE 的联合训练、梯度、保存和恢复。真实 4B 权重已在双卡上跑通联合训练、视觉层更新与断点恢复。30B MoE 尚未进行实机训练验证。
