# 早期独立基线脚本

基于 Qwen3-VL 的三个独立实验。水体分割和变化检测直接使用图像特征训练像素解码器。风机定位通过多模态指令微调输出矩形框。本页仅说明两个独立入口。使用联合训练和指令推理请看 [主文档](README.md)。仓库只包含代码和说明，数据、权重和训练结果由使用者在本地准备。

## 三条可分别验证的路径

| 任务 | 输入和训练目标 | 当前实现 | 首轮指标 |
|---|---|---|---|
| 水体分割 | 512×512 RGB，0/1 掩膜 | 冻结 Qwen3-VL 视觉编码器，取中层和末层的合并前特征，训练轻量解码器 | 前景 IoU、F1 |
| 二分类变化检测 | 1024×1024 两期配准影像，0/255 掩膜 | 两期共享视觉编码器，拼接特征绝对差与均值，训练解码器 | 变化区 IoU、F1 |
| 风机定位 | 512×512 RGB，XML 矩形框 | MS-SWIFT 4.x 在语言侧训练 LoRA，生成 0–1000 归一化框 | F1@0.5、截断目标召回、空图错误率、格式错误数 |

像素任务各自训练一个头，当前用命令行指定任务。训练时只加载本地稠密版 Qwen3-VL 权重中的 `model.visual.*`，不加载语言模型。两个头和检测 LoRA 可以复用同一底座，这些基线不使用联合模型的路由器。换架构时需要适配视觉层及图像预处理。若检测任务需要密集小目标、置信度排序和标准 mAP，建议增加独立检测头做对照。

## 从小样本开始

运行环境建议 Python 3.11。CPU 流程使用 PyTorch 2.8.0 和 torchvision 0.23.0 测试。请先安装与设备兼容的 PyTorch 和 torchvision。以下命令从仓库根目录运行，输出目录请用新名称。

准备三个 ZIP 文件。脚本按下表中的父目录和同名文件配对，支持公共顶层目录。若文件名不同，在脚本旁创建本地配置 `archives.local.json`，例如 `{"water":"my_water.zip"}`。

| 压缩包 | 结构与约定 |
|---|---|
| wind.zip | `images/*.png` 和 `annotations/*.xml`，VOC 类名 wind_turbine，框用像素边界坐标。提供带 image、source_group 列的 groups.csv |
| water.zip | `images/*.tif` 和 `labels/*.tif`，文件名为 场景名_行_列.tif |
| change.zip | `A/*.tif`、`B/*.tif` 和 `label/*.tif`，两期影像应配准 |

影像需为 RGB，掩膜为 8 位单通道。若只准备一个任务，向 prepare.py 传入 `--tasks water` 等参数，只运行对应实验。

```bash
python -m pip install -r requirements-pixels.txt
python prepare.py /path/to/archives
python -m unittest -v test_pipeline
python pixels.py water  --smoke --out runs/check-water
python pixels.py change --smoke --out runs/check-change
```

`--smoke` 仅使用两层随机初始化的小型 Qwen3-VL 视觉编码器和 128 像素输入。它可以验证反向传播、检查点重载和原尺寸掩膜输出，分数没有业务意义。`test_pipeline.py` 包括图像处理器对照、分组、模型载入、教师损失、框坐标和数据检查。

风机按来源分组，水体根据文件名推断原景。变化检测默认按样本 ID 划分，正式评测需要用 `--change-groups` 提供原景映射。默认只取少量样本检查流程，不用于报告模型性能。

## 用本地预训练模型跑基线

以下示例使用 Linux 和同机两张可见显卡。`MODEL` 指向含配置、处理器和 safetensors 的完整本地模型目录。先做一轮小样本检查并记录峰值显存，再调分辨率、批量和训练轮数。

```bash
export MODEL=/models/Qwen3-VL-4B-Instruct
CUDA_VISIBLE_DEVICES=0 python pixels.py water --model "$MODEL" --size 512 --epochs 2 --out runs/water-base
CUDA_VISIBLE_DEVICES=1 python pixels.py change --model "$MODEL" --size 512 --epochs 2 --out runs/change-base
```

两个任务可在不同终端并行跑。变化检测先缩放输入到 512，再用 `--size 1024` 做对照，损失和度量都在原始掩膜分辨率上计算。固定 0.5 阈值，按验证集前景 IoU 选取 `best.pt`，输出测试集 `test.json` 和 `predictions/*.png`。PNG 为像素掩膜，尚未生成地理配准成果。代码按二类掩膜无忽略值处理，约定水体 1、变化 255 为前景，需由数据提供方确认。

检测分支先用未微调的 Qwen 在固定测试集上推理，再训练并对比。准备与底座匹配的 CUDA 环境，安装检测依赖。可先追加 `--dry-run` 检查命令。非 BF16 显卡可传 `--dtype float16`。

```bash
python -m pip install -r requirements-swift.txt
export MODEL=/models/Qwen3-VL-4B-Instruct
CUDA_VISIBLE_DEVICES=0 python wind.py infer --model "$MODEL" --out runs/wind-base
CUDA_VISIBLE_DEVICES=0,1 python wind.py train --model "$MODEL" --gpus 2 --out runs/wind-lora
# 把下一行改成训练日志中按验证集选择的真实目录
export ADAPTER=/path/to/checkpoint-N
CUDA_VISIBLE_DEVICES=0 python wind.py infer --model "$MODEL" --adapter "$ADAPTER" --out runs/wind-adapted
```

两个推理目录下的 `metrics.json` 可直接对比。`wind.py` 用原始图像 ID 对齐预测，按 IoU 从高到低进行一对一匹配，格式错误按无预测处理并单列。缺失或重复样本会报错。测试输入 `swift_test.jsonl` 不含标准答案。无置信度输出时，该 F1 不能当作 AP。

## 扩充数据与接入教师

```bash
# 直接读取三个原始 ZIP，不需要原地解压。三个数量参数取 0 表示全量。
python prepare.py /mnt/delivery --wind 0 --water 0 --change 0 --out data/full \
  --change-groups /mnt/meta/change_groups.csv
# 训练和推理命令都追加 --data data/full
```

`change_groups.csv` 需包含 `sample_id,source_group`，编号不带扩展名。同一地块或相邻切片按共同来源分组。没有映射时可省略该参数来试跑。仅准备某项可使用 `--tasks wind` 等选项。脚本只适配当前三个包，新增数据需按类别、波段、坐标系及标签编码增加适配器。正式评测应固定区域和时间的独立人工测试集，跨批次查重，不要随新增数据重新分配旧测试样本。

1. **只用已有标注**。跑上述基线。如果确认标签是教师模型生成的硬标签，可将对应样本记作离线结果蒸馏。人工标注训练属于监督学习。
2. **拿到教师模型概率图**。对训练集离线推理，各任务单独存放原图对齐的 `<样本ID>.npy`，形状 H×W，前景概率在 [0,1] 内。像素分支支持额外的软标签 BCE。下例权重 0.3 是初始试验值。若只有二值掩膜，按伪标签管理，勿把 0/255 冒充概率。
3. **拿到教师检测框**。在新增训练影像上做置信度筛选与人工抽查，保留来源、模型版本与分数，再按 `prepare.swift_row` 的规范制作训练行。当前脚本只转换本地 XML，尚未对接教师推理接口。
4. **拿到中间特征**。再考虑空间网格对齐、投影层和特征损失。保持训练样本量、底座、训练步数和评测集一致，分别比较监督基线、加教师输出、再加特征的收益。推理时仅需学生侧模块。

```bash
CUDA_VISIBLE_DEVICES=0 python pixels.py water --model "$MODEL" --data data/full \
  --teacher /mnt/teacher/water --weight 0.3 --epochs 2 --out runs/water-soft
```

## 多卡训练

像素任务可以使用 torchrun。检测训练可调 `--gpus`、`--batch`、`--rank`、`--tokens` 等参数。普通 DDP 每张卡保留一份模型副本。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 pixels.py change \
  --model "$MODEL" --data data/full --size 1024 --batch 1 --epochs 3 --out runs/change-4gpu
```

本页的独立基线未做真实显卡、多机和预训练权重验证。检测分支的命令和坐标转换已检查，仍需在训练机确认软件版本、显存和实际收益。

参考 [Qwen3-VL 配置](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/config.json)、[MS-SWIFT 官方训练示例](https://swift.readthedocs.io/en/latest/BestPractices/Qwen3-VL-Best-Practice.html)、[Transformers 视觉编码器实现](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py) 和 [PyTorch DDP](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html)。
