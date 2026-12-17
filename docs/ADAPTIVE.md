# 4B 指令自适应融合与小目标对照

## 问题与对照

上一轮 [整景实验](SCENE_RESULTS.md) 在推理时关掉局部修正，新地区 IoU 提高，树冠边界却变差。这一轮让同一张图在不同指令下学习不同的修正强度。仍使用一份 Qwen3-VL-4B-Instruct 底座和一份联合增量，由中文指令选择任务。所有分支都使用同一套视觉特征，训练只用已有真值。

| 版本 | 起点 | 本轮指令 | 模型 |
| --- | --- | ---: | --- |
| half | full768-v1 | 6,000 | 上轮一半替换，作为本轮起点 |
| fresh | full768-v1 | 6,000 | 上轮全替换，保留新场景对照 |
| replay | half | 16,800 | 原局部融合结构续训 |
| adaptive | half | 16,800 | 与 replay 相同，另加指令门控和小目标头 |

比较 adaptive 与 replay 可以估计同一预算下两项结构改动的合计影响。相对 half 的变化同时包含更多训练步数、数据与结构，无法单独归因于扩切。两组只跑一个训练种子。

## 模型与开关

按实际解释器和检查点张量核对，原主干 4,437,815,808 参数。自适应版总计 4,439,700,462 参数，可训练 52,269,550 个，占 1.18%。其中视觉解冻层 50,384,896 个。门控新增 129,351 个，小目标头新增 11,669 个。视觉解冻层已包含在主干内。运行 `python -m scripts.model_summary runs/adaptive-v1/adaptive/final` 可在镜像内复核，结合[判读说明](REVIEW.md)查看私有结果图。

- `--native-fusion --adaptive-fusion` 用 Qwen 指令向量生成每个请求的 24 维滤波权重和偏置。它和局部特征逐位置点乘，再加上使用局部特征与全局预测的分任务空间分数。两倍 sigmoid 将局部残差系数限制在 0 和 2 之间。末层以零初始化，起点系数为 1。此处的权重作用于最终局部修正，原先局部编码器内的通道调制仍在。
- `--native-fusion --small-head` 在原图步幅 2 的共享局部特征上预测中心、偏移、宽高。主头提供停止梯度的中心和尺寸先验，大框先验衰减，网格内偏移在新网格重新学习。原图面积 ≤ 1,024 像素² 的框为正例，无小框图也参与背景监督。辅助损失系数 0.35。推理先按预测面积过滤辅助框，全部候选共用置信度 0.3、IoU 0.5 的 NMS 和总数上限 300。主头仍覆盖所有尺寸。
- 两项可独立启用，支持从原权重增设分支，恢复训练时要求结构匹配。推理命令不变，配置由检查点读取。新旧模型均能使用三类自然语言指令。

## 数据和日程

沿用 [186 景划分和 112 转 30 类规则](SCENES.md)，按蓝绿红近红外的 3、2、1 波段读取 RGB。153 景训练、33 景保留验证。训练区有 122 景能提供双类别窗口，其中 1 景此前已用尽。本次从剩余 121 景选 3,000 个不重叠的新窗口，排除原 600 个训练和 400 个验证坐标，并校验图像哈希。每个 512 方窗选两类，每类至少 512 有效像素。连同 half 保留的 300 窗，共 3,300 窗、6,600 条指令。30 类均有新增监督，但停机坪与跑道仅新增 2 条，且新地区验证只覆盖 26 类。

| 任务 | 指令数 | 组成 |
| --- | ---: | --- |
| 语义分割 | 9,600 | 7,200 条 30 类及 2,400 条其他来源 |
| 目标检测 | 3,600 | 868 条含小目标，共 1,299 个小框 |
| 变化检测 | 3,600 | 保留原来的 1,800 条，再加 900 对变化和 900 对无变化 |

两组使用同一训练清单、同一起点、同一图像顺序和种子 42。3,820 对同图请求合并后共 12,980 个训练单元，每 4 个累积更新一次，1 轮 3,245 步。全局 768，MS-SWIFT，文本末 4 层 LoRA，视觉末 4 层解冻，多尺度融合。主学习率 3e-5，视觉 1e-6，局部分支及新增模块 5e-4。验证时自动路由，掩膜阈值 0.5，框匹配 IoU ≥ 0.5。固定新场景 800 条、原三任务 9,412 条、新变化 22,248 对，另用 688 条做子集诊断，不累加样本量。

## 运行与恢复

私有服务器项目根目录下执行。使用已有镜像、只读原始挂载及项目工具，无需在宿主机安装包。先看状态，已完成或执行中的任务不再启动。

```bash
bash work/scripts/run_adaptive.sh status
# 仅在首次创建且已设置私有源目录 SRC 时使用，已有 audit.json 则跳过
SRC="$SRC" tools/check-source env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u -m scripts.adaptive_data
# 首次启动或核查后从完整检查点恢复
nohup bash work/scripts/run_adaptive.sh train >>logs/adaptive-v1.log 2>&1 </dev/null &
```

服务器输入为 `data/adaptive-v1`，输出为 `work/runs/adaptive-v1/{replay,adaptive}`。两个 GPU 分别跑一个完整实验。清单、验证、起点和窗口哈希固定在 `scripts/adaptive_experiment.py`。保留旧实验文件。只把汇总结果写入 Git。

## 结果、复查与离线页面

固定入口为[实验看板](RESULTS.md)。原工作区打开 `runs/dashboard/index.html` 可离线选择任意两组模型、查看任务明细、按地类排序。快照含最近同步时间。页面不连接外网，Git 页面随提交更新。历史合计与新结果均使用校验后的评测文件。

服务器首次启动复查时运行以下两个进程。已有相应进程时跳过。复查等待两组完成，随后在 GPU 0 上单独关闭小框头、固定门控，并生成 `work/runs/adaptive-v1/RESULTS.md` 和 `work/runs/dashboard/index.html`。再次生成报告时复用已有诊断。观察进程只在本轮运行期间使用，最长 8 小时。

```bash
nohup bash work/scripts/finish_adaptive.sh >>logs/adaptive-v1.report.log 2>&1 </dev/null &
nohup flock -n logs/dashboard.lock tools/container env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u -m scripts.dashboard --watch >>logs/dashboard.log 2>&1 </dev/null &
```

在原 Windows 项目用 PowerShell 7 执行 `& .\scripts\Sync-Dashboard.ps1` 拉取单个离线文件，参数 `-Watch` 每 75 秒同步一次，到完成或超时退出。保留原私有连接配置。重新生成时只提交汇总 Markdown 和完成版 HTML，不提交中间快照、连接信息、原图、日志或权重。
