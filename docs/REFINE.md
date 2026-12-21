# 4B 分割边界与小变化续训

2026 年 12 月 21 日启动。两个起点来自[周末实验](WEEKEND_RESULTS.md)的 joint4、small4，种子均为 42。每组都是一个 Qwen3-VL-4B-Instruct 底座和一份三任务联合增量，推理只需 RGB。两条起点分别做实验，不在推理时组合。

## 怎么比较

| 组别 | 每个起点的训练内容 | 主要比较 |
|---|---|---|
| 原权重 | 沿用上轮已核验的全量结果 | 起点 |
| control | 新变化图对与分割、检测回放，统一使用 joint4 的联合监督 | 相对起点的续训效果 |
| loss | control + 分割边界邻域与小变化正负监督 | 与 control 比较额外监督 |
| refined | loss + 共享特征和分任务的掩膜细化层 | 与 loss 比较结构增益，与 control 比较整套改动 |
| sides（追加） | refined + 大类分割边界内外两侧约束 | 与 refined 比较相同结构下的边界监督 |

12 月 21 日按北京时间 16 时截止。每个起点正式执行 refined、control 两组，各自从**原权重**独立续训 2,767 步。loss 和 sides 的四个正式组暂缓。160 步短测使用独立学习率调度，从相同原权重起步，结束后丢弃优化器状态。先跑 control 和 refined，时间允许时补充 loss 和 sides。只用一组训练种子。对 small4 来说，control 还引入了 joint4 的监督配置，不能把它相对原权重的变化全部归因于新增样本。

- 冻结训练清单 SHA-256 为 `13433e1d5e21e326cefd9e8708bce93e0bf7e614d95c0f67950698ceda62a197`。沿用 B 的指令槽位和图幅大小。分割 8,800 条，变化 3,600 条，检测 2,200 条。同图双指令 3,532 对，合计 11,068 个训练单元。固定种子 42，每四个单元更新一次。
- 从现有变化训练池排除已有实验清单及 full4、small4 使用过的图对。按第一期影像路径去重，沿用原始跨划分保护和像素校验。从 200,190 对训练候选里选 3,300 对，含空标注 1,800 对，变化面积 (0, 0.1%] 的 360 对、(0.1%, 1%] 的 690 对和大于 1% 的 450 对。另保留历史变化指令 300 条。没有按验证错误挑训练样本。文件去重无法证明所有区域互不重叠。
- 768 全局长边，原图局部分支，视觉最后四层、语言最后四层 rank 8 LoRA，多尺度与同图双指令。主学习率 1e-5，视觉 3e-7，局部 2e-4，预热比例 0.05。共同使用分割旋转翻转、同图排他 0.25、轮廓 Dice 0.15、单期亮度扰动、变化 Tversky 0.25，其他参数见 [refine.py](../scripts/refine.py)。
- 额外监督将分割边界周围两像素的 BCE 加权 0.08。只对变化面积 ≤1% 的正图，在每个标注前景像素的 5×5 邻域内鼓励至少一个前景像素命中，权重 0.08。背景响应不能满足命中要求。距离标注与无效区超过两像素的背景中，对分值最高的 0.5% 图幅像素施加低权重 0.015 的抑制，不足时用零损失补足。空标注也参与该项。
- 细化层读取指令调节后的局部特征、局部高频、四倍池化上下文和初始掩膜概率、局部最大值与极差。经共享投影、膨胀深度卷积与分任务子像素修正输出原图掩膜。修正头初始化为零。检测沿用原结构。联合可训练参数由 52,269,550 增到 52,271,286。旧增量仍可读取。

## 追加的边界实验

12 月 21 日 14 时追加。首次正式分割验证发现，两个起点的 control 和 refined 均有居民地外扩，精确率下降且召回率上升。为检验较窄的边界邻域是否足够，增加 sides。它只在 refined 的配置上加 `--land-sides .3`，不修改任何推理参数。本次只安排独立短测。由于追加设计参考了首轮验证结果，结论属于探索性发现，后续需用新区域独立复核。

对每条大类指令，在原像素网格计算距相反类别 3–6 像素的内外区域，距离取行列差的较大值。任一侧为空则跳过该掩膜的额外约束，半径 6 内有无效像素的位置全部排除。内侧 BCE 权重 0.4，外侧 0.6，分别按各自像素数取平均。原始 BCE、Dice、轮廓和边界邻域监督继续保留。该项覆盖十类，没有按验证集逐类调权。

## 看结果

[实测表与对照分析](REFINE_RESULTS.md)

[本机看板](http://127.0.0.1:17869/#refine) 按阶段追加经校验的结果。短测固定十类各 20 条新卫星指令，另有 224 对小变化（含 96 对极小变化）、160 对空标注。对每组原权重重新做同图短测。短测清单摘要为 `5ceaa14cc430d162176451f03eef235a107a23cbab4cb4e6e5353a492cfc01a0`。样本组成与全量不同，不能跨表比较。

正式评测沿用上轮相同验证清单、自由路由与阈值。掩膜按 logit ≥ 0 判前景，框置信阈值 0.3。分割看新旧卫星各 1,000 条及航空 420 条的类别平均 IoU 和原像素 ±2 的边界 F1，下拉可看十类。变化共 22,248 对，小变化 3,964 对，极小 803 对。零命中表示整对图与标注没有一个重合像素。同时看小变化像素精确率、召回率、IoU、12,603 对空标注图的预测面积及其中面积 ≥1% 的图对数。标注以建设用地变化为主，标注外响应仍需专家核实。旧任务回测 9,412 条。

同图比较按新卫星 79 个空间组或变化图对配对重采样 2,000 次。区间不包含训练随机性和多重比较校正。正式评测先看有无同时提升小变化命中和精确率，再检查整体变化、空图、分割边界及大类 IoU。保留原权重，不自动替换默认模型。

## 接续和复核

在原工作区先用以下命令检查两条队列。日志与权重只保存在服务器。禁止重复启动运行中的任务。

```powershell
& .\runs\handoff\Connect-Project.ps1 -Command 'date; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv; tail -n 3 logs/refine-lane*.log logs/refine-cutoff*.log logs/refine-watch.log; find work/runs/refine-v1 -maxdepth 1 -name "*.finished"'
& .\scripts\Sync-Dashboard.ps1 -ThroughRefine
& .\scripts\Start-Review.ps1
```

服务器上 `work/runs/refine-v1/pause-full` 记录截止时间的 Unix 秒数。保留标记，不自动续跑。原队列在控制组验证完成后收到退出码 75，若同时有对应的 `*-loss.paused`、日志写有 `Planned stop before full training` 且没有训练计划文件，表示按计划暂停。此时旧日志记录的 failed train 不代表已开始训练。其余错误需另行排查。

两条 `scripts/run_refine_cutoff.sh` 队列等候各自 GPU 锁，只有剩余至少 11 分钟才开始一组短测，预留 3 分钟退出。查看 `cutoff0.finished` 和 `cutoff1.finished`，以及汇总的 `cutoff=true, finished=true, done=false`。此处 done 只表示全部原定正式组是否跑完。此前创建的 sides 排队标记仅记录历史计划。

### 后续获准继续时

服务器已有容器、模型、冻结数据及周末产物。仅在首次生成或核对训练清单时运行 `tools/container env CUDA_VISIBLE_DEVICES= python -m scripts.refine_data`。先确认有新的训练安排并归档截止标记。已完成的阶段有单独的 done 标记。缺失完整检查点或评测残留时先核查，脚本会拒绝覆盖。确认对应进程已退出后，按需在服务器项目目录恢复单条队列或汇总。

```bash
umask 077
# 按需选择 0 或 1，一条命令只恢复一张卡。
gpu=0
nohup bash work/scripts/run_refine.sh "$gpu" >>"logs/refine-lane$gpu.log" 2>&1 </dev/null &
nohup flock -n logs/refine-watch.lock tools/container env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -u -m scripts.refine_report --watch >>logs/refine-watch.log 2>&1 </dev/null &
```

追加任务由 `bash work/scripts/run_refine.sh "$gpu" sides` 单独排队，等候原队列释放同卡锁，且要求该卡的 lane 完成标记存在。已排队时有 sides0.queued、sides1.queued，完成时为 sides0.finished、sides1.finished。若等待超时或原队列故障，先核查原队列和进程再恢复。

服务端在 `work/runs/refine-v1` 写入 summary.json 和 RESULTS.md。截止队列结束后，正式表只收录完整评测且通过配对核验的模型。本机通过 `Sync-Dashboard.ps1 -ThroughRefine -Watch` 同步，重启电脑或换登录会话后可重新启动。核对增量 SHA、评测清单、自动路由和 66 个私有图例后，仅将公开汇总与文档更新提交 Git。本机看板、样本、判读、私钥、权重与原始日志不提交。

### 同图演示

原工作区已有 `runs/refine-v1/遥感解译同图演示.html`，断网可用。变化选取 joint4 新增命中的中位数和最高交并比案例，另附一例新增漏检和一例空标注大响应。分割展示居民地、耕地、道路和大棚。案例用来解释错误，不能替代总体指标。

重新生成时，先同步带图看板，再用 PowerShell 7 执行 `& .\scripts\Build-RefineDemo.ps1`。如需重建私有案例数据，在有可用且获准使用的 GPU 时，以单卡容器运行 `python -m scripts.refine_cases`，核对输出 SHA 后将 `private-meeting.json` 下载至工作区的 `runs/refine-v1`。脚本复算两版掩膜并逐对核验命中、误报和漏检像素数。离线页内含原始样本及标注，只在本机使用。
