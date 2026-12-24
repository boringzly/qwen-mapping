# 4B 小变化候选区域、局部精细分割和困难负样本

12 月 24 日 14:25 将 rescue-v1 排入队列，16:35 按用户决定提前到[上一轮](DETAIL.md)最后两组之前。每张卡各自交接。[本机看板](http://127.0.0.1:17869/#rescue)展示阶段、漏检和误报、找回质量、分割及目标检测，变化验证完成后在[同图比较](http://127.0.0.1:17869/#ten-gallery)追加固定样例。未验证的指标留空，默认推理模型保持不变。

## 目标与参照

现有变化验证集 22,248 对，3,964 对小变化的前景占比为正且不超过 1%，其中 803 对不超过 0.1%。完全漏检要求预测与真值零重合。使用原图坐标、自动路由、掩膜阈值 0.5，框阈值 0.3。训练、挖掘和损失均不读取验证反馈。数据以建设用地变化为主，空标注响应是按当前真值统计的误报，仍可能包含漏标。

A 批相对 tiles 的达标规则在训练前固定。全漏必须少于 875 对，下表六项均不得增加。用未四舍五入的整数判定。误报面积以标注外像素数衡量，不跨分辨率折算为地表面积。B 批复验只与 tiles77 比，观察改善方向是否一致。

| 核验项 | A 批上限 |
|---|---:|
| 12,603 对空标注中有任意响应 | 2,785 对 |
| 空标注中预测面积 ≥0.1% | 1,749 对 |
| 空标注中预测面积 ≥1% | 617 对 |
| 空标注误报像素 | 12,089,723 |
| 小变化图对误报像素 | 19,290,706 |
| 全部图对误报像素 | 97,883,073 |

另查小变化 IoU、已有命中丢失、净找回、找回中 IoU 达 10% 的数量，以及所有小变化中 IoU 达 10%、25%、50% 的数量。单个重合像素就可能改变漏检数，入选前仍应检查掩膜质量、分割边界和其他任务。这里反复使用同一验证集，最终效果还需独立区域验证。

## 模型与训练

固定 Qwen3-VL-4B、MS-SWIFT、768 长边、原生 RGB、末四层视觉微调和一份联合增量权重。各组独立从相同 local 权重开始，均保留上轮 `--change-decoder 0.08`。不叠加上一轮的指令边界、多尺度解码和双时相对齐。每组 14,500 条指令，3,532 对同图双指令，10,968 个训练单元，梯度累积 4，单卡一轮 2,742 步。A、B 分别用原清单和种子 42、77。每个批次的训练清单与其对照一致。

| [开关](../qwen_rs/proposals.py) | 计算与监督 |
|---|---|
| `--change-proposal 0.12` | 16×16 像素网格汇聚双时相差异、指令条件特征、原小变化头和粗掩膜，预测候选区域概率。用平衡正负区域的焦点损失训练。推理时用软概率控制逐像素修正，初始修正为零。新增 21,793 个参数 |
| `--local-mask 0.12` | 在原网格上每 32 像素计算 64×64 重叠窗口。含标注变化的窗口按局部 Dice 和正像素对数损失监督，弱化大面积窗口，完全未提议的真值也有梯度 |
| `--hard-negative 0.035` | 每次前向在训练图上筛选最难的背景区域。排除距标注前景和无效区域 4 像素以内的窗口，16×16 区域各取一次响应峰值，按总窗口数取最高 1%，至少一个且只用合格窗口。空图和有变化图都可参与 |

后两项只用于训练，无新增推理参数。训练入口和断点校验在 [swift_trainer.py](../qwen_rs/swift_trainer.py)，旧检查点默认关闭新开关。新增候选头的模型有 52,320,640 个可训练参数，其余组有 52,298,847 个。普通推理仍使用 `mapping.py predict`。

## 实验顺序

| 本卡顺序 | GPU 1 | GPU 0 |
|---|---|---|
| 交接前 | 完成 hires 复测 | 完成 fusion77 变化验证和复测 |
| 1 | rescue · 三项联合 | proposal · 候选区域 |
| 2 | window · 局部监督 | mining · 困难负样本 |
| 3 | proposal_window · 候选与局部 | proposal_mining · 候选与困难负样本 |
| 4 | window_mining · 局部与困难负样本 | rescue77 · B 批三项联合复验 |
| 交接后 | spatial · 指令边界与多尺度 | temporal · 多尺度与双时相对齐 |

[A 批七组和历史对照](../scripts/rescue.py)覆盖三项开关的全部组合。报告比较各组与同批参照，并将联合组与三种双项组逐一对照。B 批同时更换随机种子和部分变化训练数据。

## 接续

专项使用 `tools/rescue-1224-03`，上一轮继续使用 `tools/detail-1224-03`。两个代码副本都通过项目原 Docker 镜像运行。当前[优先队列](../scripts/prioritize_rescue.sh)已启动，先核对实时状态和日志，避免重复开跑。

```bash
tail -n 4 logs/rescue-priority*.log logs/{detail,rescue}-report.log
cat work/runs/rescue-v1/priority.plan
grep -H . work/runs/{detail,rescue}-v1/*.state
nvidia-smi --query-gpu=index,temperature.gpu,memory.used,utilization.gpu --format=csv
```

- 16:35 运行 `tools/rescue-priority-1224-01/scripts/prioritize_rescue.sh --arm`，替代原逐卡启动方式。它先在两个原镜像入口核对各自计划，保留两轮 ready.json、检查点和阶段标记。每卡独立等待在途阶段正常结束并释放原锁，按已有 .done 跳过完成阶段。GPU 0 在原变化验证后由新队列执行 fusion77 的 legacy 复测。两组后移实验依然使用原清单和原参数。
- 交接时 `detail-v1/stop` 是 `rescue-v1/priority.handoff` 的硬链接。两卡取得原锁后，脚本只自动清理自己创建且签名一致的交接标记。不要手动删除它。人工暂停可使用 `rescue-v1/stop`。恢复前检查旧进程、四类锁、失败原因与阶段结果。仅在优先队列已退出且核验通过时，使用 `bash tools/rescue-priority-1224-01/scripts/prioritize_rescue.sh --resume`，不要并行启动旧的 run_detail.sh。
- 每卡的最后一组专项完成后会写入该卡专项 complete 状态并继续后移组。专项逐组成绩照常发布。两张卡都跑完后移组且 detail 最终报告已生成，才写入专项两个 lane.finished，保证合并看板继续刷新到最后一组。若等候最终报告超时，先查 detail 报告进程及诊断记录。
- [报告](../scripts/detail_report.py)每 90 秒从上一轮看板合并已核验结果，最长 72 小时。若进程已退出，可用 `bash tools/rescue-1224-03/scripts/atlas_container.sh env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -u -m scripts.detail_report --rescue --watch` 恢复。最终聚合表在 `work/runs/rescue-v1/RESULTS.md`。
- 本机同步为 `& .\scripts\Sync-Dashboard.ps1 -ThroughRescue -Watch`，每 120 秒更新。依赖原工作区本机连接配置。私有图库、日志、权重、逐对明细和专家判读留在本地或训练服务器。

## 12 月 24 日夜间接续

16:51 启动[夜间补充队列](../scripts/run_balance.sh)，服务器副本为 `tools/balance-1224-01`。原来的四组专项和后移实验仍保持各卡原顺序。本卡 detail 队列写入 lane.finished 并释放 GPU 锁后，核验本卡两轮状态、显存、暂停标志和磁盘。两卡互不等待。专项合并看板最后写入的 rescue-v1/lane.finished 不是每卡可用的判据。

所有补充实验均保持 A 批、种子 42、4B local 父权重、训练单元、优化步数、验证集及阈值不变。[参数配置](../scripts/balance.py)以三项联合为参照，候选分支权重保持 0.12。每组只改变以下一项权重。检验减轻背景抑制能否找回小变化、加强抑制能否减少误报，以及局部监督是否过强或过弱。仍以 tiles 全漏低于 875 对、六项误报均不增加判定。

| 本卡顺序 | GPU 1 | GPU 0 |
|---|---|---|
| 第一组 | weak_neg 困难负样本 0.035 → 0.015 | strong_neg 困难负样本 0.035 → 0.07 |
| 第二组 | strong_local 局部监督 0.12 → 0.24 | weak_local 局部监督 0.12 → 0.06 |

北京时间 12 月 25 日 08:00 截止新开补充组，之后未启动组标为 deferred，保留空值。已经启动的训练及三个验证阶段继续完成。队列或主机故障、人工暂停、资源冲突时保留现场，不能强制抢卡。查看 `logs/balance-lane{0,1}.log`、`logs/balance-report.log`、`work/runs/balance-v1/*.state` 和各组日志。若原进程已退出且原因已解决，确认没有人工暂停和占用，再从服务器项目根目录用 `bash tools/balance-1224-01/scripts/run_balance.sh 1` 或末尾参数 0 接续原卡。已完成的阶段不会重复。上游优先队列仍按前文恢复。

[夜间报告](../scripts/balance_report.py)每 90 秒合并已核验结果和原看板。正常运行不必重启。仅在报告进程退出且仍有待更新项目时，执行 `bash tools/balance-1224-01/scripts/atlas_container.sh env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -u -m scripts.balance_report --watch`。本机看板切到 `& .\scripts\Sync-Dashboard.ps1 -ThroughBalance -Watch`，覆盖上述各轮、私有样例和专家判读。最终报告在 `work/runs/balance-v1/RESULTS.md`。

## 验证记录

已核验两批训练及验证清单、父权重和两组对照。原镜像 CPU 完成真实 4B、1024×1024 双时相训练样本的前向与反向，三个新损失均为有限正值，原小变化头、候选分支和视觉层均有非零梯度。小模型通过 MS-SWIFT 断点恢复与连续训练一致性检查。隔离临时目录回放历史八组数据，通过 11 项配对、每组 66 个样例及最终报告检查。回放数据没有写入正式实验。
