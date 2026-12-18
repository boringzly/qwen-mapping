# 4B 周末实验队列

2026 年 12 月 18 日在两张卡上启动。首批 B77、C77 首先开跑，余下各 6 组自动接续。17 时 14 分在每卡首批队列后加入[第二批分割和变化对照及候补](SUNDAY.md)。上一轮 [A、B、C 已完成](EXTENSION_RESULTS.md)，周末结果另存。

## 预先确定的比较

沿用[三组对照](EXTENSION.md)的 Qwen3-VL-4B、RGB、长边 768、最后四层视觉解冻和 ms-swift。14 组均独立从 diverse 出发，每组仍用一份联合权重处理三项任务。未注明时使用 B 的训练清单、种子 42、1 轮 2,767 步。两张卡的进度互不依赖。

| 顺序 | GPU 0 | GPU 1 | 核心问题 |
| --- | --- | --- | --- |
| 1 | B77 | C77 | 以种子 77 复验新卫星和 15% 航空的差异 |
| 2 | low | low77 | 同种子比较 0%、5%、15% 航空，能否兼顾卫星边界和航空 |
| 3 | repeat | wide | 5,534 步等预算下，重复同一批图与增加 2,100 张新窗口的差异 |
| 4 | edge | contrast | 各自相对 B 检验分割边界监督和同图类别排序 |
| 5 | parcel_ref | parcel | 单指令对照与四川地块线监督，步数与来源权重匹配 |
| 6 | tiny | hard | 各自相对 B 检验小变化邻域监督和易混背景惩罚 |
| 7 | align | combo | 双时相局部对齐与预设组合分别相对 B 的收益及代价 |

- 5% 组使用 700 张旧卫星、1,960 张新卫星和 140 张航空。按 C 中的槽位选 90 张双正例和 50 张一正一空图，保持指令正负总量。比例按 2,800 张大类图计。
- repeat 把 B 清单复制一遍，wide 在第二份换入 343 景中另选的 2,100 个训练窗口，配对指令和正负状态不变。两份清单合并打乱，重复图只在各自那一份中组成指令对。两组各 22,136 个训练单元。不能将多训练一步的作用计为扩窗收益。
- edge 只在分割任务增加 0.25 的边界邻域损失。contrast 只将大类同图指令排序权重从 0.25 调至 0.5。
- [四川地块](PARCEL.md)选取有效面积至少一半的 420 张训练图，其中 405 张有边界、15 张仅背景。地块线正像素权重为 12，忽略 255。两组都从 B 中取同样的 420 个双指令单元换成单指令，对照保留原图首条语义指令。两组各有 14,180 条请求，3,112 对同图指令，共 11,068 个训练单元。单独比较这两组，避免把减少的请求数误当作地块监督效果。
- tiny 对真值占有效面积至多 1% 的正图对及其局部邻域增加权重 0.25。hard 仅在有变化的图对上，从距标注超过 2 像素的有效背景选损失最高的约 1%，增加权重 0.1。建设用地以外的真实变化可能漏标，需要检查被压低的预测。align 在原图步长 4 的特征上双向匹配 3 × 3 邻域，保留未对齐差异。combo 同时启用 edge、contrast、tiny、hard、align。单项归因看各自对照。

## 评测与查看

每组核验最终增量和训练清单，固定分割阈值 0.5、检测阈值 0.3，使用自动任务选择。复测原卫星、新卫星、航空及改写指令、原 800 条细类、22,248 对变化、9,412 条旧任务。小变化看 IoU、精确率、召回及零命中数，同时看极小变化和空图。地块两组另测 118 张同景留出，隔一列缓冲区。按中心线匹配计算原位及容差 1、2 像素的 F1 和预测与标注像素数之比。边界线本身和跨地区地类边界的效果分开解释。

原工作区本机入口为 `http://127.0.0.1:17869/#weekend`。服务器汇总进程约每 120 秒生成快照，本机跟踪进程约每 150 秒拉取一次，刷新页面并查看页首更新时间。已完成的 A、B、C 及上轮掩膜在下方独立展示。训练不依赖本机开机或聊天保持连接。Windows 休眠、关机或网络中断会影响本机更新。

## 恢复与复核

先在服务器项目根目录只读检查。输出放在 `work/runs/weekend-v1/`，与同名历史实验隔离。

```bash
bash work/scripts/run_weekend.sh status
bash work/scripts/run_sunday.sh status
tail -n 5 logs/weekend-lane0.log
tail -n 5 logs/weekend-lane1.log
tail -n 2 logs/weekend_report.log
nvidia-smi
```

有活动队列时不要重复启动。各阶段分别用容器运行，一张卡只有一条队列。脚本等待旧组验证完成及可用显存，连续等待约两小时未满足则暂停该卡。每阶段最多试两次，完整检查点可以恢复。两次失败会标记失败并继续其他组。没有完整检查点、验证目录残缺或清单不匹配时先检查原因，不覆盖历史文件。两条队列都结束仅代表调度完成，全部通过还需要 `summary.json` 中的 `done` 为真。

下面的命令仅用于相应进程已停止且需要接续时。先查完成标记、快照和独立日志，只启动缺失的进程。正常完成的组与阶段自动跳过。如果两条队列均已结束后重试失败项，应在重试结束后再单次运行汇总并同步。已追加队列时，等两个阶段都完成再判断最终状态。候补和超过启动时间的实验不算已完成，见[截止时间与状态](SUNDAY.md)。

```bash
umask 077
nohup bash work/scripts/run_weekend.sh 0 >>logs/weekend-lane0.log 2>&1 </dev/null &
nohup bash work/scripts/run_weekend.sh 1 >>logs/weekend-lane1.log 2>&1 </dev/null &
nohup flock -n logs/weekend_report.lock tools/container env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -u -m scripts.weekend_report --watch >>logs/weekend_report.log 2>&1 </dev/null &
```

服务器汇总需已有 A、B、C 完整看板，观察上限约 72 小时。Windows 用 `& .\scripts\Sync-Dashboard.ps1 -ThroughWeekend` 拉取一次，附加 `-Watch` 可跟踪约 74 小时或至两条队列结束。停止观察不会停止训练。若原本机判读服务未启动，用 `& .\scripts\Start-Review.ps1` 恢复。本机图集不上传 Git。

## 从原始数据复现

当前服务器上数据均已准备好。新环境先按 [A、B、C](EXTENSION.md) 和[地块清点](PARCEL.md)准备索引。容器内项目数据只读，仅将 `/data/seg-1218-v1/weekend` 和项目运行目录挂为可写。第一次以新增卫星和航空批次根目录为只读 `/source`，执行 `python -m scripts.weekend_more`。第二次改挂地块样本目录为只读 `/source`，执行 `python -m scripts.weekend_data`。清单摘要、全部参数与模型核验在 `scripts/weekend.py`。不要在已有冻结清单上重新抽样。
