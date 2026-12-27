# 新会话接手指南

更新于 2026 年 12 月 27 日。先读[周末地图专家计划](MAP_WEEKEND.md)、[查询解码](QUERY.md)、[扩量计划](SCALE.md)和[实验记录](EXPERIMENTS.md)。先查实时状态，避免重复启动。

## 当前实验

**12 月 27 日 19:43（北京时间）。** 107、111、113、118 四版均已完成并复核。按各自部署的 CPU 镜像另行执行了 check，文件摘要、已封存预测与原对照全部通过。仅同步四份匿名汇总。见[直接生成](MAP_REGISTRATION.md)、[细类辅助](LAND_HIERARCHY.md)、[整图地类判断](LAND_PRESENCE.md)和[校正后再复核](REGISTERED_REVIEW.md)。[看板](http://127.0.0.1:17869/#mpGenDiff)增加原始生成颜色、掩膜、混淆方向和分母说明。对齐后直接生成的七类 mIoU 为 54.04%。复核分类后为 55.51%，与同有效区未校正组几乎相同。未替换默认推理。

- 19:42:59 的两卡训练进度分别为 p_light 5,495、q_light 5,205 / 6,792。仍等训练、分割、变化、检测四项标记与完整报告，按 18:40 交接复核。控制器和后备队列未改。磁盘余 615 GB。最近每卡 60 次分钟采样，0 卡峰值 89°C、软件温控 41 次，1 卡峰值 85°C、软件温控 1 次。均未采到硬件温控或新 Xid。继续观察 `logs/maps-gpu-1225.csv`，未改设备设置。
- 99 版进度 12,200 / 22,248，108 版持锁等候。按[双时相复核](TEMPORAL_BALANCE.md)先确认 13 项摘要及 `anchor_differences`。保持队列，不重启。
- [116 版](GENERATED_READER.md)已完成训练，验证进度标记 120 / 500。[117 版分区地类判断](REGION_PRESENCE.md)在 `tools/maps-1227-117` 启动，日志 `logs/maps-region-presence-117.log`。训练完成，验证进度标记 20 / 500。已重读 145,600 个区域的十类计数。两组各自持锁。等各自七项摘要齐全后，按各自文档单独重放并确认原对照一致，再同步 `docs/GENERATED_READER_AUDIT.json` 和 `docs/REGION_PRESENCE_AUDIT.json`。117 版只改分割专家，主比较为分区相对整图，不跨不同边界模型算增益。

## 18:40 交接

**12 月 27 日 18:40（北京时间）。** [高视觉学习率和双专家监督](TRANSFER.md)的 p_visual_kd、q_visual_kd 已完成三任务验证、4B 核验、同结构配对与固定调度复算。68、81、106b 版分别执行了独立 check。114 版在 `tools/maps-1227-114` 对每种结构做四组配对统计，全部八组原始、调度后变化计数均已核对。115 版在 `tools/maps-1227-115` 做真实变化命令行验证，[六组得失样图](http://127.0.0.1:17869/#mpVisualCases)只在本机和私有服务器保留。五例千问原始计数在 CPU 与原评测之间有差异，六例分支、结果类别和两个变化专家的计数都吻合。未改默认推理。

- 查询 4B 单模型七类 mIoU 46.78%。常规 p_visual_kd 调用 auto-compact 后七类 55.45%、边界 F1 25.93%、变化 IoU 43.07%、小变化 IoU 23.45%、全漏 622 对、检测 F1@50 58.02%。相对同一份 4B 全漏多 100 对，六项误报均下降。新增 146 对全漏中 92 对换成了错位的非空预测。关注 108 版区域筛选，相比只清空，位置错误更值得处理。不同参照的误报结论不可混用。
- 两卡训练 p_light、q_light，18:39 完整进度报告为 1,990、1,880 / 6,792 步。等 train、segment、change、legacy 四项标记、状态和完整实时报告齐全后，按 14:27 的 68 和 81 版分别做 `scripts.transfer_audit p_light q_light` 和 `scripts.transfer_controls p_light q_light` 以及 `--check`，与同结构 both 比监督权重。106b 不支持 light。主队列余下 edge_kd、visual_all，后备控制器仍等待，保持原顺序。磁盘余 616 GB，0 卡风扇达到 100%，温度一度 88°C，18:39 已回到 84°C，留意温控和 Xid。未更改设备设置。
- 107 版验证 340 / 500，111 版 360 / 500，113 版 340 / 500。均持锁。完成后分别按 [107](MAP_REGISTRATION.md)、[111](LAND_HIERARCHY.md)、[113](LAND_PRESENCE.md) 检查 8、7、7 项摘要并独立重放，再核对原对照和归档。99 版进度 10,080 / 22,248，108 版等待全部 13 项摘要。仍按[原要求](TEMPORAL_BALANCE.md)核查 anchor_differences。
- [116 版生成地图解码](GENERATED_READER.md)18:34 在 `tools/maps-1227-116` 低优先级 CPU 镜像启动。日志 `logs/maps-generated-reader-116.log`，18:39 完成训练 450 / 4,552 步。主比较 `read_generated` 相对 `center_sharp`。验证时要求冻结生成的 RGB 逐像素重现，复核后才归档 `docs/GENERATED_READER_AUDIT.json`。看板已支持进度和核验后逐类对照。运行中不要重启。

## 17:37 交接

**12 月 27 日 17:37（北京时间）。** [113 版地类判别器](LAND_PRESENCE.md)已在 `tools/maps-1227-113` 的独立 CPU 镜像中训练。日志 `logs/maps-land-presence-113.log`，1,150 / 4,552 步。已重读第一轮检查点，10 类训练图数完整，三种用法共用同一份参数和优化器。等七项摘要、另一次独立重放和对照全部通过，再归档 `docs/LAND_PRESENCE_AUDIT.json`。看板支持[进度、逐类错误和同图对照](http://127.0.0.1:17869/#mpPresence)。未更换默认模型。

两卡 p_visual_kd 和 q_visual_kd 的 change 仍在运行，核验步骤见 14:27。99 版八个分片已验证 7,840 / 22,248 对，108 版等待。107 版验证至 120 / 500 幅，111 版训练至 4,450 / 4,552 步。原控制器和锁正常，磁盘余 619 GB，不要重复启动。

## 17:30 交接

**12 月 27 日 17:30（北京时间）。** [109 版](LAND_LINES.md)完成并核验，边界两侧对比提高七类边界 F1 1.74 个百分点，七类 mIoU 未确认提高。[112 版](LAND_ERROR_DISTANCE.md)复算七组地图的十类指令，距离分组计数全部吻合。[看板](http://127.0.0.1:17869/#mpErrorRange)可按类检查近距离误差和整图未识别。假设按真值纠错的数值只用于诊断。未改动线上推理。

- 两卡 p_visual_kd 和 q_visual_kd 仍在 change。完成后按 14:27 交接复核。99 版八个分片合计 7,540 / 22,248，108 版等待。107 版校正地图生成训练完成，验证 100 / 500。[111 版](LAND_HIERARCHY.md)训练 3,950 / 4,552，尚未验证。控制器正常，磁盘余 620 GB，不要重启。

## 16:29 交接

**12 月 27 日 16:29（北京时间）。** [110 版](LAND_HIERARCHY.md)已从 452 景训练原图的对齐标签取回 9,100 张训练切片的 30 类标注，合并回大类后逐像素相同。三项摘要和独立重读均通过。[本机看板](http://127.0.0.1:17869/#mpHierarchy)已核对 11 组编码的训练覆盖。使用原训练数据，未增加影像，未改默认推理。

- [111 版](LAND_HIERARCHY.md)三组在 `tools/maps-1227-111` 独立 CPU 容器续训至 300 / 4,552 步，日志 `logs/maps-land-hierarchy-111.log`。主比较 `hier_fine` 相对 `hier_broad`。等七项摘要、独立 check 和原对照核验通过，再归档 `docs/LAND_HIERARCHY_AUDIT.json`。分割精度尚无结论。
- 107 版校正生成地图的 3,177 对目标已重新编码完毕，进入训练，100 / 4,552 步。109 版两组已训练完，验证 140 / 500。完成后分别按[107 版](MAP_REGISTRATION.md)和[109 版](LAND_LINES.md)复核。看板已支持进度与核验后的对照。
- 两卡 p_visual_kd 和 q_visual_kd 已有 train、segment 标记，正在跑 change。等 change、legacy 标记、状态和完整实时报告后按 14:27 交接复核。99 版八片合计约 5,560 / 22,248，108 版仍在等待。全部控制器持锁，不要重启。磁盘余约 620 GB，未见新 Xid。

## 15:30 交接

**12 月 27 日 15:30（北京时间）。** [104 版](LAND_LINES.md)三组已完成，六项摘要和额外一次独立复算全部一致。[本机看板](http://127.0.0.1:17869/#mpLines)有十类指令的同图对比、边界得失和道路误报来源。细线加权相对原始分辨率未加权组，边界 F1 提高 1.59 个百分点，七类 mIoU 降低 1.11 个百分点。未替换默认推理。

- 两张 GPU 正在训练 p_visual_kd、q_visual_kd，约 4,990、4,930 / 6,792 步。主队列和后备控制器都在，各自等三项验证完成后按下方 14:27 交接核查，切勿重复起任务。原盘余 625 GB，两卡仍有软件温控，未见硬件温控和新 Xid。
- 109 版已在 `tools/maps-1227-109` 独立低优先级 CPU 容器训练两组细线对照，日志 `logs/maps-land-contrast-109.log`，15:29 过 200 / 4,552 步。完成后按[细线实验记录](LAND_LINES.md)复核七项摘要、原两组对照和独立重算，归档 `docs/LAND_CONTRAST_AUDIT.json`，看板有[进度和复核后同图对照](http://127.0.0.1:17869/#mpContrast)。
- 99 版八个分片约 3,580 / 22,248 对。108 版已在 `tools/maps-1227-108` 通过训练样本检查，持 `cd-components/run.lock` 等待 99 版 13 项摘要，日志 `logs/maps-cd-components-108.log`。未开始全量统计。若原 joint 逐对不符，先排查，不能把 108 版当成已核验。按[变化检测复核](TEMPORAL_BALANCE.md)依次确认 99 和 108，再归档汇总与补充结果看板。107 版原位与校正地图重新编码到 1,725 / 3,177，之后自动训练。运行中不要重复启动。
- 本次所有新部署仅使用已有 CPU 镜像，未动两卡队列。代码和计划按原文件字节校验，使用各自部署复核。只提交匿名汇总。

## 14:27 交接

**12 月 27 日 14:27（北京时间）。** [4B 视觉学习率实验](TRANSFER.md)两组与 [106 版调度对照](VISION_ROUTES_AUDIT.json)均已独立复算并归档。查询解码单模型七类 mIoU 46.22%，变化 IoU 37.43%，小变化全漏 753 → 680 对，四项误报增加。常规解码全漏 735 → 722 对，六项误报下降。未更换默认推理。[本机看板](http://127.0.0.1:17869/#mpVision)已核对四组单模型与专家对照、逐类跳转和六项误报。

- 两张 GPU 正在训练 p_visual_kd 和 q_visual_kd，14:23 约 1,445、1,440 / 6,792 步。两条主队列和后备控制器保持原样。等两组 train、segment、change、legacy 标记、状态 complete 和进度报告全部齐全后，先用 `tools/maps-1226-68` 的 `scripts.transfer_audit p_visual_kd q_visual_kd` 及 `--check`，再用 `tools/maps-1227-81` 的 `scripts.transfer_controls p_visual_kd q_visual_kd` 及 `--check`。与 both 和 vision 的配对意义不同。按摘要核对归档 `docs/TRANSFER_AUDITS`。如要单独比较高低学习率对联合调度的影响，106b 版支持 `scripts.vision_routes visual_kd` 依次加 prepare、score、check，结果目录 `work/runs/maps-v1/vision-routes/visual_kd`，与 vision 分开。106 初版单元测试夹具维度错误，未跑评测，已在 106b 修复。最近磁盘余 626 GB，两卡软件温控时有触发，未见硬件温控或新 Xid。
- 99 版四组变化专家已完成训练并冻结，八个分片在预测，14:26 合计进度 1,440 / 22,248。控制器仍持锁，日志 `logs/maps-cd-balance-99.log`。待 13 项摘要齐全后按[双时相复核](TEMPORAL_BALANCE.md)检查。104 版三组原分辨率分割已完成 4,552 步，进度 140 / 500 幅。等六项摘要齐全后按[细线复核](LAND_LINES.md)操作。
- [107 版](MAP_REGISTRATION.md)在 `tools/maps-1227-107`，日志 `logs/maps-registered-107.log`。先重新编码 3,177 对训练地图，再三组共同训练和验证。不要另起容器重复缓存或训练。完成后核对八项摘要、独立 check，再归档 `docs/MAP_REGISTRATION_AUDIT.json`。看板已支持四阶段进度和核验后同图对照。计划绑定 CRLF 的 Python 与 LF 的 Shell 文件，复核直接使用服务器原部署。

## 13:31 交接

**12 月 27 日 13:31（北京时间）。** [105 版细线复核](LAND_LINES.md)已完成。对 SAM 3.1 锐化引导的 FLUX.2 VAE 生成图，恢复连续细线后七类边界 F1 由 23.02% 提至 24.85%，但七类 mIoU 仅从 53.83% 到 53.88%，差值区间跨零。四种处理的全图错误都增加。给定地类的后处理结果单列，自动推理保持不变。已在[本机看板](http://127.0.0.1:17869/#mpTrace)核对 28 个生成对照、十类样图及道路直达按钮。

- 104 版三组原始分辨率分割已训练 1,050 / 4,552 步。使用 `tools/maps-1227-104` 和 `work/runs/maps-v1/land-lines`。日志 `logs/maps-land-lines-104.log`，控制器自动验证、复算，持有 `run.lock`。等六项摘要齐全后按[复核步骤](LAND_LINES.md)检查，核对 SHA-256 后只归档 `docs/LAND_LINES_AUDIT.json`。看板已支持进度、配对对照和图库，优先比较 line_thin 与 line_native，同时看道路精确率和空标误报。
- 99 版四组变化专家到 2,850 / 3,300 步。先查 `logs/maps-cd-balance-99.log` 和锁，控制器会接续分片验证。沿用[双时相复核](TEMPORAL_BALANCE.md)流程。保持现有训练和验证任务。
- 两卡 p_vision、q_vision 正在评测变化，训练与分割标记齐全。等两组四项标记、状态 complete 和进度报告全部齐全，再用 `tools/maps-1226-68` 的 `scripts.transfer_audit p_vision q_vision` 及 `--check`，只归档同名匿名汇总。两组没有专家监督，不用 transfer_controls。后续 visual_kd 才与 both、vision 分别配对。GPU 锁正常，候补队列等待，余 629 GB，未见新 Xid。

## 12:34 交接

**12 月 27 日 12:34（北京时间）。** [大范围复核](TEMPORAL_BALANCE.md)的 12 份检查点均已复算。与各自原自动融合相比，六项误报全部减少，小变化 IoU 增加 1.24 至 1.35 个百分点，但每组全漏增加 2 至 7 对。新增 [`--experts auto-compact`](AUTO_EXPERTS.md) 可选命令。p_all 组合七类分割 55.45%、边界 25.93%、变化 42.98%、小变化 23.48%、全漏 626 对、检测 57.81%。默认保持不变，离 80% 仍有差距。

- 99 版四组双时相专家在 CPU 镜像中独立续训到 700 / 3,300 步。沿用 `tools/maps-1227-99` 和 `work/runs/maps-v1/cd-balance`。不要另开训练或验证。先看日志 `logs/maps-cd-balance-99.log` 和锁，控制器将依次冻结、按 8 个分片预测、封存再计分。按[完整复核步骤](TEMPORAL_BALANCE.md)核对原专家与重跑结果。
- 两卡 p_vision 与 q_vision 已完成 6,792 步训练和分割评测，正在做变化评测。两组的后续旧验证集和全部标记齐全、实时状态确认 complete 后，才用 `scripts.transfer_audit p_vision q_vision` 和 `--check` 复算。原控制器与两条候补队列仍在，磁盘余 629 GB。软件温控间歇触发，未见硬件温控和新 Xid。
- 100 版调度对照请用提交 `cd144a9` 或服务器原目录，保持当时的代码摘要。101 版通过 19 项测试、两次三任务复算和 p_all 实际六次推理。102 版已核对[四例得失](http://127.0.0.1:17869/#mpDualCD)的 28 张图与放大。图库和验证预测只保存在私有环境。原 97、98 版可继续使用。
- [93 版区域汇总](LAND_CONTEXT.md)与 [103 版误差分析](LAND_ZONE_AUDIT.json)已独立复算。逐格修正主要改善内部。直接生成地图对边界带道路召回仅 19.30%，下一步优先研究如何保留细线。若做新实验，训练中只用训练集标注派生的边界与细线，不读取验证区标签或分区。

## 11:26 交接

**12 月 27 日 11:26（北京时间）。** [双时相专家](TEMPORAL_FUSION.md)已完成全部 22,248 对，73、89、96、97 版复算完成，匿名汇总已归档。新增 [`--experts auto-fusion`](AUTO_EXPERTS.md) 可选模式，q_land 变化 IoU 37.02% → 42.92%，小变化全漏 723 → 777 对。总误报像素增加，默认方式保持不变。保留原部署 `tools/maps-1227-97`。98 版在 `work/runs/maps-v1/fusion-gallery` 的私有图库已通过复核。浏览器核对了[八个双时相对照](http://127.0.0.1:17869/#mpFusionCD)、[四个检查点和四组样例](http://127.0.0.1:17869/#mpAutoFusion)，32 张图及放大均通过。

- 93 版区域验证到 440 / 500，完成后按[复核流程](LAND_CONTEXT.md)操作。两张显卡的 p_vision、q_vision 分别至 4,790 和 4,965 / 6,792 步，两卡使用率 96%、93%，磁盘余 630 GB。观察到软件温控，未见硬件温控。后续有队列，勿重启。下轮优先核对视觉组完整验证进度，分开检查小变化漏检和较大变化误报像素。汇报请区分联合系统与 4B 单模型。

## 10:20 交接

**12 月 27 日 10:20（北京时间）。** [强监督 4B](TRANSFER.md)两组完成全部验证，68 版原始汇总、81 版配对对照与 94 版变化复核均经双次核验，已归档 6 份匿名汇总。0.8 权重下两组小变化全漏均减少，但定位质量、边界和误报都变差。两卡自动接续 p_vision、q_vision，10:19 分别到 1,455 和 1,520 / 6,792 步。完成三套验证后只做 `scripts.transfer_audit p_vision q_vision` 和带 `--check` 的复算，视觉组不使用专家监督。两卡还有后续队列，勿重启。磁盘剩约 630 GB，观测到软件温控，未见硬件温控或新 Xid。

- [88 版生成与 95 版复核](LAND_CODE_LOSS.md)均已完成。88 版七个文件校验和独立复算一致，95 版两次复算、六个文件摘要一致。原部署 `tools/maps-1227-88` 和 `tools/maps-1227-95` 保留。只归档两个数值汇总，原图和掩膜保留在私有目录。看板[地图生成](http://127.0.0.1:17869/#mpLatentStudy)已核对 24 种模式的 2,110 个图位、放大和 9 组差值，另核对 12 个单模型、10 个训练对照和变化复核图。
- 93 版区域对照已训练 4,552 步，首张验证图已完成。待控制器完成后按[复核流程](LAND_CONTEXT.md)接续。双时相 cd-fusion 至 21,856 / 22,248 对。73 版和 89 版仍按锁等待，按[双时相复核](TEMPORAL_FUSION.md)检查后续完整评分。保留现有调度方式。

## 09:14 交接

**12 月 27 日 09:14（北京时间）。** [93 版区域信息与地类占比](LAND_CONTEXT.md)已通过 16 项测试和 16 张训练图试跑，CPU 镜像内三组实训已到 100 / 4,552 步。部署 `tools/maps-1227-93`，独立目录 `work/runs/maps-v1/land-context-v2`，日志 `logs/maps-land-context-93.log`。92 版在断点测试阶段发现旧加载器绑定了其他组名称，未开训，保留其准备目录。请勿重启正常作业。看板[区域对照](http://127.0.0.1:17869/#mpRegion)在归档完整复算前仅显示进度。09:15 浏览器已核对三组进度、原有四组复核样例和 1,570 个地图图位。

- 两卡 p_strong、q_strong 已有训练与分割标记，正在评测变化。两组均完成旧验证集评测并更新进度文件后，先运行 `scripts.transfer_audit p_strong q_strong` 再运行 `scripts.transfer_controls p_strong q_strong`，各自带 `--check` 复算。主要对照是同结构的 both，监督权重 0.30 对 0.80。
- 88 版生成地图已验证 400 / 500 图，双时相融合已验证 20,192 / 22,248 对。73 和 89 版局部匹配复核按锁串行等待。尚无这几组的完整新结论。

**12 月 27 日 08:17（北京时间）。** [90 版可选双专家复核](AUTO_EXPERTS.md)使用 `tools/maps-1227-90` 的 `mapping.py predict --experts auto-review`。原始结果、第一位专家与复核专家掩膜均保留。第二位仅在第一位建议替换时运行。22 项测试、两例真实推理通过。91 版另按四种结果各取一对复核，实际推理和私有图库复算通过。CPU 与 GPU 的千问像素计数不完全相同，实际选择和样例命中判定一致。请继续用原 GPU 记录计算完整对照。

- [看板](http://127.0.0.1:17869/#mpAuto)选择 q_all 和 RGB 加 FLUX.2 编码，显示四对同图判读。服务器 `work/runs/maps-v1/decision-gallery`，部署 `tools/maps-1227-91`。只读核查用 `python -m scripts.decision_gallery check`。保留私有图库及原部署，无需再次推理。08:19 已在浏览器核对四组图、32 个图位、弹窗及三组复核数字。一次手工刷新遇到文件占用，原页面保留，后续自动刷新已成功。同步脚本为 Windows 短暂占用加入了有限重试，已用临时文件模拟验证。运行中的监控不重启，下次启动采用该改动。
- p_strong、q_strong 均已训练完毕，正在按序验证，暂不报告精度。双时相 cd-fusion 进度 18,728 / 22,248 对，73 版、89 版 match 均持有等待锁。88 版验证 180 / 500 图。磁盘剩约 632 GB。以下是各组的复核顺序。

## 变化复核与待核验结果

**12 月 27 日 08:08（北京时间）。** [89 版变化复核](AUTO_EXPERTS.md)通过 13 项测试。RGB 加 VAE 复核组已完成两次复算和摘要核对，[结果](DECISION_RGB_VAE_AUDIT.json)与[本机看板](http://127.0.0.1:17869/#mpAuto)已同步。q_all 相比原自动模式少漏 73 对，空图误报多 202 对。三份检查点的对照、六项误报及原有图库通过浏览器核对。

- 22 版双时相 cd-fusion 合计 18,512 / 22,248 对。等待 73 版复算完毕，按[文档](TEMPORAL_FUSION.md)核验并归档 `docs/TEMPORAL_FUSION_AUDIT.json`。89 版 match 复核已排好，日志 `logs/maps-decision-match-89.log`，等 73 版释放锁后自动接续。保持 `tools/maps-1227-89` 冻结，含原自动入口的代码摘要。待 `work/runs/maps-v1/decision-match` 锁释放，检查其中两项 `verified.sha256` 并在 89 版容器执行 `python -m scripts.decision_review match check`。按 SHA-256 核对后把该目录 `audit.json` 存为 `docs/DECISION_MATCH_AUDIT.json`。看板在两份归档齐全后增加第二个选择项。无需重新训练。
- 88 版已训练完毕，正在逐图验证，08:07 到 140 / 500。p_strong、q_strong 正陆续转入评测，三项验证未完成，后续核验流程见下文。两张卡的原始调度和后备控制器保持不动。可用磁盘约 632 GB。

## 同组校正和地图生成进度

**12 月 27 日 07:04（北京时间）。** [80 版同组校正](LAND_OFFSETS.md)完成。控制器已退出，6 项摘要与独立复算通过，[汇总](LAND_GROUP_AUDIT.json)已归档。同一有效区内增加 3,318 张训练标注位置校正后，七类边界 F1 增加 0.295 个百分点，七类 mIoU 差值区间跨零，保留原调用方式。看板的同组校正入口、10 种同图对照、18 种地图模式、三组自动调度和 88 版训练进度均通过浏览器实测。

- [88 版地图生成](LAND_CODE_LOSS.md)于 07:00 正式启动，07:04 到 600 / 4,552 步。仅使用 `tools/maps-1227-88`、`work/runs/maps-v1/palette-guidance-v3` 和 `logs/maps-palette-guidance-88.log`。86、87 版在试跑时发现 SAM 缓存来源及与千问索引同名的问题，未启动正式训练。88 版分别核验两个索引，15 项测试、训练图两步试跑和原生 RGB 三路解码均通过。原生 RGB 测试使用旧生成层和临时目录。训练、逐图验证、汇总与复算由一个控制器顺序执行。等待锁释放和七项摘要齐全后，按文档独立复算，再按 SHA-256 归档 `docs/PALETTE_GUIDANCE_AUDIT.json`。看板在此之前只显示进度。
- 22 版双时相 cd-fusion 六分片合计 16,848 / 22,248 对，73 版已排好，等待完整结果与原锁释放。按[双时相复核](TEMPORAL_FUSION.md)接续。p_strong、q_strong 正常运行，07:03 进度 3,545、3,595 / 6,792，完成后的复核步骤见下节。两卡后面各有五组和两组后备，勿重启。当前磁盘剩约 633 GB，两卡仍有软件温控，未见近期 Xid 或硬件温控。

## 统一调度与上次队列状态

**12 月 27 日 06:10（北京时间）。** p_all、q_all 三项任务均验证完成，68 版原始结果、81 版配对对照和 85 版变化专家选择复算均已独立复核并归档。[自动调度](AUTO_EXPERTS.md)使用 83 版固定预测重放，84 版在镜像内真实执行三个任务各一组开关对照，结果均符合预期。服务器命令入口用 `tools/maps-1227-84`。q_all 的七类 mIoU 与边界 F1 升至 55.45%、25.93%，变化 IoU 为 36.92%，空图误报少 302 对，同时小变化全漏从 539 到 682 对。仍须显式传 `--experts auto`。本机[看板](http://127.0.0.1:17869/#mpAuto)对照三份 4B 检查点、清空与非空换图各自的影响。

- p_strong、q_strong 于 05:52 接续训练，06:09 约 845、850 / 6,792 步。两项均完成后，先查四个 `train/segment/change/legacy` 完成标记、状态 complete、报告，再用 `tools/maps-1226-68` 的 `scripts.transfer_audit p_strong q_strong` 及 `--check`，然后用 `tools/maps-1227-81` 的 `scripts.transfer_controls p_strong q_strong` 及 `--check`。仅归档 SHA-256 一致的汇总。85 版 `scripts.transfer_agreement` 只用于 change、both、all 配置。后备控制器依赖原 `mapping.py` 摘要，保留 `tools/maps-1226-59` 原部署和原锁。
- 80 版 land-group 正在验证，06:09 已到 200 / 500。完成并释放锁后，先查六项摘要并独立复算。22 版双时相 cd-fusion 六个分片仍在验证，73 版等待。两张卡有软件温控，近期未见硬件温控或 Xid，磁盘剩余约 634 GB。运行中的作业无需重启。

## 上次位置对照与监督核查

**12 月 27 日 05:09（北京时间）。** [74 版交叉对照](LAND_MIXER.md)六项摘要与额外独立复算一致，已归档。联合校正七类 mIoU 55.44%、边界 F1 26.25%，属于给定地类的地图专家。看板按显示方向换算相反方向的配对差值和区间。原预测与权重不变。05:10 用浏览器核对了四组单项改动、训练专家统计、五项交叉比较、同图掩膜、8 组 4B 和 18 种地图方案，未见页面异常。

- 两张 GPU 的 p_all、q_all 训练和分割标记齐全，正在验证变化，检测尚未完成。待四个标记、状态 complete、报告更新后，先用 `tools/maps-1226-68` 的 `scripts.transfer_audit p_all q_all` 及 `--check`。再用 `tools/maps-1227-81` 的 `scripts.transfer_controls p_all q_all` 及 `--check`，区别于只支持 change 和 both 的 `transfer_agreement`。把前者位于 `work/runs/maps-v1/transfer-audit` 的同名汇总和后者位于 `work/runs/maps-v1/transfer-controls` 的同名汇总，按 SHA-256 核对后分别归档为 `docs/TRANSFER_AUDITS/模型名.json` 与 `模型名-controls.json`。先归档前者。看板按两种文件名识别。
- [81 版单项改动](TRANSFER.md)已对 p_both、q_both 各做两次复算。固定分割监督后增加变化监督，常规、查询分别少漏 220、181 对，但 IoU ≥50% 的小变化分别少 76、69 对。82 版仅对 13,200 对主库训练样本核对专家监督，重复计算一致。两版无需重跑。
- 80 版约 3,200 / 4,552 步。22 版双时相合计 13,840 / 22,248 对，73 版继续等候。59 版后备等待。可用磁盘约 635 GB。仍有软件温控，未见近期 Xid 或硬件温控。保持原始队列和检查点。

## 训练组位置估计

**12 月 27 日 04:03（北京时间）。** [79 版同组位置复核](LAND_OFFSETS.md)训练图两次复算一致，已归档 [汇总](LAND_PEERS_AUDIT.json)。80 版三组对照在 04:00 启动，已通过 5 项单测、两步真实训练、重载和有效区检查，进入正式训练（100 / 4,552）。两版均使用 CPU 镜像，未占用 GPU。看板的[训练图位置检查](http://127.0.0.1:17869/#mpOffsets)已核对三组统计和新实验进度。原 8 组 4B 切换、18 种生成及分类方案和同图对照均通过浏览器检查。

- 80 版独立目录 `work/runs/maps-v1/land-group`，日志 `logs/maps-land-group-80.log`。等待控制器释放锁，按文档用原 `tools/maps-1227-80` 内的脚本核对六个摘要并再次复算。新增训练图执行同组估计的相对偏差校正，验证不变。未更新默认推理。
- 04:03 报告中 p_all 约 6,730 / 6,792 步，q_all 已完成训练，开始分割验证。需等两组的四个完成标记、状态 complete 和进度报告齐全，再用 68 版复算。59 版后备仍在等候。剩余磁盘约 636 GB。未见近期 Xid 或硬件温控，仍有软件温控。
- 74 版交叉对照已完成训练，验证 100 / 500。22 版双时相六分片累计 12,168 / 22,248，73 版等待。四个 CPU 作业的各自控制锁均在，勿重复启动。

## 地图生成和专家推理接入

**12 月 27 日 03:17（北京时间）。** [地图生成与颜色校核](LAND_CODE_LOSS.md)的 72、75、77 版已通过完整验证和独立重放，分别核对七、六、五个摘要。无需重跑。72 版直接生成图七类 mIoU 52.46%、边界 F1 21.36%。75 版同模型分类校核为 54.88%、23.43%。77 版使用独立的 SAM 特征，局部偏移校核为 55.49%、25.35%，相对校正校核为 55.45%、25.93%。均按给定地类计分。已在本机看板验证 18 种方案、10 个同图样例及放大功能，另检查了 8 组 4B 对照切换。

- p_all、q_all 自动运行中，03:16 报告约 4,375、4,455 / 6,792 步。三项完整验证后按下文用 68 版复算。59 版后备继续等候，未改变训练顺序。03:11 两卡各采样 20 次，温度最高 88、91°C，软件温控 20、18 次，未见硬件温控或近期 Xid。未改动 GPU 配置。剩余磁盘约 636 GB。
- 74 版交叉对照约 3,350 / 4,552 步。查 `logs/maps-land-cross-74.log`，完成验证后按[采样对照](LAND_MIXER.md)检查六个摘要与独立复算。22 版双时相验证累计约 10,968 / 22,248 对，73 版等待原评测结束。
- 旧版评测和代码摘要仍在各自的部署目录。75 版核验日志 `logs/maps-land-code-check-75.log`，77 版为 `logs/maps-sam-code-check-77.log`，两次核验均输出相同摘要。展示用原始色图只留在本机与服务器。

78 版推理入口在 `tools/maps-1227-78`。可显式传入 `--experts latent-boundary`、`--experts sam-flux` 或 `--experts sam-flux-centered`，见[推理文档](LAND_CODE_LOSS.md)。后两者由同一流程调用千问视觉、SAM 3.1 和 FLUX.2 VAE，保持主模型原始掩膜。22 项单测及道路、大棚两条真实指令的逐像素接入检查通过。道路样例面积接近但重叠不足，后续可重点分析错位和局部线状连通性。

## 12 月 27 日凌晨的联合训练

**12 月 27 日 01:54（北京时间）。** [4B 边界监督](TRANSFER.md)的 p_sam、q_sam 已通过 68 版两次复算。两组边界 F1 均提升，q_sam 全漏 734 对、误报三项增加。01:49 自动转到 p_all、q_all，01:53 分别 160、155 / 6,792 步。完整验证后用 68 版 `scripts.transfer_audit p_all q_all` 及 `--check`。当前 `transfer_agreement` 仅适用于 change 和 both。59 版后备等待，不需重启。20 次采样两卡温度峰值 87、89°C，软件温控 19、13 次，未见硬件温控或近期 Xid。磁盘可用 638 GB，未改 GPU 配置。

- [69 版特征采样](LAND_MIXER.md)六个摘要与独立复算一致，已归档。局部偏移七类 mIoU 为 55.39%，边界 F1 为 25.12%。本机已核查 3 种采样、10 张同图样例的 240 个图像位置和 8 组 4B 结果切换。
- [74 版训练标注与特征采样](LAND_MIXER.md)预检通过，01:48 启动。查 `logs/maps-land-cross-74.log`，01:53 约 150 / 4,552 步。独立锁 `work/runs/maps-v1/land-cross/run.lock`，勿重启。完成后先按文档用原镜像复算并归档。
- [72 版生成地图监督](LAND_CODE_LOSS.md)验证 400 / 500。确认七个摘要并执行独立复核后，核查新生成图和看板再归档。22 版双时相六分片合计 8,736 / 22,248，73 版继续等候。

74 版的计划绑定源文件字节。接续复算直接使用服务器原目录。另机重建部署包时，原 Windows 工作区用 `git -c core.autocrlf=true archive`，Python 脚本为 CRLF，Shell 脚本按 .gitattributes 保持 LF。实测部署包内 `scripts/land_cross.py` 的 SHA256 为 `1ea7a2a8a6326e5e10fe4de2d48e53e7605efb186bee3d2c41b04fcb5bdf3da2`，规范化行尾后与 Git 内容一致。别覆盖在途作业的目录。

## 12 月 27 日早前进展

**12 月 27 日 00:56（北京时间）。** 两卡的 p_sam、q_sam 都已完成训练和分割，正在验证变化，检测尚未完成。等待四个标记、状态 complete 和报告更新后再用 `scripts.transfer_audit` 复算。69 版、72 版已转入验证，分别完成 240、160 / 500 张。两组结束后先按各自文档复核，再更新成绩和图例。

[双时相对照](TEMPORAL_FUSION.md)已训练完毕，六分片合计 7,184 / 22,248 对。73 版复核程序已在等原 22 版结束，日志为 `logs/maps-temporal-review-73.log`。两者各有独立锁，勿重复启动。73 版的拒收测试日志 `maps-temporal-refuse-incomplete-73.log` 中缺少完整结果的报错符合预期。正式复核结束后检查四行摘要，按文档再复算一次才归档。两条 GPU 队列、59 版后备队列及默认调度均未改动。

## 12 月 26 日晚间进度

**12 月 26 日 23:50（北京时间）。** [72 版生成图边界和地类监督](LAND_CODE_LOSS.md)于 23:47 启动。仅训练四个独立的地图修正层及训练时辅助分类器。原千问分类图、FLUX.2 VAE 和 56 版权重冻结。试跑通过，正式训练 350 / 4,552 步，无验证结果。查 `logs/maps-land-code-loss-72.log` 及 `work/runs/maps-v1/land-code-loss/status.json`。待控制器结束且七个摘要齐全后，按文档复核 `scripts.land_code_loss check`。看板已接入进度，验证通过后再检查四组结果和同图掩膜。

- 69 版特征采样约 3,100 / 4,552 步。22 版双时相 6 个分片均运行，约 5,528 / 22,248 对。二者沿用原目录与镜像，勿重启。
- 23:49 报告中 p_sam、q_sam 分别完成 6,070、6,160 / 6,792 步。训练结束后仍需分割、变化、检测的完整验证。待四个标记及实时状态完备再用 52 或 68 版 `scripts.transfer_audit` 核对，勿用 `transfer_agreement`。原队列和 59 版后备锁不变，磁盘可用 639 GB。

## 已核验的训练标注位置实验

**12 月 26 日 22:58（北京时间）。** [63 版训练标注位置](LAND_OFFSETS.md)完成。相对同有效区原位训练，只校正相对偏差使七类边界 F1 从 24.73% 提到 25.73%，七类 mIoU 从 55.28% 到 55.34%，区域增幅区间跨零。71 版按类复算，七类边界 F1 差值的逐类区间均在零以上。道路边界提高 2.837 个百分点，IoU 仍为 18.14%。原件、验证标签和默认路由未改。

- 项目镜像可用 `--experts sam-centered` 显式选择相对校正组，需挂载 63 版权重。70 版 `scripts.check_centered` 用 q_land 在道路、居民地两条指令上检查路由、原掩膜不变及专家输出逐像素复现。旧 `sam-land` 仍可使用。看板已检查[同图掩膜和逐类差值](http://127.0.0.1:17869/#mpRegistrationReview)。63 和 71 版无需重跑。
- [69 版语义特征采样](LAND_MIXER.md)于 22:49 在独立 CPU 容器启动，22:58 已到 450 / 4,552 步。查 `logs/maps-land-mixer-69.log` 和 `work/runs/maps-v1/land-mixer/status.json`。先看固定网格、整图、逐位置三组相对 37 版 dual 的结果。等六项摘要齐，再按文档用 `scripts.land_mixer check` 复算和归档。不改动 69 版已锁定的源码与旧对照。
- 22:57 两卡 p_sam、q_sam 分别到 3,450 和 3,505 / 6,792 步，沿用下文 52 版核验流程。59 版等待。22 版双时相六分片合计 4,200 / 22,248 对，尚未到汇总阶段。磁盘可用 639 GB，仍有软件温控，未见硬件温控。未调整 GPU 配置。

## 已核验的双监督实验

**12 月 26 日 21:59（北京时间）。** [分割和变化双专家监督](TRANSFER.md)已完成。p_both、q_both 训练、分割、变化、检测四个标记均齐。52 版核验两份权重与完整验证，68 版 `scripts.transfer_agreement` 按原规则复核，四个汇总文件均通过独立重放。q_both 七类 mIoU 46.05%，变化 IoU 36.84%，全漏 542 对，但六项误报均高于查询基准。外接专家复核后 37.02%、676 对，五项仍高于同结构基准。保留默认配置。

- 21:49 两卡自动转入 p_sam 和 q_sam，21:57 报告 400、405 / 6,792 步。等每组全部验证完成且 `progress.json` 更新后再用 52 版或 68 版 `scripts.transfer_audit p_sam q_sam` 和 `--check`。不要把只含 SAM 的组传给只接收变化或双监督的 `transfer_agreement`。59 版后备控制器仍等待原队列，无须重启。
- [49 版 FLUX.2 去噪](FLUX_GUIDANCE.md)已完成并额外复算。仅为 178 图诊断，保留初稿可改善错色，仍低于原始初稿。看板已复查六份 4B 汇总、十类错分和十组共 140 张图的加载放大。原图、原始预测和图库不进 Git。
- 63 版位置对照已完成训练，21:57 验证 180 / 500。22 版双时相验证 2,600 / 22,248 对。沿用下文日志和核验流程。磁盘可用 642 GB。21:58 左右两卡各采样 20 次，GPU 1 平均 87.55°C、最高 90°C，17 次软件温控。GPU 0 平均 83.55°C，20 次软件温控。两卡均未见硬件温控，无新增 Xid。未调整服务器硬件配置。

## 上一轮进展

**12 月 26 日 21:07（北京时间）。** [千问与 FLUX.2 VAE 生成地图](LAND_LATENT.md)已在固定 500 图、1,000 指令上复算。生成地图七类 mIoU 51.55%，和分类分支做邻域与色距检查后 54.83%。单用分类分支 54.72%，两者的区域及边界差值区间均跨零。56、65 版均完成。67 版可显式调用 `--experts latent-map`，保留千问原掩膜、生成 RGB、分类和组合输出。原默认路由和权重不变。

- [逐像素细化](LAND_SAM_FEATURES.md)已复算。原始 RGB 组七类 mIoU 55.48%，但边界 F1 从双分支 24.71% 降至 23.36%，道路召回下降。保留可选 `sam-land`。61 版无须重跑。查看[按指令生成地图](http://127.0.0.1:17869/#mpLatentStudy)和[三组像素细化](http://127.0.0.1:17869/#mpPointReview)。
- 4B p_both、q_both 的训练和分割标记已齐，都在验证变化。仍需等待变化、检测、汇总标记到齐后，用 52 版 `scripts.transfer_audit p_both q_both` 与 `--check` 复算，随后查接续队列。两卡原队列在用，59 版后备仍等待。
- 22 版三组双时相融合已完成训练，6 个 CPU 分片正在验证，21:06 共 1,312 / 22,248 对。查 `work/runs/maps-v1/cd-fusion/progress{0..5}.json` 与 `logs/maps-cd-fusion-val-{0..5}.log`。等全部分片及 scores.json 后复算。49 版 anchored 149 / 178。63 版位置对照 3,500 / 4,552 步。保持设备锁与目录，磁盘可用 642 GB。

**12 月 26 日 19:53（北京时间）。** [训练标注位置检查](LAND_OFFSETS.md)已在 9,100 张训练图上复算。3,177 张通过两区一致性与得分改善筛选。候选标注位移的中位数为向上 6、向左 1 像素。逐组排除的第二种检查中，406 个含边界组有 300 个沿该方向提高。仅表明位置存在可核查的偏差，不能据此修改原件或移动验证标签。[本机判读页](http://127.0.0.1:17869/#mpOffsets)有六张候选和两张未通过筛选的反例。62、64 版扫描和复算均结束。

- 63 版 `tools/maps-1226-63/scripts/run_land_registration.sh` 三组标注位置对照，19:47 已启动。查 `logs/maps-land-registration-63.log` 与 `work/runs/maps-v1/land-registration`，250 / 4,552 步。先比较 same_area、to_rgb、to_center，再与 37 版 dual 比。自动完成训练、逐图验证、复算和六项摘要核验。运行中不重复启动。
- 61 版原图像素细化、56 版生成地图监督都已完成训练，分别验证 160、180 / 500。检查各自目录的 `verified.sha256`，再按[生成地图复核步骤](LAND_LATENT.md)和[双分支说明](LAND_SAM_FEATURES.md)归档。22 版双时相融合训练 12,400 / 13,200，49 版 anchored 100 / 178。
- 19:55 再查，4B p_both、q_both 均有 train.done，正在验证分割。52 版复算仍需等待两个模型完成三项验证。两卡队列持续持锁，59 版后备控制器都在等待。可用磁盘约 642 GB。

**12 月 26 日 18:54（北京时间）。** [SAM 3.1 整图融合](LAND_SAM_FEATURES.md)三组已独立复算，37 版结束。固定地类的外接地图专家七类 mIoU 55.28%，边界 F1 24.71%。60 版可选 `--experts sam-land` 已用 q_land 实测道路与草地，默认仍保留千问原始输出。看板已核对三种特征和七类掩膜切换。

- 61 版按原图像素细化，控制器 `tools/maps-1226-61/scripts/run_land_points.sh`，查 `logs/maps-land-points-61.log` 和 `work/runs/maps-v1/land-points`。已训练 500 / 4,552 步。等 run、check 结束且 `verified.sha256` 中六项核验通过，再查各类、边界、误报和空间组差值。保持 37 版预测、检查点和 61 版目录不变。
- 55 版 9,100 张训练标注已编码并复核。56 版地图生成监督已接续，约 1,700 / 4,552 步。49 版 anchored 59 / 178，22 版双时相融合 10,050 / 13,200 步。各组尚无完整结果。
- p_both、q_both 约 3,805、3,925 步，各 6,792 步。原队列和 59 版后备锁正常，仍按下文 52 版流程核查。磁盘可用 642 GB。GPU 1 采样仍有 92°C 和软件温控，未发现硬件温控或近期 Xid。未调整硬件或中断训练。

**12 月 26 日 17:58（北京时间）。** [4B 单项专家监督](TRANSFER.md)四组均已通过完整三项验证并复算。[变化专家加 FLUX.2 编码](CHANGE_EXPERT.md)也已两次复算。q_land 相对 adapt_query 七类 mIoU 45.76% → 46.17%，变化 IoU 36.75% → 37.02%，小变化全漏 753 → 723 对，但六项误报均上升，边界与检测略降。没有替换默认模型。原 cd-expert、58 版 cd-expert-audit、p_change 与 q_land 均已结束，无需重跑。

- 两卡原队列均持锁。p_both、q_both 已跑 1,075 / 1,095 步，各 6,792 步。等训练、分割、变化、检测标记和实时汇总均完成，用原 52 版容器运行 `python -m scripts.transfer_audit p_both q_both`，再加 `--check` 重放。transfer_agreement 只适用于前面两组变化监督。37 版 SAM 整图融合在验证 340 / 500，见[周末计划](MAP_WEEKEND.md)中 38 版复核命令。22 版双时相融合 7,700 / 13,200 步。FLUX.2 first 已处理 178 张，anchored 22 / 178，仍需完整复核。55 版编码 6,940 / 9,100，56 版等核验。
- 已增加独立的 [4B 分割监督后备队列](TRANSFER.md#后备实验)，59 版两个控制器均已启动且处于 waiting。查 `logs/maps-land-transfer-59-{0,1}.log`、`logs/land-transfer-{0,1}.lock` 和 `work/runs/land-transfer-v1/lane{0,1}.state`。只有上一队列同卡完整退出并释放锁才会接管，截止时间同前。原 22 组训练命令及服务器副本未改。若后备实验完成，须按独立目录核验，不能混入早先 ready.json。
- 机房散热仍需关注。17:42 起每秒采样 20 次，GPU 1 均值 88.95°C、峰值 92°C，12 次达到 90°C，软件温控 17 次，硬件温控 0 次。未改硬件配置。17:56 模拟队列时，临时容器内的模拟 nvidia-smi 脚本被 Bash 启动环境递归调用。已只终止该测试容器，确认进程清空，两个训练任务和其他作业均继续推进，未发现 Xid 或内存不足导致的进程退出。后续模拟请使用无 GPU、无训练挂载、限制进程数和内存的临时容器，清空 BASH_ENV。该方式已通过接续测试。磁盘剩余 643 GB。

**12 月 26 日 16:46（北京时间）。** [54 版筛选器和 57 版同档调度](CHANGE_CALIBRATION.md)已按固定验证集 22,248 对复算。查询解码 4B 全漏 753 对。同档换加权并集的小变化 IoU 从 20.54% 提至 21.14%，六项误报未增，全漏 796 对。同档换原专家全漏 720 对，误报像素增加。保留默认输出。已结束的 cd-component、cd-band 不需接续。看板和 Git 仅保留汇总。

- 下一项先查 `logs/maps-cd-expert-26.log` 和 `work/runs/maps-v1/cd-expert`。RGB 与 RGB 加 FLUX.2 编码验证合计 21,824 / 22,248 对。等四路、控制器和 scores.json 完成，核查 [原对照](MAP_WEEKEND.md)和独立复算。勿打断训练或重复启动。22 版双时相融合仍在训练，约 4,850 / 13,200 步。
- GPU 两条队列均持锁，p_change、q_land 正在评测变化，待其余验证和检测完成后再查完整三项。37 版 SAM 融合约 3,500 / 4,552 步，49 版 FLUX.2 first 150 / 178，55 版标注编码 3,160 / 9,100，56 版等待编码核验。磁盘余量约 646 GB。

**12 月 26 日 15:50（北京时间）。** [千问视觉与 FLUX.2 监督地图生成](LAND_LATENT.md)已通过训练图试跑。15:43 启动 55 版标注编码，15:49 启动 56 版接续程序。320 / 9,100 张训练标注已编码。尚无验证精度。看板已接入两阶段进度。保持原有 4B 推理和 FLUX.2 去噪试验。

- 查 `logs/maps-label-55.log`、`logs/maps-latent-56.log`，目录 `work/runs/maps-v1/label-latents` 和 `land-latent`。两个作业均在运行，后者会等待前者的 `checked.json`。最终按 [复核说明](LAND_LATENT.md)检查 `verified.sha256` 后再汇总。
- 千问双时相 13,200 对和 SAM 3.1 的 9,100 张训练特征已分别核验。22 版双时相融合三组训练约 2,650 / 13,200 步，37 版 SAM 整图融合三组约 400 / 4,552 步。FLUX.2 的 first 约 112 / 178 张。54 版面积对照验证 16,400 / 22,248 对，26 版变化专家 19,680 / 22,248 对。两卡 p_change 和 q_land 已完成训练与分割评测，正在评测变化。等待检测评测完成后再按下方 52 版说明归档。余量 647 GB。

**12 月 26 日 14:48（北京时间）。** [变化筛选与并集对照](CHANGE_CALIBRATION.md)已核验并归档。两组各 13,200 对训练样本，固定验证 22,248 对。独立组交集删掉 1,772 对已命中的小变化。双方小响应时换并集，IoU 达到 50% 的小变化从 523 对增至 725 对，但全漏也从 753 增至 858 对。只补空图找回 23 对，新增 179 对空标注响应。维持默认模型。看板已验证十种切换、误报表和图像。

- 14:44 新增按连通域面积调整像素训练权重的两组 CPU 对照，两个分类器已冻结，三路验证 768 / 22,248。查看 `logs/maps-component-54.log`、`logs/maps-component-val{0,1,2}.log` 和 `work/runs/maps-v1/cd-component`。控制器 `tools/maps-1226-54/scripts/run_change_component.sh` 已运行。计划摘要 `57e797a0483d69bf4970aebc12889f9c10b2eda93b7e57632af0a9dd15389edc`。等三路结束且生成 scores.json 后按[复核步骤](CHANGE_CALIBRATION.md)重放，再归档统计。请勿重启 47 版或 53 版对照。
- 两卡 p_change 和 q_land 分别完成 4,335 和 4,130 / 6,792 步。独立变化专家验证 17,312 / 22,248。千问双时相 13,200 对训练特征正在校验全部文件，`publish` 读盘持续前进，22 版按原计划等待校验完成。SAM 3.1 训练特征 8,250 / 9,100。FLUX.2 first 70 / 178，后续继续 anchored。磁盘剩余 651 GB。GPU 0 仍有间歇软件温控，未见硬件温控、Xid 或任务退出。

**12 月 26 日 13:46（北京时间）。** [专家监督首两组与四种推理复核](TRANSFER.md)已完成并独立重放。常规组 p_land 的七类 mIoU 45.36%，与基准相近。查询组 q_change 的小变化全漏从 753 降到 532 对，六项误报都增加。外接双时相专家按预测面积选整张掩膜后为 669 对，整体 IoU 37.10%，小变化 IoU 18.97%。虽通过历史约束，相比 adapt_query 仍有 5 项误报增加。默认推理不变。

- 两卡已自动接续 p_change 和 q_land。保留训练队列及锁。待三项评测标记、实时汇总都完成，再用 `tools/maps-1226-52/scripts/flux_container.sh` 在 CPU 镜像执行 `python -m scripts.transfer_audit p_change q_land`，加 `--check` 独立复算。再执行 `python -m scripts.transfer_agreement p_change` 两次。汇总在 `work/runs/maps-v1/transfer-audit`，按 SHA-256 校验后同步到 `docs/TRANSFER_AUDITS`，看板自动核验并显示。无需重跑已完成的 p_land 与 q_change。
- 52 版增加可选 `--experts temporal-small`。19 项测试、三个固定样例的专家复核和一对真实 q_change 4B 端到端 CPU 推理通过。完整指标基于逐对计数重放。手动使用时读取 `experts.selected`。看板浏览器已检查两组切换、逐类表、六项误报和图片。
- 13:45 时两批误报筛选器已冻结，验证 9,184 / 22,248，独立双时相专家验证 14,896 / 22,248。双时相千问训练特征 12,655 / 13,200，注意 22 版等待两套完整索引。SAM 3.1 训练图特征 6,808 / 9,100。FLUX.2 重建 178 张已完成，first 已核验 29 / 178，后续自动接续 anchored。剩余 668 GB。GPU 0 间歇软件温控，继续查温度日志和 Xid。

**12 月 26 日 12:49（北京时间）。** [FLUX.2 同图纠错](FLUX_DRAFT.md)和[配准与色码校核](FLUX_ALIGNMENT.md)已完成。用 45 版脚本独立重放，汇总和十组示例一致。两份汇总已归档。仅限 178 张图、200 条固定指令。直接生成图的七类 mIoU 为 9.83%，校核后 10.10%。高分辨率专家初稿 56.43%，校核并限制局部修改后 56.48%，相对旋转对照差值区间跨零。不可当作全验证集成绩。看板增加误分面积和九图放大查看。

- [FLUX.2 初稿顺序与去噪约束](FLUX_GUIDANCE.md)已完成训练图试跑，12:47 启动 `tools/maps-1226-49/scripts/run_flux_guidance.sh`。查看 `logs/maps-guidance-49.log` 和 `work/runs/maps-v1/flux-guidance/status.json`。vae、first、anchored 分别 178 张，依次运行，第一阶段 23 张。切换阶段计数归零属于正常现象。先看进程、锁和已核验文件，不要重启正常作业。完成后复算、归档并更新私有图库。
- GPU 两路 p_land、q_change 都在验证变化。保留 22 项迁移队列，三任务均完成后比较。独立 CPU 变化专家验证 12,736 / 22,248，双时相千问特征 11,420 / 13,200，SAM 3.1 训练图特征 5,574 / 9,100，变化筛选对照训练特征 20,736 / 26,400。剩余 696 GB。接下来注意 47 版两套筛选器冻结与 22 版时相融合启动。

**12 月 26 日 11:47（北京时间）。** [变化筛选](SPECIALIST.md)和[五种千问调度](CHANGE_DISPATCH.md)已完成 22,248 对验证并复核，均已归档。原筛选分片不再接续。仅在查询解码 4B 无响应时补小掩膜，全漏 753 → 725 对，空标响应 2,429 → 2,664 对。符合原 tiles 上限，相对查询解码仍有回退。未更改默认推理。调度按既有逐对记录重放，未测试在线耗时。

- 新增两批各 13,200 对的[筛选器训练对照](CHANGE_DISPATCH.md)。11:45 启动 `tools/maps-1226-47/scripts/run_change_calibration.sh`。目录 `work/runs/maps-v1/cd-calibration`，三个 CPU 进程均已写出首批训练特征。看 `logs/maps-calibration-47.log`、`logs/maps-calibration-{train,val}{0,1,2}.log` 与 `features?.json`、`frozen.json`、`validation?.json`、`worker?.json`、`scores.json`。不要重跑已完成阶段。完成后以相同镜像复算 `python -m scripts.change_calibration publish`，比对训练内外预测和六项误报。
- 两路 GPU 的 p_land 与 q_change 均已训练完 6,792 步。前者正在验证变化，后者验证分割。三任务完整后复核权重、七类、边界、小变化、六项误报和检测，分别对照 adapt 和 adapt_query。22 项迁移计划、锁和截止时间不变。原双时相专家、千问特征和 SAM 3.1 均在运行。FLUX.2 同图生成 161 / 178，45 版配准控制器等待原实验完整核验。下一次注意两份 FLUX 汇总及图库。磁盘剩 726 GB。

**12 月 26 日 10:46（北京时间）。** 两条 GPU 队列继续运行，最近报告 p_land、q_change 分别为 4,220、4,000 / 6,792 步。GPU 0 仍间歇出现软件温控，未见新增 Xid 或硬件温控。剩余磁盘 755 GB。原变化专家验证 7,888 / 22,248，双时相千问特征 8,724 / 13,200，SAM 3.1 训练特征 2,838 / 9,100。下列实验均在进行，先查标记和进程。

- [变化误报筛选](SPECIALIST.md)已接续到 10,656 / 22,248。原 40 版分片 0、2 因浮点舍入触发保护，43 版已保留原阈值、权重和旧记录接续验证。分片 1 仍由 40 版运行，原控制器之后退出非零符合预期。先看 `logs/maps-cd-precision-43.log`、`logs/maps-cd-precision-{0,2}.log` 和 `logs/maps-cd-screen-1.log`。43 版等待分片 1 结束，若其失败会接续。不要重跑训练。待 `cd-screen/scores.json` 和 `precision-report.json` 齐备，改用 `bash tools/maps-1226-43/scripts/flux_container.sh python -m scripts.change_screen_precision publish` 复核两份摘要、三路记录和修正像素数。下方 09:46 的旧复核命令已由此替代。
- FLUX.2 同图生成 122 / 178，[配准与色码校核](FLUX_ALIGNMENT.md)控制器已在等待上游核验。看 `logs/maps-flux-alignment-45.log`。上游完成后自动核对原图、处理地图、计分并重放，等 `flux-alignment/verified.json`。按链接中的指令独立复核后只归档两份汇总，图库留在本机。看板已显示等待状态和筛选分片进度。

**12 月 26 日 09:46（北京时间）。** [四组 4B 扩量对照](SCALE_CHANGE_FULL.md)均完成分割、变化和检测。完整复算通过。uniform 整体变化 IoU 36.85%，adapt 全漏最少 735 对，adapt_query 七类 mIoU 45.76%、小变化 IoU 20.54%。[独立专业模型](SPECIALIST.md)已完成训练、验证和训练集概率导出。变化模型小变化全漏 569 对，有响应空图达 6,718 对，不能直接替换。变更已加入[本机看板](http://127.0.0.1:17869/#maps)。同图判读多了三对双时相案例和放大视图。`--experts temporal` 仅提供对比图，保留千问输出。真实 1024×1024 样例的三个输出逐像素复核通过。

- GPU 0、1 已移交原 transfer 队列，首两组 p_land、q_change 正在训练，约 925 和 875 / 6,792 步。不要重复启动。看 `work/runs/maps-v1/progress.json`、`work/runs/transfer-v1/*.state`、完成标记和实际进程。仍有软件温控，GPU 0 一度 87°C，未见硬件温控或新增 Xid。未改硬件设置。保持分钟监测。
- 原 GPU 专业模型的两份汇总和训练导出已由 `tools/maps-1226-39` 中的 `scripts.specialist_audit` 核验。另有 CPU 误报筛选对照运行于 `tools/maps-1226-40/scripts/run_change_screen.sh`，独立目录 `work/runs/maps-v1/cd-screen`。13,200 对训练特征完成，74,723 个区域、1,143,660 个像素样本已用于拟合，权重已冻结，三路分片进入 22,248 对验证。查 `logs/maps-cd-screen-40.log` 和 `logs/maps-cd-screen-{0,1,2}.log`。完成后用同镜像复算 `python -m scripts.change_screen publish` 再归档 scores.json。区分 CPU 原始对照和原 GPU 成绩。
- 独立的原变化专家验证约 5,632 / 22,248 对，双时相千问特征约 7,332 / 13,200，SAM 训练图特征约 1,511 / 9,100。FLUX.2 同图纠错约 84 / 178。各自有控制器和锁，等待完整后按原计划复核。当前部署的推理和看板代码在 `tools/maps-1226-42`，训练使用启动时的固定版本。

**12 月 26 日 08:52（北京时间）。** [外接融合专家四组续训](LAND_SUPPORT.md)已完成。用 `tools/maps-1226-38/scripts/land_trial_replay.py` 在临时目录复算，通过 2,000 张预测图、15 组比较和私有图库核验。七类 mIoU 54.71%，相比同预算续训只高 0.06 个百分点，边界 F1 高 0.53 个百分点。按需选 `--experts support`，保留原 4B 默认行为。道路、草地两条真实指令的输出和原始预测均逐像素一致。本机 [地图看板](http://127.0.0.1:17869/#maps) 已核对 16 个选项和十个样例，所有图片可解码。

- [SAM 3.1 整图特征三组](MAP_WEEKEND.md)已通过试跑。三个 CPU 分片已处理 319 / 9,100。提取使用 `tools/maps-1226-32`。控制器 `tools/maps-1226-37/scripts/run_land_sam_features.sh` 正在等待完整训练缓存。仅跟进 `land-sam-features-v4`，前三个目录均为试跑，禁止并行重开。后续用 `tools/maps-1226-38` 内的 `python -m scripts.land_trial_replay sam` 做结果核验。
- GPU 上 expanded 验证变化、uniform 验证检测。等待 `logs/maps-scale-review-28.log` 及完整 `scale-change-full.json`，查两路 transfer 交接。CPU 变化专家已验证 3,616 / 22,248 对，双时相特征约 6,060 / 13,200，三组融合继续等待。FLUX.2 已生成 50 / 178 张纠错图。仍在进行的项目不发布阶段精度。

**12 月 26 日 07:50（北京时间）。** [四组 4B 分割](SCALE_SEGMENT_FULL.md)和 [SAM 整图修边](FUSION_SAM.md)已归档，旧实验无需重跑。四组分割中最大增益出现在主学习率和视觉学习率一起提高时。两侧确认修边改善轮廓，对区域 mIoU 影响很小。保留当前默认设置。

- expanded、uniform 已完成训练与分割，正在验证变化，接着评测检测。CPU 控制器 `tools/maps-1226-28/scripts/run_scale_review.sh` 等待 legacy。查看 `logs/maps-scale-review-28.log`，不要重复启动 change_recovery 或 coverage。等 `work/runs/maps-v1/scale-change-full.json` 生成后再按 22,248 对和六项误报复核五份权重，加入完整三任务对照。原 transfer 两通道各自等待 GPU 交接。两卡此时均为 79°C，未见新增 Xid，保留监测。
- 四组高分辨率续训已达 3,500 / 4,552 步。原 RGB 与 RGB 加编码的变化专家训练已结束，4 个进程已验证 1,184 / 22,248 对，等 scores 后复核。双时相千问训练特征约 4,650 / 13,200 对，三组融合已排队。所有进度以现场日志为准。
- [FLUX.2 同图纠错](FLUX_DRAFT.md)已生成 9 / 178 张。查 `logs/maps-flux-draft-29.log`。等待完整后重算审计和私有图库，核对原始生成、邻域对照与有限制的修改。不要用生成图训练。看板会在归档审计后检查图像和原始高分辨率专家预测是否对应。
- `fusion-sam` 已完整复核。两分片、两种修边的 1,000 张图和对照图库均核对完毕，独立回放与原汇总一致。最新脚本在 `tools/maps-1226-31`。训练和生成仍用各自部署时的固定代码目录。保留 Windows 私有看板，不往 Git 上传配对记录、影像、权重或完整日志。

**12 月 26 日 06:40（北京时间）。** [高分辨率融合三组](MAP_PYRAMID.md)已复核，edge 通过可选推理入口 `--experts pyramid` 接入。七类 mIoU 和边界 F1 为 54.35% 和 22.16%。这是外接专家，尚未回训到 4B。十张同图切换及指标已用浏览器核验。服务器 `tools/maps-1226-27` 含推理与只读复算 `scripts.pyramid_errors`，不要重新启动高分辨率三组。

- [四组续训](MAP_WEEKEND.md)已在独立 CPU 镜像运行，查 `logs/maps-land-support-26.log` 和 `work/runs/maps-v1/land-support-v2`，已过 100 / 4,552 步。旧目录 `land-support` 无检查点，保留诊断，勿启动。新版本脚本 `tools/maps-1226-26/scripts/run_land_support.sh`。完成后核对 `audit.json`、四组权重、2,000 张输出、15 组配对比较和独立私有图库。以 resume 为续训对照，先查草地空标误报与道路召回，再看大类和边界。
- GPU 0、1 的 expanded 和 uniform 处于训练阶段，06:39 报告为 4,215 和 4,740 / 6,792 步。两卡仍有软件温控，未见硬件温控及新增 Xid。transfer 在等待。SAM 3.1 整图修边约 340 / 500，变化专业模型约 8,800 / 13,200 步，双时相千问特征约 3,064 / 13,200 对。三组变化融合控制器等待特征核验。保留在途作业，以实时日志为准。

**12 月 26 日 05:37（北京时间）。** [首两组扩量的完整三任务结果](SCALE_CHANGE.md)已通过逐对核验。adapt、adapt_query 在 3,964 对小变化中的全漏分别为 735、753 对，均低于 tiles 的 875 对且六项误报均下降。变化 IoU 分别为 36.64%、36.75%。同时注意较大变化像素召回率和检测 F1 均有损失。原 31 组共同漏掉的 707 对中有 616 对仍被两组全漏。两组已经完成，复算 `change-recovery/adapt*.json` 和 `scale-change-adapt.json` 已归档，无需再跑。

- GPU 0 和 1 已自动接续 expanded 和 uniform。05:36 报告分别为 1,075 和 1,335 / 6,792 步。继续查看三阶段完成标记，全部完成后复算两组的 change_recovery 再运行 `scripts.scale_change_audit coverage`，同时对照 uniform 与 adapt。transfer 两个通道继续等待。两卡仍有软件温控，未见硬件温控。保留温度记录，继续核查 Xid。
- 原变化专业模型已在 FLUX 编码核验后开训，约 1,300 / 13,200 步。查 `logs/maps-cd-expert-26.log`，该旧版运行副本直接使用 change_expert 训练，尚未切换到 cpu_adam。若实际出现异常，先确认退出和锁，再检查能否从最近完整轮次接续，不打断正常训练。[双时相融合三组](MAP_WEEKEND.md)的新控制器 `tools/maps-1226-22/scripts/run_temporal_fusion.sh` 已排队，日志 `logs/maps-cd-fusion-22.log`，等待千问训练特征，约 1,545 / 13,200 对。等待期间不要再次启动。
- 高分辨率融合三组约 8,550 / 9,104 步，SAM 3.1 整图修边约 183 / 500 图。看板已预接入两批 audit 后的十张同图私有样例。完成后分别复核权重、汇总、类别图和私有图库，确认下拉菜单增加对应选项，展示的对照图为原融合地图，归档经核验的汇总。只把代码和汇总推入 Git。

**12 月 26 日 04:35（北京时间）。** [首两组 4B 扩量的单模型分割](SCALE.md)已完成复核。常规 adapt 七类 mIoU 45.35%、边界 F1 18.74%，查询 adapt_query 为 45.76%、18.37%。原 4B tiles 为 42.41%、15.78%。两卡仍在 22,248 对变化评测，检测待接续。核对各组 change 和 legacy 完成标记后再比较，注意 707 对共同漏检和全部误报限制。原队列未改，GPU 0 和 1 之后各有一个扩量对照及 transfer 队列，不要重复启动。两卡仍有软件温控，未见硬件温控或新增 Xid。

- [新增实验和接续方式](MAP_WEEKEND.md)。CPU 高分辨率三组训练到 4,600 / 9,104 步。旧双时相 FLUX 编码 11,838 / 13,200 对，原变化专家控制器正常等待。融合专家训练概率已全部核验和归档，尚未用于训练 4B。
- SAM 3.1 整图修边两分片正在运行，状态看 `logs/maps-fusion-sam-16.log`，约 19 / 500 图。以 `work/runs/maps-v1/fusion-sam/audit.json` 为完成依据。核验后再将私有图库接到同图切换。双时相千问视觉单独提取，3 个进程已保存约 50 / 13,200 对训练特征。查 `logs/maps-cd-vision-18.log`、`logs/maps-cd-vision-{0,1,2}.log` 和 `work/runs/maps-v1/cd-vision`。下一步可以在训练样例上验证对称融合和裁剪对齐，等索引核验后再启动训练。两项均在镜像中运行，无需重启。
- 本机看板已接入两组分割结果、训练监督覆盖、SAM 修边和双时相特征进度。浏览器已检查对照表、切换和图像加载。仅汇总及代码进 Git。本机看板进程和温度日志保留。

**12 月 26 日 03:35（北京时间）。** [千问视觉与 FLUX 编码融合](MAP_FUSION.md)、原八组联合判定、三图投票均已结束并在临时目录复算。固定卫星七类 mIoU 从原编码专家的 49.56% 提到 53.78%，边界 F1 从 19.11% 提到 20.75%。千问路由加三图投票为 53.90% 和 20.67%，mIoU 对融合的差值区间跨零。推荐试用 `--experts fusion`，需要外接权重，默认单份 4B 未改变。服务器副本 `tools/maps-1226-14` 已包含 fusion 和 vote 推理及图库脚本。十张私有样例在[本机看板](http://127.0.0.1:17869/#maps)点击“看投票掩膜与分歧区”。原检查和投票控制器均已完成，不要重启。

- 两卡 adapt 和 adapt_query 各 6,792 步训练已完成，已自动进入分割验证。按阶段查看 `work/runs/scale-v1/*.done`、`logs/scale-report.log` 与各组评测文件，未完成的阶段不报告精度。继续原队列。单组全部完成后按[共同漏检分析](SHARED_ERRORS.md)核验 707 对、全库误报和检测。双时相 CPU 专家仍在等待 `cd-encoding/checked.json`，约 9,900 / 13,200 对，无需重启。
- [融合地图高分辨率对照](MAP_WEEKEND.md)在独立 CPU 镜像训练，比较高分辨率、附加边界监督、再加焦点损失三组。只看修订版 `work/runs/maps-v1/land-pyramid-v2`、`logs/maps-land-pyramid-13.log` 和 `tools/maps-1226-13/scripts/run_land_pyramid.sh`。首版 12 在首批退出，无存档。修订版已通过首十批检查和 550 步正式训练。验证与复核自动接续，最终核对 `audit.json`、`scores.json` 与权重。看板已接入进度和审计后的总表，完成后再接入 `private-gallery.json` 的同图对照。
- [融合专家的训练软监督](MAP_WEEKEND.md)正在单独导出，约 2,800 / 9,100。查 `logs/maps-fusion-teacher-15.log` 和 `work/runs/maps-v1/transfer-fusion/land`，等 `checked.json` 后再归档训练覆盖率。未修改运行中的 transfer 计划或其教师目录，尚未用这批概率训练 4B。此前 GPU 1 温度高，已提示用户。03:34 两卡进入评测时即时温度 79°C 和 85°C，继续核查温控和异常记录。

**12 月 26 日 02:32（北京时间）。** GPU 1 的即时采样曾到 93°C，风扇 100%，软件温控降频开启。随后每秒采样 16 次，均值 89°C，峰值 91°C，其中 7 次达到 90°C，未见硬件温控降频。同期 GPU 0 均值 83.4°C。分钟记录单独保留，不能覆盖全部瞬时波动。最近 25 分钟内核日志未查到 Xid，训练步数仍增长。未调整整机功耗、风扇或其他硬件设置。继续核对温控记录、异常日志和训练进度，提醒现场检查散热。驱动的相对温度余量字段含义见 [NVIDIA 温度说明](https://docs.nvidia.com/deploy/nvidia-smi/index.html#temperature)。

**12 月 26 日 02:29（北京时间）。** 两卡继续扩量，adapt 和 adapt_query 均已过半。三组千问视觉与 FLUX 编码对照训练已完成 9,104 步，`land-fusion` 约 260 / 500 张验证图，尚无完整成绩。保留所有在途作业。

- **已新增自动复核，勿手工重复启动。** 先查 `logs/maps-arbitration-07.log` 和 `tools/maps-1226-07/scripts/run_arbitration.sh` 进程。此控制器在 `land-fusion/status.json` 完成后运行 `land_detail_audit --fusion`，生成 `work/runs/maps-v1/land-fusion-audit.json` 与本机私有样例。核验前者、各组权重及配对区间后再归档汇总。看板会自动展示三组结果、逐类数据和六种解码器的同图切换。
- `registered` 约 900 / 1,000 条。已有控制器继续逐条保存，四个分片核验后汇总八组。随后由上述新控制器对比地类投票、由千问判定分歧区、由千问与 SAM 判定分歧区。核对 `registered/summary.json` 和 `arbitration/summary.json` 的任务路由、空间组配对差值、空图误报及同图冲突。[试验及接续](MAP_WEEKEND.md)。
- [十图生成分区试验](MAP_WEEKEND.md)没有改善边界，保持原预测。已核验[变化共同漏检](SHARED_ERRORS.md)，B 批三组在 707 对中均未达到单对 IoU 10%。`cd-encoding` 约 7,800 / 13,200 对，双时相专家仍在等缓存。各扩量模型或双时相专家完整评测后，按文档用 `tools/maps-1226-08` 的 `scripts.change_recovery` 逐组复算。已有 batch_b 结果无需重跑。

**12 月 26 日 01:31（北京时间）。** [4B 查询六组](QUERY.md)均已完成并复核，结果见[完整对照表](QUERY_RESULTS.md)。全漏最少的新组 direct 为 899 对，原 A 批 tiles 为 875 对。B 批 semantic77、transport77 全漏 971、1,009 对，B 批对照为 944 对。未替换基准。两卡已转入[扩量实验](SCALE.md)，后续迁移队列等待正常。

- 01:30 的 scale 报告显示 adapt 和 adapt_query 分别训练至 540 和 580 / 6,792 步，后续为 expanded 与 uniform。检查 `logs/scale-report.log`、`work/runs/scale-v1/*.state` 和各组 `logging.jsonl`。保留前序报告和两卡锁。过去 127 次每分钟采样均有记录，两卡都有软件温控降频，未见硬件温控降频。
- [31 个同批模型的共同错误](SHARED_ERRORS.md)已按尺寸和色差分组，见[地图看板](http://127.0.0.1:17869/#maps)。小变化共同全漏 707 对，含 286 对标注区色差居全图前 10% 的样本。该分组仅供验证复盘。变化专家评测完成后检查找回、新漏和六项误报。不得将这些图对或分组用于训练。
- [千问视觉与 FLUX.2 编码融合](MAP_WEEKEND.md)的 9,100 张训练特征已核验。CPU AdamW 在首批更新时崩溃，修复版 `tools/maps-1226-05/scripts/run_land_fusion.sh` 持原锁正常训练，已存第一轮，约 1,600 / 9,104 步。查看 `logs/maps-land-fusion-05.log` 和 `work/runs/maps-v1/land-fusion/status.json`。完成后用 `bash tools/maps-1226-04/scripts/flux_container.sh python -m scripts.land_detail_audit --fusion` 复核。图库仅留本机。
- `registered` 约 757 / 1,000，等待千问、SAM 3.1、对齐地图联合验证完成。核对 4 个分片、同图冲突、复现差异和完整配对结果。`cd-encoding` 约 5,857 / 13,200。原 1225-26 双时相专家控制器仍在等缓存，无需重启。若后续也在 AdamW 更新中崩溃，检查日志、退出状态和锁后按[周末计划](MAP_WEEKEND.md)使用 1226-05 接续。

**12 月 26 日 00:26（北京时间）。** [多尺度和边界监督](MAP_WEEKEND.md)已完成，核对了 1,000 条指令、预测图、训练特征、冻结权重和配对区间。多尺度加边界监督的七类边界 F1 为 19.97%，相对同结构提高 0.74 个百分点，七类 mIoU 为 49.35%。暂保留原 49.56% 编码地图专家。看板新增逐类比较、三种地图解码器的同图切换及下一组进度。

**12 月 25 日 23:24（北京时间）。** [地图专家与千问联合解译](MAP_WEEKEND.md)的 200 条生成地图、180 条同图复验及[544 对变化诊断](QUERY.md)均已结束并复核。原图加色表直接生成七类 mIoU 9.82%，增加示范为 6.02%。同批千问 42.24%，原联合规则 42.25%。不要将生成图用于训练。仍保留 49.56% 的独立对齐编码地图专家，完整联合评测尚在运行。看板已更新，图像仅供本机浏览。

- query A 批四组均已完成。direct、semantic、flow、transport 在 3,964 对小变化中全漏 899、904、997、1,043 对。没有一组同时改善漏检与六项误报。[五组完整分层](CHANGE_STRATA.json)与[三项诊断](MAP_PANELS.json)已同步。B 批 transport77、semantic77 两卡训练中，后续 scale、transfer 继续等前序释放各卡锁。等两组完成全部评测，再看最终报告和跨批结果。
- `work/runs/maps-v1/land-detail` 已训练约 7,450 / 9,104 步，优先复核其验证结果及每类变化。`registered` 完成约 430 / 1,000 条，尚无完整结果。检查四个分片、原始千问和 SAM 复现差异、同图冲突及配对区间。保留已有进程。
- `tools/maps-1225-26/scripts/run_change_expert.sh` 已排队，控制器在等 `cd-encoding/checked.json`，不占用 GPU。查看 `logs/maps-cd-expert-26.log` 和 `work/runs/maps-v1/cd-expert`。原三路训练编码进行中，约 1,850 / 13,200。双时相配对的训练尚未开始，仅在临时目录用训练样例测试过正反向、编码、整图推理和断点恢复。不要二次启动。等自动训练、冻结、四路验证结束后，核对逐对计数与官方基线的配对变化、漏检和六项误报。
- 两卡风扇达到 100%，仍出现软件温控降频，瞬时采到 91°C，本次采样未见硬件温控降频。未调功耗、风扇或调度。已开启只读分钟记录 `logs/maps-gpu-1225.csv`，列依次为服务器 UTC、卡号、温度、风扇百分比、功耗、利用率、已用显存、软件和硬件温控降频。北京时间 12 月 28 日 8 时自动停止记录。注意异常退出和持续过热。

**12 月 25 日 22:25（北京时间）。** 先看[地图专家结果与接续](MAP_WEEKEND.md)。aligned 第一批两组已全部核验，RGB 加 FLUX.2 编码地图专家达到七类 mIoU 49.56%、边界 F1 19.11%。它独立训练，千问联合对照 registered 仍在计算。单张 512×512 RGB 可用 `--experts aligned` 显式选择，保留原千问掩膜。复测结果在 `work/runs/maps-v1/check-aligned-23`。请保留地图专家 8 线程、千问 CPU 2 线程。图库已校验并仅在本地展示。

- 两组高分辨率地图训练已在 `tools/maps-1225-23` 运行，查 `logs/maps-land-detail-23.log` 和 `land-detail/status.json`。双时相训练图编码在 `tools/maps-1225-25` 启动三路 CPU 分片，查 `logs/maps-cd-encode*.log`、`cd-encoding/worker*.json` 和 `checked.json`。两个结果目录均位于 `work/runs/maps-v1`。不要重复启动。编码完成前可准备双时相局部 RGB 对照和加入编码特征的解码器，保持原生网格、区域隔离、相同训练与阈值，勿使用验证标签优化。尚未训练该项变化专家。
- [query](QUERY.md) 的 direct、flow 变化检测已核验，legacy 在跑。等完成后再复查检测指标及所有阶段，更新五组分层汇总与看板。原 200 条生成、180 条引导、544 对固定权重和 1,000 条联合专家测试各自独立，待各自完整结果。两卡后续队列未改。

**12 月 25 日 21:17（北京时间）。** [四组查询分割](QUERY.md)已核验，原句七类最高为 semantic 的 42.705%。direct、flow 正在跑变化评测，等各自 legacy 标记后重新核对完整结果。别把前两组的漏检数字用于后两组。后续 B 批、scale、transfer 及固定权重诊断已在队列或运行中，无需重启。

[全量卫星专家对照](MAP_WEEKEND.md)四个 CPU 分片已开始，版本 `tools/maps-1225-19`，日志 `logs/maps-registered*.log`，结果 `work/runs/maps-v1/registered`。完成后自动等待 aligned 两组地图完整验证，再计分。检查已有控制器与容器，避免重复启动。看板新增五模型的两种问法和八种专家组合的进度。原 200 条 FLUX 生成、180 条同图引导与 544 对变化诊断各自独立。

**12 月 25 日 20:17（北京时间）。** [query](QUERY.md) 的 transport、semantic 已核验全部阶段，漏检 1,043、904 对，均未通过。两卡在跑 direct、flow，保留后续 query、scale、transfer 顺序。额外的 544 对固定权重诊断已启动，六个 CPU 分片均已产出首批计数。查 `logs/maps-flow-panel*.log`、`work/runs/maps-v1/flow-panel/worker*.json`、`summary.json` 与容器，勿重复启动。完成后先核对分片、样本数、CPU 与 GPU 最终计数差异，再看各阶段分层效果。此项只定位推理误差。

[SAM 3.1 边界与实际指令覆盖](MAP_WEEKEND.md)已核验，索引和支持掩膜不要重建。FLUX 整图、同图引导 180 条和对齐编码仍在运行。地图专家页新增全量变化漏检与误报分解和 SAM 训练覆盖。Git 仅存 `docs/CHANGE_STRATA.json` 与 `docs/SAM_SUPPORT.json` 两份汇总。服务器脚本版本分别为 `tools/maps-1225-17` 和 `tools/maps-1225-16`，固定权重诊断用 `tools/maps-1225-15`。

**12 月 25 日 19:13（北京时间）。** [query](QUERY.md) 的 semantic、transport 分割均已核验，正在运行变化评测。两份 [训练分支诊断](SCALE.md) 已完成。等待 change 和 legacy 标记后检查 22,248 对全量变化、六项误报、小变化漏检与检测。看板“地图专家”新增地类混淆和问法对照，数据来自 `docs/EMPTY_LAND.json`。两份同预算草地负指令清单已在 `work/runs/maps-v1/grass-pairs` 核验，当前未调度 GPU，勿重复准备或覆盖已排好的协议。原队列、SAM 和 FLUX 实验保持运行。

**12 月 25 日 18:19（北京时间）。** 同图掩膜引导首批 20 条已完成并逐图复算，受限修改的七类均值上升但总错误增加，保留原默认预测。另起 `tools/maps-1225-11` 的 180 条复验，先检查 `logs/maps-guide180-11.log`、`work/runs/maps-v1/guide180/progress.json` 和容器。原 200 条地图生成、9,100 张卫星图编码、SAM 训练区边界和 GPU 任务独立运行。[实验与接续方式](MAP_WEEKEND.md)。

**12 月 25 日 18:16（北京时间）。** 两个 query 模型均有训练完成标记，正在验证。训练区诊断容器已随训练结束启动。首批地图实验产生中文类别名后，后台同步出现 JSON 解析异常，原快照保留。地图面板改为 ASCII 传输后按 UTF-8 严格解码，已验证中文键和后台自动刷新。当前只保留一份同步进程，日志为 `runs/dashboard/maps-watch-11.*.log`。查看 `index.html` 更新时间及日志后再决定是否需要恢复。

**12 月 25 日 18:12（北京时间）。** 已核对首批 20 条地图生成结果，见[周末实验](MAP_WEEKEND.md)。示范版有明显复制，20 条均未通过联合规则。继续等待原 200 条和单独的 20 条本图掩膜引导。新加一组固定像素位置、真实类别监督的局部 RGB 与 RGB 加 FLUX.2 编码特征对照。独立 CPU 进程使用 `tools/maps-1225-10`，先看 `logs/maps-aligned-10.log`、`work/runs/maps-v1/aligned/status.json`、进程和看板。依次进行训练图编码、两组同步训练和完整卫星验证。先查状态再决定是否恢复，勿重复开跑。GPU 上的 semantic 已训练完并开始验证，其他队列顺序不变。

**12 月 25 日 17:49（北京时间）。** 首先查看[周末专家实验](MAP_WEEKEND.md)、[联合解码六组结果](CASCADE_RESULTS.md)、[SAM 3.1 对照](SAM31.md)和[本机地图专家看板](http://127.0.0.1:17869/#maps)。目标为七类 mIoU 和变化前景 IoU 分别达到 80%。用户明确 FLUX 的用途是影像到地图标签。主线保持千问 4B 一份联合增量，外接专家单独记录，任何一项都不应用验证标注学习。

- cascade 六组及验证已完成。query 的两组已启动。随后接 scale 四组，各卡再接 transfer 的专业模型与 4B 训练。工作目录在服务器项目根目录，状态以实时日志为准。周末后备组入口为 `bash tools/maps-1225-06/scripts/run_transfer.sh 0` 和 `1`，两者均已在等待，不能重复启动。第一组使用 RGB 512 像素训练分割专业模型，另一组训练变化专业模型。已启动的主任务不重启。
- 已排好 query 前两组的训练子集诊断，等待对应的 train.done。查看 `logs/scale-probe-{semantic,transport}.log`。只用来看分支输出对训练样本的影响。
- FLUX 已校验并在两个 CPU 容器中执行 200 条同图实验，控制器日志为 `logs/maps-flux-controller.log`，进度查 `logs/maps-flux-{0,1}.log`。保持 `tools/maps-1225-02` 的原评测协议不变。SAM 已完成同图验证，另有 4,096 张训练切片的边界生成任务。任务和真实样例仅在本地与训练服务器。
- 首六个固定展示案例发现明显示范复制，原规则均拒绝。新版单图命令对示范复制另加拦截。额外 20 条千问本图掩膜引导的 FLUX 实验在 `tools/maps-1225-08` 启动，检查 `logs/maps-guided-08.log` 与 `work/runs/maps-v1/guided/progress.json`。看板在有 `rows` 时才显示修改得失。生成标签隔离存放。专业模型和 SAM 的训练期监督仍按原计划运行。独立 CPU 联合命令首次尝试八线程退出 139，两线程验证完成，输出在 `work/runs/maps-v1/check-joint-07`。无需重复。
- 使用一份 PowerShell 7 同步进程，命令为 `& .\scripts\Sync-Dashboard.ps1 -ThroughMaps -Watch`。替代上轮的 ThroughScale。只在旧进程已退出时恢复。本机连接脚本增加非交互 SSH 的 `-n`，避免后台同步进程等待标准输入。本机 Codex 每小时检查一次，周一上午 8 点后汇总。服务器排队不需要本机保持 SSH 连接。

## 12 月 25 日下午的 SAM 准备

**12 月 25 日 16:42（北京时间）。** 已从用户指定的镜像取得 [SAM 3.1](SAM31.md)，权重和许可证在项目下的 `models/sam3.1`。已校验文件与 1,166 项图像分支权重，用户无需再拷贝。六个 CPU 分片和汇总进程已启动，使用 `tools/sam31-1225-02`，不抢占训练卡。先查 `logs/sam31-part*.log`、`logs/sam31-publish.log` 与 `work/runs/sam31-v1/summary.json`。只在核验完毕后汇报子集指标。看板同步仍使用原进程。GPU 两组复验已完成分割，变化验证进行中。

## 12 月 25 日先验生成

**12 月 25 日 16:01（北京时间）。** [SAM 2.1 固定子集](SAM.md)正在 CPU 上单独跑，不占两张训练卡。4B 先验已有 137 份，SAM 处理 136 条。只使用原图和千问预测生成提示，待完整核验后比较。已切换为支持 SAM 的单一 `-ThroughScale -Watch` 同步进程，入口为[同图对照](http://127.0.0.1:17869/#sam)。第一轮 6 组训练及分割验证已完成，其中最后两组正在做变化验证，后两轮继续排队。

## 12 月 25 日扩量队列

**12 月 25 日 14:15（北京时间）。** [扩量对照](SCALE.md)已加入两卡队列，状态 waiting。依次为 cascade-v1 六组、query-v1 六组、scale-v1 四组。第一轮前两组已完成，coarse_fine 和 region 正在做变化验证。各卡独立衔接，无需手工重启。原有 4B 默认模型保持不变。

- 训练副本分别为 `tools/cascade-1225-02`、`tools/query-1225-03`、`tools/scale-1225-03`。对应报告副本末尾分别为 03、05、03。查看各轮日志、状态和 GPU，等待中日志可为空。对照固定清单和阈值，扩量组使用独立训练清单。
- 本机只需一个 `& .\scripts\Sync-Dashboard.ps1 -ThroughScale -Watch`，已启动，覆盖三轮进度、掩膜对照和判读。检查[扩量实验](http://127.0.0.1:17869/#scale)、[四层查询](http://127.0.0.1:17869/#query)、[联合解码](http://127.0.0.1:17869/#cascade)。停止后可手动去掉 -Watch 进行单次同步。

## 12 月 25 日共同错误诊断

**12 月 25 日中午（北京时间）。** 首批分割与变化验证结果见[实验记录](EXPERIMENTS.md)。12:18 仅将 query 报告进程升级到 `tools/query-1225-05`，旧日志中的 KeyboardInterrupt 对应此次切换。新增[共同错误分析](SHARED_ERRORS.md)，若该项缺失请检查查询组报告日志。训练副本仍为 cascade-1225-02、query-1225-03，四个队列进程和 cascade 报告进程不变。不要重启在运行的任务。

## 12 月 25 日第二轮排队

**12 月 25 日 10:32（北京时间）。** 两轮各 6 组已经排好。第一轮 cascade-v1 两卡正在运行，combined 和 verified 分别到 2,070、2,195 步。第二轮 [query-v1](QUERY.md) 已核对两批数据、父权重和 3,400 个地类训练单元，两卡均为 waiting，等待本卡 cascade-v1 三组全部验证结束后自动接续。不要另开训练。

- [看板](http://127.0.0.1:17869/#query)已切到 `-ThroughQuery -Watch`，包含两轮进度和历史结果。保留服务器两个报告进程，本机只需要一个最新同步进程。查看 `logs/{cascade,query}-report.log`、两轮各自的 lane 日志和 `work/runs/{cascade,query}-v1/*.state`。训练和评测使用现有 Docker 镜像。
- 真实 4B 前后向检查已通过。后排组尚无正式精度或 GPU 显存数据。A 批全漏上限、六项误报和独立 B 批规则保持不变。组名以实验目录区分，避免混用早期同名模型。

## 12 月 25 日第一轮启动

**12 月 25 日 10:02（北京时间）。** [变化检测与地物分割联合实验](CASCADE.md)已于 09:56 启动，6 组排在两张 4090 上。GPU 0 正在训练 combined，已到 370/2742 步。GPU 1 正在训练 verified，已到 385/2742 步。两组第 250 步检查点均已核对。尚无新验证成绩，默认权重不变。以实际服务器进度为准。

- 训练目录为 `work/runs/cascade-v1`。两卡按训练、分割、变化、旧任务验证顺序独立推进。先查 `logs/cascade-lane{0,1}.log`、`logs/cascade-report.log` 与 `*.state`。原三轮队列已完成，保留上轮未启动的 weak_local。
- [新看板](http://127.0.0.1:17869/#cascade)已启用。服务器生成分阶段指标、17 组同批对照及固定掩膜样例。本机同步使用 `-ThroughCascade -Watch`。只在进程已停止时按[接续说明](CASCADE.md)恢复。保留未完成结果和历史检查点。

## 上轮最终状态

**12 月 25 日 09:47（北京时间）。** 三轮队列均已结束，双卡空闲。结构实验 8 组、小变化专项 8 组、夜间补充 3 组完成训练及全部验证。[本机看板](http://127.0.0.1:17869/#balance)与服务器的 19 组权重摘要、状态和主要指标一致，见[最终记录](EXPERIMENTS.md)。夜间巡检已结束。

- GPU 0 于 08:28 完成 strong_neg，已过 08:00 新组启动截止时间，weak_local 标为 deferred，未训练、无成绩。GPU 1 的 strong_local 于 09:27 完成，09:28 生成最终报告。无需恢复这三轮队列。
- 没有 A 批模型同时达到全漏少于 875 对及六项误报均未增加。保留 tiles 对照和现有默认权重。多尺度解码的七类边界收益较明确，优先复核局部监督新增命中的掩膜质量和空图误报。未安排新实验。

## 12 月 24 日结构实验中期记录

**12 月 24 日 21:45（北京时间）。** [结构实验同批快照](DETAIL_1224.md)已核验，detail-v1 的 6 组通过四阶段，spatial 和 temporal 已后移，尚未启动。两卡优先交接已完成，GPU 0 正在验证 mining 的变化主库，GPU 1 正在训练 proposal_window。rescue、proposal、window 已完整评测，balance 两卡等待各自的后移组完成。请以实时状态与日志为准。

- 已比对本机看板与服务器的 8 个结构组状态、有效权重与指标、5 个历史参照及同图样例版本。后移组完成后按原计划复核最终报告，不要补写未完成成绩。优先队列与专项夜间巡检继续运行。
- 两批三项联合均改善道路和林地边界，但相对各自的小变化头都增加了全漏。A 批对照仍为 tiles，B 批为 tiles77。未调整训练、阈值或默认权重。

## 夜间补充队列启动记录

**12 月 24 日 16:53（北京时间）。** 今晚优先跑完 [8 组小变化专项及两组后移实验](RESCUE.md)，两张卡各自接续最多两组权重对照。GPU 1 正在训练 rescue，16:53 达 555/2742 步。GPU 0 在 fusion77 变化验证。两条 balance 队列均为 waiting。不要重复启动。进程、阶段与锁优先于文档快照。

- 查看 `logs/rescue-priority*.log`、`logs/balance-lane{0,1}.log`、`logs/{detail,rescue,balance}-report.log`，核对 `work/runs/{detail,rescue,balance}-v1/*.state`、.done 标记、磁盘与温控。交接时 detail-v1/stop 是调度器的专用硬链接，不能删除。见[恢复说明](RESCUE.md)。不要重启已有训练或重复评测。留意两卡软件温控降频，未调整硬件参数。
- 本卡完成后移组后，GPU 1 执行 weak_neg、strong_local，GPU 0 执行 strong_neg、weak_local。北京时间 25 日 08:00 后不再开启新补充组，已启动的组完整评测。原两轮按原计划完成。补充实验只改一个训练权重，继续对照 A 批 875 对及六项误报。未启动组不得计入已评测数。
- [看板](http://127.0.0.1:17869/#balance)使用 `-ThroughBalance -Watch`，同时展示前三轮、同图掩膜和专家判读。若本机离线，服务器独立推进，重新连接后核对最新汇总。只同步经验证的聚合数据与代码。

## 优先队列启动记录

**12 月 24 日 16:43（北京时间）。** 按用户要求，将[小变化专项](RESCUE.md)提前，保留已启动组、全部结果与检查点。16:43:30，hires 四阶段完成，GPU 1 随即启动 rescue。GPU 0 当时仍在评测 fusion77 的变化检测。原八组的 spatial、temporal 都后移到本卡四组专项之后。两轮原清单、训练预算、基线、阈值及默认推理模型保持不变。

| 本卡顺序 | 先完成 | 四组专项 | 最后补跑 |
|---|---|---|---|
| GPU 1 | hires | rescue → window → proposal_window → window_mining | spatial |
| GPU 0 | fusion77 变化及原三任务复测 | proposal → mining → proposal_mining → rescue77 | temporal |

- 看 `logs/rescue-priority*.log`、`logs/{detail,rescue}-report.log`、`work/runs/{detail,rescue}-v1/*.state` 及对应 `*.done`。当前由 `tools/rescue-priority-1224-01/scripts/prioritize_rescue.sh` 统一调度，不能重复启动旧队列。两卡交接期间 `detail-v1/stop` 为调度器持有的临时硬链接，见[交接说明](RESCUE.md)。专项完成后仍需等待后移两组，合并看板的完成标记最后生成。
- [本机看板](http://127.0.0.1:17869/#rescue)继续用 `-ThroughRescue -Watch`。应检查最新阶段、漏检及六项误报变化，B 批仅同批复验。上一轮新结果见[实验记录](EXPERIMENTS.md)。

## 专项最初排队记录

**12 月 24 日 14:28（北京时间）。** 新一轮 [rescue-v1](RESCUE.md) 八组在 14:25 排队，两个独立队列均为 waiting。当前 detail-v1 已完整评完 fusion、prompt 和 tiles77。GPU 0 在评测 warp 的变化，GPU 1 在训练 hires，原八组顺序不变。每张卡等自己的 detail-v1 全部完成并释放互斥锁后接续，GPU 1 先跑三项联合，GPU 0 先跑候选区域。尚无 rescue-v1 成绩。两卡有软件温控降频，未改功耗或风扇。

- 查看 `logs/rescue-lane{0,1}.log`、`logs/rescue-report.log`、`work/runs/rescue-v1/*.state` 和 `summary.json`。代码为独立部署的 `tools/rescue-1224-03`。运行和恢复命令见[本轮说明](RESCUE.md)。不要在运行中重复启动。当前报告和本机同步进程已覆盖两轮，原判读服务保持不变。
- [本机看板](http://127.0.0.1:17869/#rescue)以 `-ThroughRescue -Watch` 同步。A 批同 tiles 逐对比较，目标是全漏少于 875 对且 6 项误报指标均不升。B 批只与 tiles77 比。核对有意义的找回、分割与检测指标后再讨论切换。训练未读验证集或专家反馈。
- 两轮结束时分别核验 `work/runs/{detail,rescue}-v1/RESULTS.md`、阶段完成标记与看板。只同步聚合结果和交接记录，不上传任何私有内容。

## 上一轮启动记录

**12 月 24 日 09:40（北京时间）。** detail-v1 八组已排入两条独立队列。GPU 1 正在训练 fusion，已核对第 250、500 步。GPU 0 等上轮 combined77 在该卡完成变化与原三任务验证并释放锁，再从 tiles77 开始。上轮 guardcd 在 09:15 通过全部验证。旧任务和检查点保留，默认推理权重未变。请先核实实时阶段，勿重复启动。

- 查看 `logs/detail-lane{0,1}.log`、`logs/detail-report.log`、`work/runs/detail-v1/*.state`、`summary.json` 和每组的四阶段标记。训练日志在 `work/runs/detail-v1/组名.train.log`。部署、互斥锁、恢复及评测方式见[本轮说明](DETAIL.md)。仍需关注显卡温度。若有暂停或失败，保留原现场。
- 原[本机看板](http://127.0.0.1:17869/#detail)同步进程已切换为 `-ThroughDetail -Watch`，兼容此前各轮和专家判读。服务器报告每 90 秒刷新，本机每 120 秒同步。状态 waiting 表示本卡等待上轮释放。新分割、变化、检测指标在各阶段核验后显示。对照使用相同训练批次和种子，A 批重点看 tiles、fresh、joint，B 批重点看 tiles77、fresh77、joint77。
- 全部核验后，从服务器下载 `work/runs/detail-v1/RESULTS.md` 到忽略目录，复核对应清单、实际阶段、汇总和看板。仅同步已核验的聚合表与交接，不上传样本、断点、私有图库、配置或完整日志。八组自动队列独立于此前已经结束的夜间巡检。

## 上轮交接记录

**12 月 24 日 08:11（北京时间）夜间汇总。** 结构实验 8/8、原放大实验 10/12 已通过全部四阶段验证。07:36 完成 combined。GPU 0 正在训练 combined77，GPU 1 正在评测 guardcd 的变化主库。两个 priority 队列正常运行。已逐组核对[本机看板](http://127.0.0.1:17869/#atlas)与两轮服务器汇总，20 组的阶段、已生成的权重摘要和主指标一致，训练步数随同步周期稍有滞后。磁盘可用约 1.1 TiB。不要重复启动。

- [核验快照](OVERNIGHT.md)生成于 07:49，08:09 复算一致。表中 15 组已完成全部验证，guardcd 仅有分割结果。另有 3 组早期参考实验 control77、local77、replay 不在这张同批表中。combined77 尚无验证结果。下一次检查先看 guardcd 的变化、原三任务和 combined77 的训练与验证。combined77 只与 fresh77 做同批比较。核对各组阶段标记后，再检查两队列的最终完成标记。
- 本次夜间巡检至此结束，服务器队列与看板进程独立运行。夜间汇总脚本有 16 小时时限，可能早于最后一组结束。若报告已停止更新，先查原进程是否退出，再按下方方法单次复算。不要因报告滞后重训。
- 12 月 23 日 17:52 至 24 日 08:10，每卡各 859 次分钟采样，GPU 0、1 的峰值分别为 90°C、92°C，软件温控降频分别出现 601、397 次，未采到硬件温控降频。建议检查机房散热、机箱进排风和卡间距。未调整功耗或风扇。

[结构分析](ATLAS_EFFECTS.md)包含八种 A 批组合、联合结构 B 批复验和共同漏检。A 批小变化解码最值得单独复验。三项联合对七类均值没有稳定改善，B 批未复现小变化 IoU 增益。保留原默认权重和阈值。建议下一轮优先做同批 tiles、decoder 与对应对照，边界按指令和地类控制修正强度。按[实验记录](EXPERIMENTS.md)区分全空、零重合和空标注待复核，不把验证样本送入训练。复算入口见[结构实验说明](ATLAS.md)。

### 交接过程

**12 月 23 日 17:55 夜间接续。** 两条队列分别在 17:25、17:37 完成交接，临时 stop 已由调度脚本正常解除。both、guard 已完成训练和分割验证，正在评测变化。查看 `logs/priority-lane{0,1}.log` 中的具体组别，lane 状态 running 只表示队列运行，并不证明结构组已经训练。原 12 组和结构 8 组的[看板](http://127.0.0.1:17869/#atlas)均在同步。

### 夜间复核

- 服务器上的独立 CPU 容器运行 [scripts/overnight.py](../scripts/overnight.py)，部署在 `tools/night-1223-01`。17:55 起每 3 分钟检查两个汇总，阶段变化时复核数据并生成 `work/runs/atlas-v1/OVERNIGHT.md`。最长运行 16 小时，或两轮均完成后结束。检查 `logs/overnight-1223.log`。只写这份报告，不更改训练、原看板或默认权重。如果服务已经结束且需要刷新，可在服务器项目目录单次执行 `bash tools/night-1223-01/scripts/atlas_container.sh env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.overnight`。不要同时启动另一个报告进程。
- [仓库对照表](OVERNIGHT.md) 是核验快照，仅列同批可比的实验。刷新时先用连接助手下载服务器报告到 runs，核对生成时间、文件摘要、实际阶段标记、summary.json 和表中差值，再更新仓库快照、实验记录和交接。空缺项不得当作零。保持用户已有文件不变，提交仅含代码和核验后的汇总。
- 本次夜间另开了一份 15 小时的只读显卡采样，每分钟记录一次，查看 `logs/priority-gpu-1223.csv`。使用服务器 UTC 时间，列为时间、GPU 编号、核心温度、风扇百分比、功耗、利用率、已用显存、软件温控降频、硬件温控降频。已观测到软件温控降频。关注持续温控、容器退出、异常日志和验证进度，未调整风扇和功耗。不要清除人工暂停标记。

**12 月 23 日 16:55 已切换为[结构优先顺序](ATLAS.md)。** 前六组完成，both 和 guard 保留原训练和全部评测。每张卡完成当前组后立即接自己的结构实验。GPU 0 先 semantic，GPU 1 先 decoder。fresh77 在 joint77 前跑，combined、combined77 和 guardcd 后移。新调度脚本已接管两张卡，勿重复启动。以 `work/runs/atlas-v1/priority.plan`、`logs/priority-main.log`、`logs/priority-lane{0,1}.log`、`logs/priority-report.log` 和各组实际阶段为准。当前部署为 `tools/priority-1223-01`。

首次交接使用 `zoom-v1/stop` 临时硬链接让原队列在阶段结束后让出设备。它与 `atlas-v1/priority.handoff` 同源，双卡交接后由脚本自行解除。原结构等待脚本显示 paused 时先查 `handoff*.waiting`、接续进程和[看板](http://127.0.0.1:17869/#atlas)，不要手动删除标记或重启训练。原总览进程到期后另有同锁后续进程继续汇总。本机同步沿用 `-ThroughAtlas -Watch`。

### 以下为先前的排队记录

12 月 23 日 16:33，zoom-v1 前四组完成，land 和 change 已通过分割与变化主库核验，正在跑 legacy。两组与 fresh 的[局部放大对照](ZOOM.md)均未改善小变化漏检，分割放大降低了新卫星边界 F1。下一步检查 both 对 land、change 以及 guard 对 fresh，同时核对空标注预测与小变化全漏。atlas-v1 仍在等待，保留现有队列与默认权重。

12 月 23 日 15:00，zoom-v1 已完成四组全套验证，见[换样对照](ZOOM.md)。land 和 change 正在训练，后续均以 fresh 为对照检查放大效果。atlas-v1 两条队列仍在等待。看板同步正常，具体进度请查实时日志。

12 月 23 日 11:42，control77 与 local77 已核验分割和变化主库成绩，正在执行 legacy。其余 10 组排队，atlas-v1 两条等待进程正常。看板的完成计数要求最后的 legacy 阶段也通过。已记录[首两组变化结果](ZOOM.md)。接手时先查看两个实验目录的实时状态。

10:54，后续 [atlas-v1 八组](http://127.0.0.1:17869/#atlas) 已在服务器挂起等待。使用独立代码树 `tools/atlas-code` 与现有 Docker 镜像。两条原队列全部完成后自动接续，切勿手动抢占或重启。先查 `logs/atlas-lane0.log`、`logs/atlas-lane1.log`、`logs/atlas-watch.log` 与 `work/runs/atlas-v1/summary.json`。新旧两轮合并同步用 `& .\scripts\Sync-Dashboard.ps1 -ThroughAtlas`，持续同步时加 `-Watch`。原工作区已有一个持续同步进程。

12 月 23 日 09:20 启动 zoom-v1，两条独立 Docker 队列，各 6 组。10:17，local77 和 control77 均已完成 2,742 步和分割验证，进入变化主库评测。新训练批次 A、B 共 6,600 对，两次核验摘要一致，data.ready 已生成。请查 `logs/zoom-lane0.log`、`logs/zoom-lane1.log`、`logs/zoom-watch.log`、`work/runs/zoom-v1/summary.json` 和每个运行组的 logging.jsonl。状态 failed 表示该组有未完成阶段，其他独立组仍可能在运行。按[队列说明](ZOOM.md)核对后再处理，勿重复启动。

在首组进入验证前，已为新卫星和变化主库接入同一次推理的掩膜对照。服务器汇总和本机同步均已更新。上轮 local 的 76 条 CPU 检查、8 个图库实例和历史图斑统计已核验。每次接续检查 `summary.json` 的 `decoder.errors` 和 `decoder.runs`。主评测结束与辅助结果就绪分开确认。看板的[掩膜对照](http://127.0.0.1:17869/#decoder)可查看错误分布和差异像素。待两组复验完成，先对照 control77 与 local77，再与上一种子核对方向。权重选择结合边界 F1、小变化 IoU、漏检对数、空标注响应和目标检测表现。

原队列服务器汇总使用 `scripts.zoom_report`。新队列汇总使用 `scripts.atlas_report`，合并两轮的[本机看板](http://127.0.0.1:17869/#zoom)。正式评测结束后，核验聚合结果再同步到 Git。保留原默认权重。

## 12 月 22 日的局部监督对照

coverage-v1 两组于 12 月 22 日 17:05 完成，见[结果与配对差值](COVERAGE_RESULTS.md)。本轮后十组复用已核验的 local 权重。

新增风机批次因原图带框已整批排除出后续训练清单。历史权重可能受影响。私有图库与逐条记录不能提交。

## 12 月 21 日的边界与小变化实验

**已结束，等待下一步安排。** 12 月 21 日北京时间 15:25:21、15:33:52 两条截止队列相继结束，两张卡均已释放。结果见[经核验的实验记录](REFINE_RESULTS.md)和[离线指标看板](4B-refine.html)。两份原权重、4 份正式增量、8 份短测增量均已核验。服务器 `work/runs/refine-v1/<组名>/final` 保存本次权重。正式比较看 control 和 refined，loss 与 sides 仅有短测。全部正式结果中，joint4-control 的整体变化 IoU 最高，small4-control 的小变化 IoU 最高，small4-refined 完全漏检最少。保留原默认权重。

12 月 21 日按用户安排，北京时间 16 时前结束。保留 `work/runs/refine-v1/pause-full`，不要自动恢复。检查 `logs/refine-cutoff0.log`、`logs/refine-cutoff1.log` 与 `cutoff0.finished`、`cutoff1.finished`。正式组仅运行两个起点的 refined 和 control，loss、sides 四组正式训练暂停，剩余时间补独立短测。两条原队列在 loss 开始前有计划地退出，核对 paused 标记和未生成的训练计划，详见[截止与复核说明](REFINE.md)。

12 月 21 日上午启动 [4B 分割边界与小变化续训](REFINE.md)。两条队列对应 joint4 和 small4，运行在服务器 Docker 里。先看 `logs/refine-lane0.log`、`logs/refine-lane1.log` 和 `logs/refine-watch.log`，核查 `work/runs/refine-v1/summary.json` 及最新训练记录。每组独立从周末原权重出发。只以完成核验的阶段为准，不把短测结果写入正式表。

原工作区看板使用 `& .\scripts\Sync-Dashboard.ps1 -ThroughRefine`。截止队列结束时 cutoff 和 finished 为真，done 为假。航空彩钢房有路由错误时不补画掩膜。本地离线演示在 `runs/refine-v1/遥感解译同图演示.html`，含样本，禁止提交。重新核验只需在原容器内用 CPU 执行 `python -m scripts.refine_report`，无需训练。

## 上轮结果

周末队列已结束，前后两批的四个结束标记齐全。北京时间 12 月 21 日 00:46 结束汇总，34 组完整评测已核对，6 组候补未启动。finished 为真，done 为假是因为候补到时跳过。周末观察进程已正常退出，无需重启或补跑。权重在服务器项目目录 `work/runs/weekend-v1/<组名>/final`，未切换默认权重。比较整体变化时看 joint4，小变化看 small4、combo、hard、tiny 的不同取舍，卫星分割看 cd4，同时对照上轮 B。优先检查 3,964 对小变化的完全漏检和空图预测面积。

复核使用容器内 `python -m scripts.weekend_results`。本机用 `& .\scripts\Sync-Dashboard.ps1 -ThroughWeekend` 拉取最终汇总和 11 组私有预测，`& .\scripts\Start-Review.ps1` 恢复本机入口。公开版只取服务器的无图像汇总。原始影像、逐图明细、专家判读和权重不提交。

## 周末执行记录

周末已登记首批 14 组、[追加 18 组及 8 组候补](SUNDAY.md)。两张卡各自接续。通过私有连接脚本只读检查服务器项目目录的 `bash work/scripts/run_weekend.sh status`、`bash work/scripts/run_sunday.sh status`、`logs/weekend-lane*.log`、`logs/sunday-lane*.log` 和 `logs/weekend_report.log`。看到 waiting on first-stage lock 表示追加任务在等同卡首批结束。不要重启活动队列。核对 `work/runs/weekend-v1/summary.json` 的 done、finished、各组阶段及完成标记。周日晚按步数分时停开新任务，deferred 为到时未启动，和 failed 分开报告。

接手后先确认是否存在失败组，按[复核流程](WEEKEND.md)处理。完整评测后先比较 0%、5%、15% 航空和四川地块监督，再按[追加对照表](SUNDAY.md)分离训练量、扩充变化图、新增分割窗口、小变化比例和损失函数的影响。优先大类 IoU、边界 F1、小变化 IoU、精确率、召回、零命中和空图。保持整份联合权重，未核验的组不作实测报告。将经核验汇总同步至看板和 Git。

本机 `http://127.0.0.1:17869/#weekend` 显示快照。旧版看板重建会覆盖新阶段，恢复顺序为 masks、nir、extension、weekend。保留所有历史检查点、私有图集与专家判读，不提交私有内容。

2026 年 12 月 18 日 16 时 53 分完成[4B 新卫星及航空三组对照](EXTENSION.md)全部训练和评测。结果在 `work/runs/extension-v1/RESULTS.md` 和 `summary.json`。上轮 RGB 与 A、B、C 的 66 组同图对照已同步本机。B 相对 A 提高新卫星十类均值及边界，C 主要改进航空。小变化零命中 B 最少，像素 IoU 则 A 最高。各组模型在 `work/runs/extension-v1/{A,B,C}/final`。仍未替换默认权重。

2026 年 12 月 18 日 12 时 12 分完成[近红外七组评测](NIR_RESULTS.md)。蒸馏对纯 RGB 十类均值的两次变化为 +0.038 和 −0.015 个百分点。仍推荐 RGB 的 diverse。服务器项目目录用 `bash work/scripts/run_nir.sh status` 和 `tail -10 logs/nir-v1.log` 核对实时状态。七组已全部完成，无需重启。汇总、完整权重、剪除光谱分支的权重及私有图集在 `work/runs/nir-v1`，复用的种子 42 RGB 对照仍在 `objects-v1/diverse`。重建最终看板用镜像中的 `python -m scripts.nir_report`。本机已同步 20 张近红外实验图和七组纯 RGB 掩膜。只有服务器的汇总页可用于公开版。

## 当前权重和数据

- [四川耕地地块边界](PARCEL.md)已完成 695 对切片核验，入选 420 张训练和 118 张验证，按列留出缓冲区。只有一景，不能按 695 个独立区域评估。标签 1 表示边界线，0 包含地块内部，255 忽略。只用于周末配对研究。

- [12 月 18 日新增数据](EXTENSION.md)已从原始目录清点并独立划分。2 米卫星 500 景，排重、隔离后 394 景训练和 102 景验证，沿用蓝绿红近红外、112 转 30 规则。约 0.2 米航空 RGB，0 为背景，1 至 7 为建筑、道路、水体、林地、耕地、大棚、彩钢房。26 幅训练和 7 幅验证。服务器数据目录 `seg-1218-v1` 存放对齐掩膜和私有清单，`abc` 存放已核验的三组实验数据。不要改动原 186 景划分。
- 继续使用一个 Qwen3-VL-4B-Instruct 底座与一份联合增量。建议下一轮从 `work/runs/objects-v1/diverse/final` 出发，`align` 留作小变化专项对照。模型在训练服务器，容器中从项目目录读 `runs/objects-v1/diverse/final`。尚未替用户切换默认权重。历史 `full512-v1`、`full768-v1` 和其他对照仍保留。
- 用户优先关心大类分割与变化，检测主要看保留情况。用户列举的七类是例子。当前按可用标注在 `land-v2` 增加园地、裸地、硬化地表。居民地以房屋建筑近似。原七类未独立训练，保留 700 条指令作为验证子集。参见[分类与切片](LAND.md)和[结构实验](MASKS.md)。改写指令和原指令目录为 `reword` 和 `broad`。
- 变化标注以建设用地为主。不要把空标注图中出现的预测都当成误报。分开统计林草耕水变化的能力需要额外的分类核验。暂不引入异源开源数据。下一轮优先检查林草交界、果园与耕林相邻区、道路和硬化地表边界。大类均值提高，极小变化零命中数增加，需同时检查召回和空标注预测面积。
- 十类补充样本见[清单与分组](OBJECTS.md)和[补充实验结果](OBJECTS_RESULTS.md)。水产养殖、高压线塔按蓝绿红近红外取第 3、2、1 波段。没有可靠配对关系的彩钢房依然隔离。已冻结的私有训练判读快照不覆盖，新增反馈进入下一轮。不要用验证反馈训练。

## 历史分割实验的服务端核验

在训练服务器的项目目录执行 `bash work/scripts/run_masks.sh status`。主实验目录为 `work/runs/objects-v1`。四组为 repeat、diverse、contour、align。每组独立从 fixed 出发。在本机用 `& .\scripts\Sync-Dashboard.ps1 -ThroughMasks` 同步私有图集和看板。公开版只取服务器汇总页面，勿上传本机注入图像后的 HTML。

检查 `masks-complete`、`MASKS.md` 和 `logs/land-audit.log`。旧看板进程曾因起点模型将大棚分割路由到检测而退出。已核对错误指令频次和预测矩阵，保留所有错误并按空掩膜计分。接续汇总见 `logs/masks-reporter.log` 和 `logs/masks-v1.log`。无需重跑训练。镜像内 `python -m scripts.mask_report` 只重建上一轮看板。若重新生成，再执行近红外汇总以保留本轮结果。

## 自适应局部融合实验

专家判读本机入口为 `http://127.0.0.1:17869/`，恢复命令为 `& .\scripts\Start-Review.ps1`。先检查 `runs/dashboard/feedback/reviews.json` 的实际有效条数。已保存时不必让用户导出。没有文件时不能视为已收到旧浏览器中的判读。严禁提交或输出本机写入配置、私有判读 HTML、原始记录。浏览器缓存合并及分流见[说明](REVIEW.md)。

本机 `runs/dashboard/index.html` 包含结构图和[私有判读页](REVIEW.md)。观察进程实时生成汇总，原工作区通过 `scripts/Sync-Dashboard.ps1` 同步。私有图像与判读数据仅在用户授权环境保留。核对 `logs/adaptive-v1.report.log` 和 `logs/adaptive-review.log` 两个附加作业。Git 看板只使用不含私有影像的版本。专家记录分区，验证样本只用于分析。

[4B 指令门控和小框实验](ADAPTIVE.md)沿用 half 作为两组起点。2026 年 12 月 17 日 17 时 16 分已完成[完整验证和单项复查](ADAPTIVE_RESULTS.md)。两组训练结束后原容器首次验证时失去 GPU，已在新容器从已核验的最终权重续评，未重复训练。私有判读页 232 条样例均已同步四份预测。保持原组 half、fresh 和 native 及原始验证集。请勿重启已完成的两组。原工作区命令 `& .\scripts\Sync-Dashboard.ps1 -ThroughMasks` 同步离线看板，另传 `-Watch` 可跟踪至分割和变化实验结束。

## 新整景分割实验

2026 年 12 月 17 日补充的[整景分割数据](SCENES.md)已清点为 186 对。按用户确认的蓝绿红近红外顺序读取。两组训练、六组新场景评测、两组原三份评测、同图复查和关闭局部修正测试均已完成，不要重启。见[完整对照](SCENE_RESULTS.md)。使用 `bash work/scripts/run_scenes.sh status` 核对服务器，`work/runs/seg-scenes-v1/` 下有 `controls.complete`、`train.complete`、`RESULTS.md`、`4B-scenes.html`。本机已同步 `runs/seg-scenes-v1/{half,fresh}/final`、对照表和汇总指标。

下轮联合对照优先 half，新场景分割优先 fresh，树冠边界保留 native。整景数据试验使用原指令层。可优先实验按指令和图像内容调整局部修正强度，检查小框与微小变化误报，保留固定验证集。暂未切换默认权重。完整私有样本、坐标、逐样本复核记录和权重均不提交 Git。

## 原图局部融合接续

2026 年 12 月 17 日完成[原图融合对照](NATIVE.md)，输出根目录为 `work/runs/native-v1`。使用 `bash work/scripts/run_native.sh status` 查队列。[完整指标](NATIVE_RESULTS.md)已核对，原始底座选择题评测单独写入 `vision-probe.json`。本机已同步 `runs/native-v1/{native,focus,native-blend}/final`、`4B-native.html` 和结果摘要。

独立的任务选择层试验与一半更新试验均已完成。native-blend 在 42 种原问法和 32 种补充问法中全部选对任务，另留 36 种中答对 34 种。仅在固定子集补测了空间结果，没有覆盖半数替换或全部替换模型。其余权重在服务器，勿混用结果。

## 夜间实验接续

2026 年 12 月 17 日，[4B 八组对照](NIGHT.md) 已完成，见[完整结果](NIGHT_RESULTS.md)。每组从完整清洗池按配额抽取 6,000 条指令。原项目私有连接脚本已加入 `bash work/scripts/run_night.sh status`。队列的 `complete` 标记和八组各三份通过校验的结果均已确认，无需重复启动。输入清单审计在 `data/cd-ratio-v1/audit.json`，每组输出位于 `work/runs/night-v1/<组名>`，汇总表在 `work/runs/night-v1/ANALYSIS.md`。不要上传私有逐样本复核文件。

本机已取回并校验 `runs/night-v1/{equal,deep}/final`。服务器保留全部八份候选权重。deep 在这八组的新变化验证上最优，equal 用作原图融合对照，原 768 保留作旧变化和分割对照。

八组同图换指令复查也已完成。原工作区的 `runs/night-v1/` 已取回并校验 24 份评测结果、8 份 `query-check.json` 和离线对照表 `4B-comparison.html`。同目录的 `ANALYSIS.md` 含配对重采样和按面积分组的漏检统计。服务器副本位于 `work/runs/night-v1/`。无需重复训练或评测，报告可按[复现命令](NIGHT.md#同图换指令与离线报告)重新生成。

## 变化检测接续

两组 538 步续训、四次 688 条评测与混合组原 9,412 条完整评测均已完成，勿重复启动。本机 `runs/cd-{positive,mixed}-v1/final` 和服务器副本已核对，四份 `validation/result.json` 和 `runs/cd-mixed-v1/legacy-validation/result.json` 已取回。混合组在新增变化验证集的 IoU 最高，原完整验证中旧变化和检测有回退。保留通用基线，尚未执行新增全量联合训练。

原 Windows 工作区默认状态命令已包含 `bash work/scripts/run_change.sh status` 和夜间队列检查。四个目录的索引及全量清单校验均已完成，整理版保留 200,190 对可训练影像。分段日志中的 Counter 只计算当前段，统计使用 `data/cd-full-v1/audit.json` 和 `data/cd-ratio-v1/audit.json`。

- `data/change-index-v1` 存放完整像素索引和训练缓存。只有 `complete.json` 生成才表示四个目录已遍历。原始数据通过私有包装脚本只读挂载。勿再次拷贝压缩包或把索引提交 Git。
- `data/cd-baseline-v1` 与 `data/cd-pilot-v2/{positive,mixed}` 使用同一份 688 条验证清单。弃用没有同图配对的 `cd-pilot-v1`。四份评测在 `work/runs/cd-{512,768,positive,mixed}-v1/validation/result.json`。两个续训版本各有独立的 `final`，不要覆盖原版。
- `tools/finish-change` 已生成 `data/cd-full-v1`，`logs/cd-full-v1.prepare.log` 显示 `complete`。本轮八组使用 `data/cd-ratio-v1/{equal,double}`，均已通过校验。勿覆盖这些输入或重复准备。
- 单列正样本包含旧版全部 2,000 对，禁止直接拼接。使用全量清单前先看 `audit.json`，按任务及正负比例设计抽样。保留原 9,412 条验证及新诊断清单分开评测。

## 同一台电脑换 AI 账号

1. 使用新账号打开原来的本地项目文件夹，保留隐藏的 `.git`、`runs`、`training.local.json`，无需重新克隆。先读本页和 [实验记录](EXPERIMENTS.md)。
2. 在该工作区以 PowerShell 运行下面的只读检查。它显示服务器 UTC 时间、管线状态、训练步数、最近日志、可恢复检查点及显卡占用。新账号使用本机已有的 SSH 和 Git 授权，账号本身不会传递这些权限。

```powershell
git status -sb
git log -1 --oneline
& .\runs\handoff\Connect-Project.ps1
```

3. 原工作区用本机私有脚本连接。额外的远端命令可用 `& .\runs\handoff\Connect-Project.ps1 -Command 'ls work/runs/full768-v1'`。它在服务器项目根目录执行。原始资料索引、历次报告和导出的联合权重在本机 `runs/blue17`、`runs/full512-v1` 和 `runs/full768-v1`。这些目录由 Git 忽略。
4. 如仅有新克隆，代码、汇总和流程可以从 Git 恢复。连接信息和训练产物需要原电脑或已获授权的服务器。进入服务器项目根目录可直接执行 `bash work/scripts/run768.sh status` 和 `bash work/scripts/run_change.sh status`。

### 评测结束后如何取回对照结果

确认状态为 `complete`，再执行下列 PowerShell 命令。比较工具在服务器容器中检查类别、条数、真值总数、匹配计数与阈值，输出只含汇总指标的 Markdown。本机已有文件时先检查当前内容，避免覆盖个人编辑。只同步审阅后的代码和汇总，配置、原始 JSON 和权重保留在原位置。

```powershell
$connect = '.\runs\handoff\Connect-Project.ps1'
& $connect -Command 'tools/container env CUDA_VISIBLE_DEVICES= python scripts/compare_runs.py'
New-Item -ItemType Directory -Force -Path .\runs\full768-v1 | Out-Null
& $connect -Download work/runs/full768-v1/COMPARISON.md -Destination .\runs\full768-v1\
& $connect -Download work/runs/full768-v1/validation -Destination .\runs\full768-v1\
& $connect -Download work/runs/full768-v1/pilot-validation -Destination .\runs\full768-v1\
& $connect -Download work/runs/full768-v1/final -Destination .\runs\full768-v1\
```

本机 PowerShell 脚本默认只读查状态，另外支持 `-Command`、`-Download` 和 `-Upload`。它读取本机配置，临时文件在命令结束时清理。原 Windows 工作区的 Git 远端为 `boringzly/qwen-mapping`，默认分支为 `main`。多账号环境下可在单次 Git 命令中使用 `-c credential.https://github.com.username=boringzly` 指定已有授权账号，无须更改全局配置。

给新会话的一句话

> 继续这个 Qwen 遥感解译项目，先读 AGENTS.md 和 docs/HANDOFF.md，核对服务器状态与实验记录，保留已有权重和划分，从当前进度继续，不要重复启动训练。

## 状态判断

| 当前情况 | 如何接续 |
|---|---|
| `pipeline running` | 查看阶段 train、validation 或 pilot-validation，保持现有作业运行。日志间隔与训练步数不同，评测期间先看进程和显卡 |
| `complete` | 核对 final、validation/result.json 和 pilot-validation/result.json，读取正式实验记录 |
| `failed-train` 或主进程意外结束 | 检查日志与 GPU，修复具体问题，确认没有运行中的任务后，从最新完整的编号检查点恢复 |
| 权重已保存，评测未完成 | 使用 evaluate 模式仅补缺失评测。若已有空目录或不完整结果，先另存旧目录 |

服务器上运行以下命令。每次只选择符合当前进度的一项。训练与恢复会自动进入全量和固定子集评测。默认使用两卡，恢复时保持原卡数、梯度累积、随机种子和清单一致。

```bash
bash work/scripts/run768.sh status
# 示例步数，先确认该编号下有 rs.safetensors、rs.json、optimizer.pt、scheduler.pt 和 trainer_state.json
nohup bash work/scripts/run768.sh resume checkpoint-500 >>logs/full768-v1.launch.log 2>&1 </dev/null &
# 仅在 final 已有且缺评测时使用
nohup bash work/scripts/run768.sh evaluate >>logs/full768-v1.launch.log 2>&1 </dev/null &
# 另做一次新实验时设置新名称
RUN_NAME=full768-repeat nohup bash work/scripts/run768.sh start >logs/full768-repeat.launch.log 2>&1 </dev/null &
```

## 目录和命令

下列路径从服务器项目根目录算起。源代码位于 `work/`，它是部署副本。Git 提交从本地项目执行。代码更新后将改动文件部署至服务器相同相对路径，在镜像中测试。

| 位置 | 内容 |
|---|---|
| `tools/container` | Docker 启动脚本，运行容器时禁用外网。工作目录 `/project`。宿主机无须安装额外 Python 包 |
| `models/Qwen3-VL-4B-Instruct` | 容器内 `/models/Qwen3-VL-4B-Instruct`。正式推理需要此底座 |
| `data/blue17/` | 容器内 `/data/blue17`。train、val 原始索引、instructions_train/val.jsonl、assets、pilot2、SHA256SUMS |
| `tools/index_blue.py`、`split_blue.py`、`expand.py`、`audit.py` | 服务器专用数据转换、划分、子集及审计脚本。当前清单已就绪 |
| `work/runs/{blue-pilot2,full512-v1,full768-v1}/final/` | 联合增量参数 rs.safetensors 和配置 rs.json。容器路径省去开头的 work/ |
| `work/runs/full768-v1/checkpoint-N` | 含优化器、调度器和 RNG 的恢复点。每 500 步保存，保留最近两份 |
| `logs/full768-v1.*` | 运行阶段、训练、全量评测和子集评测日志。文件锁防止同名任务并发启动 |

```bash
tools/container env CUDA_VISIBLE_DEVICES= python -m unittest discover -v
tools/container env CUDA_VISIBLE_DEVICES=0 python mapping.py predict \
  --checkpoint runs/full768-v1/final --prompt '提取水体' \
  --images /data/blue17/assets/35/IMAGE.tif --out runs/new-water-result
```

预测时将示意文件名替换为实际 RGB 影像，使用新的输出目录。一次变化检测需输入两期已配准影像。机器迁移时可通过 `--model` 指向同一底座的其他目录。模型切换至 MoE 时需另开实验，当前 4B 增量权重不能直接套到 MoE。
