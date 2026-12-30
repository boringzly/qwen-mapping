# 4B 地类语义、同义指令与双时相实验

2026 年 12 月 30 日 11:47（北京时间）在服务器排队。前序两组于 13:56 完成验证和配对复核。13:57 两卡分别启动 sat 和 both，训练日志已确认两组均在更新。其余八组按各卡顺序接续。

[实时队列、配对差值及样例](http://127.0.0.1:17869/#mpJoint) · [归档计划和指纹](JOINT_PLAN.json) · [前序两组](GEO.md) · [第三轮结果](REFINEMENT.md)

## 为什么做这组对照

对已复核的 map_3ep 在同一批卫星图上换问法，七类 mIoU 由 49.62% 变为 52.46%，边界 F1 由 23.20% 变为 24.30%。用 scripts.extension_scores.paired_masks 对主问法和改写问法的 79 个空间组按种子 42 重采样 2,000 次，差值 95% 区间分别为 +0.73 至 +5.17、+0.48 至 +1.72 个百分点。单独水域的 IoU 从 53.81% 变为 67.31%。这只说明固定模板间存在差异。训练使用另拟的指令，不拿验证模板选优。

逐对复算 map_3ep、candidate_3ep、context_3ep 与 refined_3ep，前者 584 对小变化全漏中的 564 对是四组共同漏掉的。较大变化真值占图幅超过 1%，贡献了 map_3ep 全部并集的 90.15%。假设只把 3,964 对小变化的预测替换为真值，其余预测不变，整体变化 IoU 也只有 45.02%。这是分组计数推算的上限。后续同时观察大变化的区域完整性与小变化全漏。

## 顺序和控制变量

每张卡独立依次执行，不需要等待另一张卡的同序组。先等当前两组共同通过评分。十组和当前两组都直接从 map_3ep/final 出发，每组一份 Qwen3-VL-4B 联合增量权重，768 输入、RGB 推理、末四层视觉微调、ms-swift、种子 42。基础设置与前序两组一致。对比避免把多训一轮理解成改结构的效果。未更换默认推理权重。

| 顺序 | 卡 0 | 卡 1 | 要回答的问题 |
|---|---|---|---|
| 1 | sat · 语义、同义、时相、DINOv3 卫星版 | both · 语义、同义、时相 | 专用卫星视觉特征能否改善地物识别 |
| 2 | expanded · sat 加 12,000 对新数据 | replay · sat 重复 12,000 个旧样本位置 | 控制步数、面积档、尺寸和指令后，多样性有多大作用 |
| 3 | words · 语义与同义指令 | video · 仅双时相编码 | 任务分开改与联合改有何差异 |
| 4 | semantic · 仅地类语义解码 | ssl · 联合版用 SSL4EO | 同义约束本身是否有效，卫星编码器之间有何差异 |
| 5 | freq · video 加频域对齐 | satfreq · expanded 加频域对齐 | 两种训练条件下，频域处理能否降低误报并保留变化 |

原清单组 37,000 条指令、27,168 个训练单元、6,792 步。expanded、replay、satfreq 各 49,000 条、39,168 个单元、9,792 步。扩量与重复组同预算，重复组只增加访问次数。对比 sat 与 expanded 时应同时报告更新步数变化。各组都保留 21,400 条分割指令、2,100 条检测指令和 300 条历史变化案例。

## 数据核验

| 变化主库真值面积 | 原训练对 | 新增对 | 扩量合计 |
|---|---:|---:|---:|
| 空标注 | 7,200 | 4,800 | 12,000 |
| 非空且不超过 0.1% | 1,440 | 1,200 | 2,640 |
| 超过 0.1% 且不超过 1% | 2,760 | 2,400 | 5,160 |
| 超过 1% | 1,800 | 3,600 | 5,400 |
| 总计 | 13,200 | 12,000 | 25,200 |

scripts/joint_data.py 检查主库索引、保留组及已登记历史训练清单，排除旧样本与筛选器额外训练批的任一期像素摘要。固定种子 1230154，新增 12,000 对均核对双日期像素、标签摘要和面积。筛查无法排除不同裁切及重编码的同地物，不据此声称跨区独立。建设用地变化仍占主要部分。

原 37,000 行原样保留，只有它们能使用已有地图和 SAM 辅助监督。两份追加清单都只使用人工变化标签。变化指令共 25,500 条，其中历史案例 300 条另计在主库表外。新增清单和原图都不入库。

## 模型实现和限制

- 地类分支用共享 11 通道语义图、语言选类、细节和边缘带做掩膜修正。地类编号只作为训练损失目标。推理仍由自然语言驱动，其他任务保留旧通路。
- 同义指令只用于 10 类地表覆盖训练记录。按样本 ID 确定另一种说法，交换原句与改写的学习方向，共用完全相同的增强图。一次无梯度前向提供同类掩膜，另一侧保留真值损失，忽略无效像素。原有同图不同类监督继续生效。这里训练的是等义表达，不保证对任意复杂限定词都能泛化。
- 参考 [Change3D](https://arxiv.org/abs/2503.18803)，用两期原图编码特征和可学习的中间感知帧组成三帧特征序列，经原尺度与池化尺度的三维卷积联合编码。时间方向共享对称卷积核，适用于不分变化方向的二分类。增加稠密区域监督、局部窗口监督和困难背景约束。保留旧的双时相通路。该模块是本项目的改写，未加载论文模型。
- 最后两组参考 [FeaSpect](https://openaccess.thecvf.com/content/CVPR2025/papers/Zang_Feature_Spectrum_Learning_for_Remote_Sensing_Change_Detection_CVPR_2025_paper.pdf) 的特征频谱思路。按通道学习低频幅度混合比例和带宽，保留各自相位。只作用于新增变化分支。
- DINOv3 与 SSL4EO 只参与单期分割。两者均冻结，输入统一缩放至 512，输出步幅 16、1,024 通道。DINOv3 去掉分类与寄存器标记，采用卫星预处理均值和标准差。SSL4EO 使用 ResNet-50 的第三阶段。联合及 DINOv3 组分别新增 399,944 和 432,776 个可训练参数。各自固定编码器及缓冲区随联合检查点保存，恢复和预测不额外访问模型仓库。

## 来源与复现

DINOv3 为 Meta 的 [ViT-L/16 SAT-493M](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)。已从用户指定的 [ModelScope 仓库](https://www.modelscope.cn/models/facebook/dinov3-vitl16-pretrain-sat493m/summary) 下载权重、配置、预处理参数和 LICENSE.md。服务器容器路径为 /models/dinov3-vitl16-pretrain-sat493m。权重 SHA-256 为 `4e6356d992c1301b5e7c275f465e47296c5c4ad17052e262b29fc21e82ccc698`。模型文件及包含其权重的联合检查点不上传 Git，使用时保留上游许可说明。SSL4EO 的来源与授权说明见 [GEO.md](GEO.md)。

- 训练与评测快照 tools/joint-1230-154d，离线汇总快照 tools/joint-1230-154r。输入和运行目录分别为 work/runs/joint-input-v1 与 work/runs/joint-v1。两份 ready.json 的 SHA-256 依次为 `f886bacbbf4303ecd1e4587c605cc26c0e2081de82a9348fba8ea08043d16bc5`、`b85bac433dc97811adb50570dafb0995317c26d9d137eb39ac3bf3ad0f75202c`。归档 JSON 调整了排版，复算按 scripts.map_data.write。35 个计划内代码文件逐一按原始换行核对，历史快照中部分采用 CRLF。
- 无需重启。两卡由 scripts/run_joint.sh 0 和 1 控制，等待 work/runs/geo-v1/paired.verified.json 以及前序完成标记和锁。每 500 步保存，保留最近两份。单个组失败记录 failed 阶段后可继续其他独立组。若异常，先检查进程、锁、磁盘和失败日志，保留断点与旧输出。
- 每组通过分割、变化、检测和独立两次计分后，分别与 map_4ep 和 geo_4ep 配对比较。十项新组间差异在两侧通过后另行计分与复算。看板从已核验报告展示主问法与改写、七类、大小变化、全漏找回与新增、误报、航空与检测。固定 20 个分割和 12 个变化案例，核对同一影像、指令、真值后在本机切换。看板观察为 scripts/Sync-Dashboard.ps1 -Watch -ThroughMaps，工作站离线期间服务器独立推进，status.json 和 status.html 每 90 秒更新，无公网服务。
- 可用 Docker 内的 `python -m unittest test_scene_time test_geo test_evidence test_map_refiner test_query test_swift_training` 做回归。纯新环境在相同挂载下依次使用 scripts.joint_data、设置 QRS_REFINEMENT=ablation 后的 scripts.joint_job prepare 与 scripts.joint_audit preflight sat。已有冻结目录不要再次准备。核验需原模型、训练清单和上游评测结果。

```bash
for f in work/runs/{geo,joint}-v1/lane?.state; do echo "$f $(cat "$f")"; done
tail -n 3 logs/joint154-{0,1,status}.log
ls work/runs/joint-v1/*.verified.json
```
