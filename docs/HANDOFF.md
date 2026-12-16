# 新会话接手指南

更新时间为 2026 年 12 月 16 日。两轮 4B 全量联合训练和评测均已完成，保留 `full768-v1` 和 `full512-v1`。新增 [变化检测正负样本实验](CHANGE.md)。请同时查阅 [512 与 768 对照](COMPARISON.md) 和 [实验记录](EXPERIMENTS.md)。服务器进程独立运行，关闭客户端或切换 AI 账号不会终止它们。

## 夜间实验接续

2026 年 12 月 16 日已启动 [4B 八组对照](NIGHT.md)，使用完整清洗池按任务配额抽样。原项目私有连接脚本已加入 `bash work/scripts/run_night.sh status`。先看队列锁和 `logs/night-v1.state`。等索引时为 wait-index，等基线时为 wait-baseline，等显卡时为 wait-gpus。不要因前一轮的 complete 重启新队列。输入清单审计在 `data/cd-ratio-v1/audit.json`，每组输出位于 `work/runs/night-v1/<组名>`。训练后还要等 pilot、legacy、change 验证完成。汇总查看 `tools/container env CUDA_VISIBLE_DEVICES= python -m scripts.night status`。只有全部核验结束才有 `work/runs/night-v1/complete`。不要上传私有逐样本复核文件。

## 变化检测接续

两组 538 步续训、四次 688 条评测与混合组原 9,412 条完整评测均已完成，勿重复启动。本机 `runs/cd-{positive,mixed}-v1/final` 和服务器副本已核对，四份 `validation/result.json` 和 `runs/cd-mixed-v1/legacy-validation/result.json` 已取回。混合组在新增变化验证集的 IoU 最高，原完整验证中旧变化和检测有回退。保留通用基线，尚未执行新增全量联合训练。

原 Windows 工作区默认状态命令已包含 `bash work/scripts/run_change.sh status`。手动在服务器项目目录执行也可以。先看 `logs/change-index-v1.log` 末行的来源、累计位置和总数。分段日志中的 Counter 只计算当前段。索引按 val、train、单列正负的固定前缀开始，再完成剩余各段，不能据最后一行的 Counter 推算总量。

- `data/change-index-v1` 存放完整像素索引和训练缓存。只有 `complete.json` 生成才表示四个目录已遍历。原始数据通过私有包装脚本只读挂载。勿再次拷贝压缩包或把索引提交 Git。
- `data/cd-baseline-v1` 与 `data/cd-pilot-v2/{positive,mixed}` 使用同一份 688 条验证清单。弃用没有同图配对的 `cd-pilot-v1`。四份评测在 `work/runs/cd-{512,768,positive,mixed}-v1/validation/result.json`。两个续训版本各有独立的 `final`，不要覆盖原版。
- 服务器已安排索引结束后由 `tools/finish-change` 生成 `data/cd-full-v1`，状态见 `logs/cd-full-v1.prepare.log`。完整清单生成和 SHA-256 校验均成功后输出 `complete`。该任务不会自动启动全量训练。若异常中断，先确认进程、源文件和索引锁，参考 [复现命令](CHANGE.md#复现) 处理缺失步骤，避免覆盖已完成的目录。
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
