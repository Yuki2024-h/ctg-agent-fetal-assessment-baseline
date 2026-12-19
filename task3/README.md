# Task 3 单窗胎心率风险分类

默认模型 `combined` 接收一条 20 分钟、4 Hz、4,800 点的 FHR。程序在本地调用官方 Task 2 分割器和 Task 3 原生分类器。单窗推理无需队友的模型、相邻窗口、标签或外部服务。Task 4 沿用上游流程。仅供竞赛研究。

## 运行

从[主办方仓库](https://github.com/wenlizeng/ctg-agent-fetal-assessment-baseline)按授权获取真实波形和官方权重。Git LFS 指针不能替代数据。在仓库根目录运行。

```bash
python -m ctg_baseline.run task3 --input-root data --manifest data/task3/manifests/train.csv --output-root output --device cpu
python -m task3.predict --input-root /input --manifest /input/task3/manifests/validation.csv --output-root /output --batch-size 16
```

- 清单只需要唯一的 `record_id` 和相对数据根目录的 `fhr_path`。ID 只用于对齐。程序忽略标签和 UC，在 `<output-root>/task3/classification.jsonl` 中依序写出 `record_id`、`risk_probability`、`risk_class`。概率达到 0.5 即输出 1。全缺失记录回退至训练集正例率。
- 第一个入口可追加 `--task3-model refined` 运行校准集选出的版本，`hybrid` 运行第二版，`events` 排除官方 Task 3 分类器，`multiscale` 运行第一版，`baseline` 运行上游模型。第二个入口可用 `--model` 指定权重。
- 默认使用[全量 combined](../checkpoints/task3_combined.pt)。[全量 refined](../checkpoints/task3_refined.pt)也已打包。两套权重中的自研分支均用 26,294 条记录重训，沿用评估时冻结的融合参数，尚无独立测试成绩。
- [章程核对](V1.md#章程核对)和[官方页面](https://www.codabench.org/competitions/18457/#/pages-tab)说明整队提交要求。此处只提供 Task 3 部分。未提交 Codabench，也未完成整队 Docker 终评验收。

## 实际结果和选择依据

使用与[第一版](V1.md)和[第二版](V2.md)相同的种子 18457。把具有相同 10 分钟重叠波形的窗口划在同一组，13,147 组共 26,294 个窗口。拟合、校准和留出集分别有 18,404、2,630 和 5,260 条，没有患者 ID，无法保证患者隔离。全部留出记录都参与评分。归一化 MCC 为 (MCC + 1) / 2。

| 留出集逐窗比较 | AUROC ↑ | 正类 F1 ↑ | 归一化 MCC ↑ | Brier ↓ |
|---|---:|---:|---:|---:|
| 官方公开权重本地重放 | 0.83723 | 0.74702 | 0.76186 | 0.16327 |
| 第二版 hybrid | 0.84262 | 0.75399 | 0.76170 | 0.15987 |
| 第二版加自监督、蒸馏、噪声修正 | 0.84290 | 0.75287 | 0.76030 | 0.15971 |
| 校准集选出的 refined | 0.84349 | **0.75531** | 0.76039 | 0.15958 |
| **默认 combined** | **0.84362** | 0.75482 | **0.76269** | **0.15940** |
| 官方重放相对提高 15% 的目标 | 0.96282 | 0.85907 | 0.87614 | — |

**三项均未达到 15% 目标。** 默认模型比官方重放少漏判 60 条，多误报 47 条。按 2,630 个重叠组配对重抽 500 次，三项绝对差的 95% 百分位区间依次为 [0.00161, 0.01094]、[0.00014, 0.01730]、[−0.00636, 0.00953]。相对第二版的三个区间都包含零。固定当前排序，事后扫描所有截点所得 F1 和归一化 MCC 各自上限为 0.77024 和 0.77124，未用来选阈值。

**评估边界**　校准阶段对融合和相位修正做按组五折交叉验证。用 AUROC 减去 Brier 作为本地选型指标，选出了 refined。另两套配方 three 和 all 的参数也在查看本轮留出结果前固定。随后比较留出结果，选用三项点估计都高于第二版及官方重放的 all 作为默认 combined。留出集已多次使用，选择过程也会引入乐观偏差。官方模型可能见过这些记录，融合模型也继承这一风险。区间没有体现选型、重训或设备变化带来的不确定性。以上均为本地开发结果。

[原始波形重放](results/replay.json)给出两套模型的结果、摘要、分层和区间。[实验明细](results/refinement.json)给出各模型单独的效果、五折比较及冻结参数。评估使用 [combined_eval.pt](results/combined_eval.pt) 和 [refined_eval.pt](results/refined_eval.pt)。

## 训练实验

| 单模型留出集对照 | AUROC | F1 | 归一化 MCC |
|---|---:|---:|---:|
| 波形网络从头监督训练 | 0.80170 | 0.72764 | 0.71773 |
| 同架构加自监督预训练 | 0.82709 | 0.74712 | 0.74582 |
| 原分时段网络，硬标签 | 0.83420 | 0.75010 | 0.75314 |
| 分时段网络加蒸馏 | 0.83489 | 0.75264 | 0.75607 |
| 分时段网络加噪声修正 | 0.83385 | 0.75247 | 0.75269 |
| 波形变化特征与正则化逻辑回归 | 0.83485 | 0.74779 | 0.75178 |

1. **波形自监督**　把每窗拆成 120 个独立的 10 秒片段。随机遮蔽约 30% 的 20 秒区间，重建其中 12 个形态统计量，忽略有效覆盖不足 80% 的目标。只用拟合组预训练 5 轮，随后接入 28 通道时间序列监督微调 10 轮。对照使用相同初始化、监督批序和随机种子 173。单种子结果仍有随机性。
2. **教师学生蒸馏**　每个拟合组先核对两条记录的相位、标签和 2,400 个重叠采样点。教师用前后窗各 339 个描述量及其均值、差分做四折组外预测。训练目标为 65% 硬标签加 35% 教师概率。每个组的教师未训练过该组。学生只看单窗，使用与硬标签对照相同的种子 41、73。教师的 0.87184 AUROC 来自训练组双窗折外预测，不能与单窗留出成绩直接比较。
3. **标签噪声建模**　对拟合组进行四折交叉预测，按采样相位计算最高和最低 5% 风险区间中标签不一致的比例。比例减半且上限为 12%，用于将潜在概率映射到观测标签概率。该估计也包含难例和窗口外信息，无法识别真实错标率。保留全部样本与原始标签。
4. **分时段变化特征**　用全窗和两个半窗提取均值、标准差、平滑极值和时滞变化量，共 672 个特征。拼接第二版的 339 个描述量，用拟合组分位数缩放，结合相位交互做正则化逻辑回归。
5. **组合**　非负逻辑回归融合各模型的对数几率，并保留相位校准。用校准组折外结果平滑选择 F1 与归一化 MCC 的决策偏移。combined 偏移为零，保留自监督、噪声修正和分时段变化特征。蒸馏学生与其他模型信息重叠，拟合系数为零，推理时省去该分支。refined 仅新增分时段变化特征，偏移为 +0.05。

**主要瓶颈**　用拟合组标准差中位数 7.527 bpm 划分，低变异窗口占留出集 2,656 条，贡献 770 个漏判中的 559 个。该组 F1 为 0.44462，官方重放为 0.44882。发现问题后仅在校准组中[试验额外修正](results/variability.json)，按组五折少漏判 6 条、多误报 9 条，整体 AUROC 和归一化 MCC 下降，未采用。

## 复现

使用仓库已有的 NumPy、SciPy 和 PyTorch，实测为 Windows、Python 3.11、PyTorch 2.7.1+cpu。私有缓存和逐条预测只保存在本机。首先生成第一、二版缓存。已有这些缓存可跳过对应步骤。

```bash
python -m task3.prepare --input-root data --workers 4
python -m task3.reference
python -m task3.prepare_events
python -m task3.research
```

四个训练模块共享只读缓存，可独立并行。前三个模块各用两个 PyTorch 线程。以下每条训练命令都需完成，之后再运行融合。加 `--full` 的命令只生成全量部署模型。第二版基础模型直接读取仓库中现有的评估与全量权重。

```bash
python -m task3.wave_ssl
python -m task3.distill
python -m task3.noise
python -m task3.trajectory
python -m task3.wave_ssl --full
python -m task3.distill --full
python -m task3.noise --full
python -m task3.trajectory --full
python -m task3.refine
python -m task3.refine --evaluate
python -m task3.variability
python -m unittest discover -s tests -p "test_task3*.py" -v
```

新结果写入 `runs/task3/research/`。对照用的[消融权重包](results/ablation.pt)含评估、全量分支和无预训练对照。无需训练即可用以下命令导出包含蒸馏学生的 three 组合。省略 `--full` 可导出开发评估版本，改用 `--export all` 可从发布权重重建 combined。

```bash
python -m task3.refine --export three --full
python -m task3.predict --model runs/task3/research/three_full.pt --input-root /input --manifest /input/task3/manifests/validation.csv --output-root /output
```

若已完成[第二版训练与评估](V2.md#复现)并保留 `runs/task3/upgrade/hybrid_holdout.npy`，可运行 `python -m task3.verify_refinement --input-root data`，它从原始波形重放仓库发布的两套评估权重，核对输出顺序、字段、分类、评估指标和文件摘要。
