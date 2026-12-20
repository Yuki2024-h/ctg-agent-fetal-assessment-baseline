# Task 3 单窗胎心率风险分类

第五版 `rank` 以排序为优先目标。输入只需一条 20 分钟、4 Hz、4,800 点的胎心率波形。程序在本地调用发布的 Task 2 分割器与 Task 3 原生模型，推理不依赖队友模型、记录编号、其他窗口、UC 或标签。Task 4 沿用上游流程。仅供竞赛研究。

## 分数与选择

**最佳留出点估计来自单视图版 `rank_direct`。相对官方公开权重本地重放，AUROC 提高 0.99%，F1 提高 2.36%，归一化 MCC 提高 0.22%。整体三项相对提升 15% 的目标均未达到。** 单视图版在查看留出集消融结果后选出，可能存在选择偏差。默认保留事先通过校准集选出的 `rank`。

| 5,260 个留出窗口 | AUROC ↑ | 平均精确率 AP ↑ | 正类 F1 ↑ | 归一化 MCC ↑ | 漏判 | 误报 |
|---|---:|---:|---:|---:|---:|---:|
| 官方公开权重 | 0.83723 | 0.86167 | 0.74702 | 0.76186 | 830 | 442 |
| V4 focus | 0.84374 | 0.87115 | 0.76266 | 0.76053 | 682 | 579 |
| **V5 rank** | **0.84457** | **0.87231** | 0.75995 | 0.75987 | 704 | 562 |
| V5 rank_direct（探索） | 0.84548 | 0.87301 | 0.76464 | 0.76352 | 684 | 562 |
| 官方重放 × 1.15 | 0.96282 | — | 0.85907 | 0.87614 | — | — |

| 2,656 个低变异窗口 | AUROC ↑ | AP ↑ | 正类 F1 ↑ | 归一化 MCC ↑ | 漏判 | 误报 |
|---|---:|---:|---:|---:|---:|---:|
| 官方公开权重 | 0.73275 | 0.59855 | 0.44882 | 0.66431 | 557 | 143 |
| V4 focus | 0.73870 | 0.60640 | 0.49424 | 0.67010 | 499 | 203 |
| **V5 rank** | **0.74020** | **0.60692** | 0.48516 | 0.66510 | 507 | 204 |
| V5 rank_direct（探索） | 0.74036 | 0.60820 | 0.49782 | 0.67447 | 499 | 193 |

**同样数量的预警能命中多少阳性？** 按各组内得分从高到低取前 k 条，k 固定为 V4 的预警数。同分处按比例分配。全体取前 2,605 条，官方、V4、V5 默认版和单视图版依次命中 2,015、2,026、2,027、2,033 条。低变异组取前 546 条，依次命中 337、343、339、349 条。单视图版相对 V4 分别多命中 7 条和 6 条。

复用种子 18457 的重叠分组划分。13,147 对窗口按组拆为拟合 18,404 条、校准 2,630 条、留出 5,260 条。同对含 10 分钟完全相同的波形，未提供患者 ID，无法确认患者隔离。低变异定义沿用拟合集有效 FHR 标准差中位数 7.5268755 bpm，低变异留出组含 842 个阳性。归一化 MCC 为 (MCC + 1) / 2。AP 为非插值平均精确率，仅作排序诊断。

按重叠组配对重抽 500 次，V5 默认版相对官方重放的整体 AUROC 差值为 +0.00734，95% 区间 [0.00188, 0.01260]。相对 V4 的整体差值为 +0.00083，区间 [−0.00149, 0.00285]，低变异差值为 +0.00151，区间 [−0.00356, 0.00618]。单视图版相对 V4 的整体差值为 +0.00174，区间 [0.00067, 0.00294]，未校正留出选型。当前数据无法确认 V5 对 V4 有稳定优势。

本轮沿用 V4 的默认偏移 +0.20 和 0.5 分类阈值，没有搜索新阈值。去掉偏移后 V5 的整体 AUROC 仍为 0.84457。固定当前排序，事后遍历所有截点，F1 和归一化 MCC 分别最高为 0.76892 和 0.77309，未用于选型。

## 实验与数据发现

1. **标签机制**　[组级监督](label_process.py)先核验拟合集中 9,202 对的标签、采样相位及重叠区，再用三个 10 分钟片段描述一组，重叠区仅计一次。单窗和组级任务共享分类头，对照取消组级损失。按可靠采样点上 Task 2 减速后验质量的第 75 百分位划分，三段均未超过该值时阳性率 37.67%，仅首段、中段、末段超过时依次为 57.04%、70.49%、66.09%，三段都超过时为 80.02%。这些关联无法确定官方标注规则。
2. **窗口外信息**　[条件混合模型](outside.py)把训练时可见的窗外 10 分钟统计量软聚类为 8 个状态。单窗网络预测状态分布，并对各状态下的阳性概率加权求和。对照仅使用边缘分类损失。校准集上预测状态的最大概率平均为 27.83%，仅凭状态分布和拟合组阳性率排序，低变异 AUROC 为 0.62158。另一项仅用于诊断的校准实验中，组级监督模型只看低变异单窗时 AUROC 为 0.73340，同时给出相邻窗口时为 0.79636。双窗分数无法作为单窗部署成绩。
3. **跨尺度表征**　[分层卷积](scales.py)从 5 秒输入提取 15 秒、1 分钟、5 分钟的特征，长时段调节短时段证据。加入成对排序损失，并训练交叉熵对照。对六个时序分支，在同一窗口内按 0、±5、±10 秒移动特征序列，边界复制，平均五次对数几率。采样相位始终由原始窗口估计。跨尺度排序模型单独的留出 AUROC 从 0.81179 升到 0.82650。
4. **减速形态**　[减速对齐模型](trigger.py)比较 15、45、105 秒尺度下局部低谷与前后两侧的差异，汇总 288 个支持度、下降、恢复及形态特征。用四个种子训练含排序损失的网络。去掉这些特征后单模型 AUROC 从 0.83456 变为 0.83468，未观察到独立优势。

### 如何选出默认模型

[融合程序](rank_policy.py)在校准组做五折交叉验证，对比八种组合。先要求整体折外 AUROC 不低于 V4，再按整体 AUROC 75%、低变异 AUROC 20%、全体前半数和低变异前五分之一的精确率各 2.5% 选型。获选的 `phase_rank` 在校准集折外整体与低变异 AUROC 为 0.85984 和 0.75824，对应 V4 为 0.85797 和 0.75294。

融合层抽取 32,768 个正负样本对，以 60% 成对排序损失和 40% 逐窗交叉熵联合训练。不同采样相位共享主权重，另学带正则化的偏差，未知相位只用主权重。校准后冻结模型。预设的发布条件是留出整体 AUROC 提高、低变异 AUROC 降幅至多 0.001。V5 满足该条件，设为默认，继续保留 V4。

### 选型后的消融与单视图版本

冻结默认版后，逐一移除每组新增网络及其对照，只在校准集重拟合融合权重。移除跨尺度网络后整体 AUROC 下降 0.00090，移除相位权重后下降 0.00094。分别移除组级监督、窗外状态或减速形态分支时，整体变化的绝对值均小于 0.00003。

取消六个时序分支的平移平均后，整体留出 AUROC 升至 0.84548。该版本的校准集折外 AUROC 为 0.85789，低于默认版的 0.85984。它与默认版共用全部网络，加载[单视图融合系数](../checkpoints/task3_rank_direct.json)，不调整决策阈值。该对照同时改变输入视图与融合权重，无法将增益全部归因于平移。

[实验报告](results/rank.json)给出分层成绩、各路线对照、训练组标签关联、校准阶段窗外信息诊断、模型摘要与区间。[原始重放报告](results/rank_replay.json)给出 AP、固定预警数和单视图版结果。默认版全部 5,260 条无标签清单输出与评估缓存分类一致，最大分数差小于 0.00000002。

这些结果来自多轮使用的开发留出集，发布决策也参考了留出成绩。[上游公开模型](https://github.com/wenlizeng/ctg-agent-fetal-assessment-baseline)使用比赛训练数据，可能见过这些记录。区间不包含选型、重复使用数据、重训及设备分布变化的不确定性。未提交 Codabench，未做整队 Docker 终评验收。

## 运行与重放

按授权获取真实数据及官方权重，确认已下载 Git LFS 所指文件。在仓库根目录使用任一入口。

```bash
python -m ctg_baseline.run task3 --input-root data --manifest data/task3/manifests/train.csv --output-root output --device cpu
python -m task3.predict --input-root /input --manifest /input/task3/manifests/validation.csv --output-root /output --batch-size 16
```

- 第一个入口默认 `--task3-model rank`。追加 `--task3-model rank_direct` 运行单视图版，使用 `--task3-model focus` 运行 V4，使用 `--task3-model baseline` 运行上游版本。V4 和 V5 均可设 `--task3-operating-point neutral`、`balanced` 或 `recall`，对应偏移 0、0.20、0.60。第二个入口用 `--model` 指定权重，`--operating-point` 选择档位。V5 权重追加 `--direct` 运行单视图版。
- 清单需要唯一的 `record_id` 和相对于数据根目录的 `fhr_path`。程序按顺序输出 `<output-root>/task3/classification.jsonl`，字段为 `record_id`、`risk_probability`、`risk_class`。全缺失时返回训练集阳性率。分数不可解释为临床风险概率。
- [默认权重](../checkpoints/task3_rank.pt)在 26,294 条记录上重训自研分支，沿用冻结的融合参数，没有独立测试成绩。上表使用[评估权重](results/rank_eval.pt)。[对照权重包](results/rank_study.pt)收录新增的八个分支及其开发和全量参数。

只需在本地重放评估权重时运行以下命令。已有同一数据和上游版本的缓存可跳过相应准备步骤。

```bash
python -m task3.prepare --input-root data --workers 4
python -m task3.reference
python -m task3.verify_rank --input-root data
```

## 重训与验证

使用已有 NumPy、SciPy 和 PyTorch，实测 Windows、Python 3.11、PyTorch 2.7.1+cpu。先执行上面的数据准备与官方重放，再创建只读特征缓存。

```bash
python -m task3.prepare_events
python -m task3.research
```

以下四个模块可并行。每个模块都需要开发与全量两套训练，`outside` 自动训练同结构对照，其余模块单独运行 `--control`。

```bash
python -m task3.label_process
python -m task3.label_process --control
python -m task3.label_process --full
python -m task3.label_process --full --control
python -m task3.outside
python -m task3.outside --full
python -m task3.scales
python -m task3.scales --control
python -m task3.scales --full
python -m task3.scales --full --control
python -m task3.trigger
python -m task3.trigger --control
python -m task3.trigger --full
python -m task3.trigger --full --control
```

训练完成后按下列顺序计算诊断、校准、冻结、评估并打包。结果写入 `runs/task3/rank/`。波形缓存和逐条预测保留在本机。

```bash
python -m task3.label_process --profile
python -m task3.label_process --context
python -m task3.outside --diagnose
python -m task3.rank_scores
python -m task3.rank_experiment freeze
python -m task3.rank_experiment evaluate
python -m task3.rank_experiment refit
python -m task3.rank_experiment report
python -m task3.rank_direct
python -m unittest discover -s tests -p "test_*.py" -v
```

往期记录见[第四版](V4.md)、[第三版](V3.md)、[第二版](V2.md)与[第一版及章程核对](V1.md#章程核对)。比赛要求以[赛事页面](https://www.codabench.org/competitions/18457/#/pages-tab)为准。
