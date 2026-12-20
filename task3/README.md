# Task 3 单窗胎心率风险分类

默认模型 `chase` 读取一条 20 分钟、4 Hz、4,800 点的 FHR。程序在本地调用公开的 Task 2 分割器和 Task 3 原生分类网络，不需要等待队友交付前两题。推理不使用 UC、相邻记录、记录编号、顺序或标签。Task 4 继续使用上游流程。仅供竞赛研究。

## 当前结果

**整体 AUROC 最好的点估计为 0.84859，比官方公开权重本地重放高 1.36%。整体相对提高 5% 和 15% 的目标均未达到。** 以下为反复用于研发的留出集成绩。公开权重可能见过其中的记录，无法据此推算 Codabench 隐藏集分数。

| 5,260 条留出窗口 | AUROC | AP | F1 | 归一化 MCC | 漏判 | 误报 | 前 2,605 条命中 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 官方公开权重 | 0.83723 | 0.86167 | 0.74702 | 0.76186 | 830 | 442 | 2,015 |
| V5 rank | 0.84457 | 0.87231 | 0.75995 | 0.75987 | 704 | 562 | 2,027 |
| V5 rank_direct（探索） | 0.84548 | 0.87301 | 0.76464 | 0.76352 | 684 | 562 | 2,033 |
| **V6 chase（默认）** | **0.84830** | **0.87524** | **0.76656** | **0.76519** | **677** | **560** | **2,041** |
| V6 pooled（探索） | 0.84859 | 0.87541 | 0.76909 | 0.76678 | 663 | 565 | 2,042 |
| 官方重放 × 1.05 | 0.87910 | — | 0.78437 | 0.79996 | — | — | — |
| 官方重放 × 1.15 | 0.96282 | — | 0.85907 | 0.87614 | — | — | — |

| 2,656 条低变异窗口 | AUROC | AP | F1 | 归一化 MCC | 漏判 | 误报 | 前 546 条命中 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 官方公开权重 | 0.73275 | 0.59855 | 0.44882 | 0.66431 | 557 | 143 | 337 |
| V5 rank | 0.74020 | 0.60692 | 0.48516 | 0.66510 | 507 | 204 | 339 |
| V5 rank_direct（探索） | 0.74036 | 0.60820 | 0.49782 | 0.67447 | 499 | 193 | 349 |
| **V6 chase（默认）** | **0.74756** | **0.61664** | **0.50465** | **0.67532** | **489** | **204** | **347** |
| V6 pooled（探索） | 0.74831 | 0.61673 | 0.51173 | 0.67882 | 482 | 205 | 352 |

采用同一批样本计算每列。F1 为正类 F1，归一化 MCC 为 (MCC + 1) / 2。AP 是非插值平均精确率。漏判与误报按各版本发布的分类结果统计。最后一列在各组内按风险降序取相同条数，与分类阈值无关。预警数沿用 V4，若截点同分则按比例分摊。V6 两版沿用 +0.20 的默认偏移与 0.5 阈值，去掉偏移后默认版的整体 AUROC 仍为 0.84830。

**如何选择版本**

- [chase](results/chase.json) 是通过校准集选出的发布版本。按重叠组配对重抽 500 次，整体 AUROC 相对官方差值为 +0.01106，95% 区间 [0.00579, 0.01626]。相对 V5 默认版为 +0.00372，区间 [0.00237, 0.00496]。低变异组相对 V5 为 +0.00736，区间 [0.00396, 0.01091]。
- [pooled](results/pool.json) 是检查初版 V6 结果后增加的探索版本。低变异 F1 相对 V5 默认版提高 5.48%，相对官方提高 14.02%。在全体窗口上，相比官方少漏判 167 条，多误报 123 条。整体 AUROC 相对 chase 仅提高 0.00029，95% 区间 [−0.00009, 0.00074]。小于预设的 0.0005 发布门槛，保留为可选模型。
- 全体正负样本对的错序比例按 1 − AUROC 计算，同分计半错。官方为 16.28%，pooled 为 15.14%，相对减少 6.98%。这个数描述错误减少的比例，整体 AUROC 增幅仍为 1.36%。

## 训练、选型与消融

沿用种子 18457。公开训练集共 26,294 条窗口，13,147 对共享 10 分钟波形。按重叠组拆成 18,404 条拟合、2,630 条校准、5,260 条留出。低变异组由拟合集有效 FHR 标准差中位数 7.5268755 bpm 确定，留出组中有 842 条阳性。缺少患者 ID，不能保证患者完全隔离。重抽区间没有计入多轮选型、重训和设备分布变化的不确定性。

[融合程序](chase_policy.py)在校准集做五折分组交叉验证，比较 34 种组合，包含 V5 和匹配对照。新候选按整体 AUROC 85% 和低变异 AUROC 15% 加权选择。获选组合的折外 AUROC 分别为 0.86092 和 0.75954，V5 为 0.85984 和 0.75824。发布门槛为留出整体 AUROC 超过 V5 两版，且低变异 AUROC 不低于 V5 默认版。全部超参数在计算这次留出成绩前冻结。另行探索的 pooled 沿用同一划分。

| 单个分支 | 校准 AUROC | 留出 AUROC | 低变异留出 AUROC |
|---|---:|---:|---:|
| 小批次困难配对 | 0.85038 | 0.83459 | 0.72290 |
| 同网络分类对照 | 0.85104 | 0.83551 | 0.72462 |
| 全局困难配对 | 0.85169 | 0.83426 | 0.72267 |
| 条件波形补全 | 0.85052 | 0.83263 | 0.71779 |
| 不做补全的对照 | 0.85023 | 0.83236 | 0.71777 |
| 原生更新统计 | 0.83856 | 0.81938 | 0.70265 |
| 同结构通道对照 | 0.83973 | 0.82396 | 0.70344 |
| 直接输入全部原生更新 | 0.83123 | 0.81428 | 0.69911 |
| 官方卷积特征与困难配对 | 0.85479 | 0.84651 | 0.74734 |
| 同特征全样本对平滑 AUROC | 0.85544 | 0.84607 | 0.74697 |
| 同特征分类对照 | 0.85612 | 0.84750 | 0.74899 |
| 双网络局部排序 | 0.85649 | 0.84740 | 0.74683 |

1. **困难样本排序**　[训练代码](hard.py)在同相位、同变异组内从两个方向挖掘分数接近的正负样本对，混入随机配对，把搜索范围从 20% 收窄至 5%。[全样本对训练](all_pairs.py)借助排序和前缀矩计算 84,481,440 个拟合正负对的平滑错序损失，无需建立完整矩阵。相同卷积特征上的分类对照更好。另测了[跨组残差校正](residual_rank.py)、[多尺度模板](motif_rank.py)与[变化方向及恢复特征](physiology.py)。
2. **生成式波形补全**　[补全模型](completion.py)用训练对中不可见的 10 分钟作为监督，在 5 秒网格上预测频域系数的分布，对生成轨迹的风险求平均。校准集波形平均绝对误差 6.67 bpm，延续边缘数值为 6.70 bpm。诊断时给同一模型真实窗外曲线可达 0.86721，生成曲线为 0.85052。前者需要另一条记录，未计入单窗成绩，也不能作为理论上限。
3. **原生更新建模**　[原生网格模型](native_rate.py)保留 11 个采样点内的 5 个更新位置，包括更新后数值未变的位置。拟合集有效相邻值相等的比例从 68.25% 降至 30.02%。每窗得到 2,182 个更新位置。[完整序列模型](pulse_rank.py)先在更新序列卷积，再融合事件特征。两种方式的单模型分数均未超过对照。
4. **主要收益**　[卷积响应](activation_rank.py)保留官方分类器做全局平均前的局部响应，汇总前后两半、峰值、加速及减速相关信息。[双网络模型](cross_rank.py)按 20 秒对齐公开分割器的中间表示、分类器波形表示和窗口特征，再训练注意力汇总与成对排序。默认版把这两个新分支接入 V5，并重新拟合相位相关的排序权重。[探索版本](pool_study.py)增加每 10 分钟的通道均值与标准差，在一次前向传播中共享编码结果。同步及滞后交叉协方差没有胜过简单汇总。
5. **补充数据**　[迁移实验](results/transfer.json)对官方 Task 4 的 3,016 条训练参考波形排查整窗和半窗重叠，未发现匹配。保留来源独立参数时，全局困难排序的 Task 3 校准 AUROC 从 0.85169 变为 0.85246。发布权重未使用这批附加记录。除比赛提供的数据及权重外未使用其他训练来源。

## 运行

按[主办方说明](https://github.com/wenlizeng/ctg-agent-fetal-assessment-baseline)获取授权数据和权重，确保 Git LFS 指针已替换为真实文件。在仓库根目录运行。

~~~bash
python -m ctg_baseline.run task3 --device cpu --input-root data --manifest data/task3/manifests/train.csv --output-root output
python -m ctg_baseline.run task3 --task3-model pooled --device cpu --input-root data --manifest data/task3/manifests/train.csv --output-root output_pooled
~~~

两个入口分别使用 [chase](../checkpoints/task3_chase.pt) 和 [pooled](../checkpoints/task3_pooled.pt) 全量权重。全量模型的自研分支用 26,294 条记录重训，融合参数沿用校准结果，没有独立测试分数。可通过 `--task3-model` 选择 `rank`、`rank_direct`、`focus` 或 `baseline`。V6、V5 和 V4 支持 `--task3-operating-point neutral`、`balanced` 或 `recall`。

清单只需唯一的 `record_id` 和相对于输入根目录的 `fhr_path`。程序忽略标签列，按顺序写入 `task3/classification.jsonl`，每行包含 `record_id`、`risk_probability`、`risk_class`。全缺失窗口回退到训练集正类比例。概率仅供竞赛评估，不能解释为临床风险。

## 重放和复现

使用现有 NumPy、SciPy 和 PyTorch，实测 Windows、Python 3.11、PyTorch 2.7.1 CPU。下面两次重放使用[默认评估权重](results/chase_eval.pt)和[探索评估权重](results/pooled_eval.pt)，自行生成无标签清单，核验记录顺序、输出格式、整体及低变异分数和固定预算命中数。

~~~bash
python -m task3.prepare --input-root data --workers 4
python -m task3.reference
python -m task3.prepare_events
python -m task3.research
python -m task3.chase_experiment verify --published --input-root data
python -m task3.chase_experiment verify --published --pooled --input-root data
~~~

从源码重训新增分支时先完成上面四项准备。在同一目录中逐行执行。不同模块可以并行，`activation_rank` 的特征缓存供 `all_pairs` 使用。以下 Bash 循环同时列出开发和全量训练命令，Windows 下也可分别运行每条命令并用 `--full` 重训。

~~~bash
for mode in "" "--full"; do
  python -m task3.hard $mode
  python -m task3.hard --global-rank $mode
  python -m task3.completion $mode
  python -m task3.native_rate $mode
  python -m task3.native_rate --control $mode
  python -m task3.motif_rank $mode
  python -m task3.residual_rank $mode
  python -m task3.pulse_rank $mode
  python -m task3.physiology $mode
  python -m task3.activation_rank $mode
  python -m task3.all_pairs $mode
  python -m task3.cross_rank $mode
done
python -m task3.native_rate --profile
python -m task3.completion --diagnose
python -m task3.chase_experiment freeze
python -m task3.chase_experiment evaluate
python -m task3.chase_experiment refit
python -m task3.chase_experiment verify --input-root data
python -m task3.coupling
python -m task3.pool_study
python -m task3.chase_experiment verify --pooled --input-root data
python -m unittest discover -s tests -p "test_*.py"
~~~

[开发与全量对照包](results/chase_study.pt)包含首轮 16 个分支。V5 及更早分支从本仓库已有权重加载。实验输出位于 `runs/task3/chase/`，原始数据、特征缓存和逐条预测不随仓库分发。单独复现迁移对照时需下载 Task 4 训练参考 FHR，并执行 `python -m task3.transfer --input-root data`。

历史记录见[第五版](V5.md)、[第四版](V4.md)、[第三版](V3.md)、[第二版](V2.md)与[第一版章程核对](V1.md#章程核对)。以[赛事页面](https://www.codabench.org/competitions/18457/#/pages-tab)最新说明为准。未提交 Codabench，未验收整队终评镜像。
