# Task 3 胎心率风险分类

默认模型 `hybrid` 只需单条 20 分钟、4 Hz、4,800 点的 FHR。程序在本地运行官方 Task 2 分割器和 Task 3 原生分类器，结合自训练的分时段模型输出异常概率。可以独立于队友的 Task 1 和 Task 2 开发运行。Task 4 保持原有流程，未把原生 FHR 模型直接用于重建信号。

## 运行和交付

按[主办方仓库](https://github.com/wenlizeng/ctg-agent-fetal-assessment-baseline)授权获取数据和官方权重。训练集的 Git LFS 指针需要替换为真实数据。在仓库根目录执行。

```bash
python -m ctg_baseline.run task3 --input-root data --manifest data/task3/manifests/train.csv --output-root output --device cpu
python -m task3.predict --input-root /input --manifest /input/task3/manifests/validation.csv --output-root /output --batch-size 16
```

- 清单需要唯一的 `record_id` 和相对输入根目录的 `fhr_path`。预测只使用当前记录的 FHR，忽略标签和 UC。记录 ID 仅用于输出对齐。
- 按清单顺序写出 `<output-root>/task3/classification.jsonl`。每行只有 `record_id`、`risk_probability` 和 `risk_class`。正类为 1，概率达到 0.5 即判 1。完全缺失的信号回退至训练正例比例。
- 第一个命令可追加 `--task3-model events` 排除官方 Task 3 分类器，`multiscale` 运行[第一版](V1.md)，`baseline` 运行上游原版。第二个命令支持 `--model` 指定评估权重或重训权重。两种新版模型均在内部计算分割概率，无须提供 `--seg-root`。
- [章程核对](V1.md#章程核对)与[赛事页面](https://www.codabench.org/competitions/18457/#/pages-tab)列出了整队提交要求。此分支仅交付 Task 3，未提交 Codabench。仅供竞赛研究。

## 同组对照

共 26,294 条公开训练窗口，正类 13,696 条。按相同波形和重叠 10 分钟波形的指纹连接，得到 13,147 组，每组两条，标签相同。种子 18457 按组切为 18,404 条拟合、2,630 条校准、5,260 条留出。没有患者 ID，无法保证患者隔离。下表按窗口计分，归一化 MCC 为 (MCC + 1) / 2。

| 模型 | AUROC ↑ | 异常类 F1 ↑ | 归一化 MCC ↑ | Brier ↓ |
|---|---:|---:|---:|---:|
| 官方公开权重本地重放 | 0.83723 | 0.74702 | 0.76186 | 0.16327 |
| 官方架构本地重训 | 0.81031 | 0.72363 | 0.73824 | 0.17582 |
| 第一版 multiscale | 0.82789 | 0.73973 | 0.75424 | 0.16743 |
| events | 0.83566 | 0.74688 | 0.75583 | 0.16362 |
| hybrid | **0.84262** | **0.75399** | 0.76170 | **0.15987** |
| 官方重放相对提高 15% 的目标 | 0.96282 | 0.85907 | 0.87614 | — |

**三项均未达到 15% 目标。** hybrid 相对[官方重放](results/reference.json)分别变化 +0.64%、+0.93%、−0.02%。少漏判 59 条，多误报 51 条。以 2,630 个重叠组为单位配对重抽 500 次，三项绝对差的 95% 百分位区间分别为 [0.00083, 0.00988]、[−0.00123, 0.01572]、[−0.00714, 0.00751]。仅 AUROC 区间高于零。该区间没有计入调参、训练随机性和跨数据分布变化。

- [完整对照与权重摘要](results/comparison.json)来自[hybrid 评估权重](results/hybrid_eval.pt)和[events 评估权重](results/events_eval.pt)。这批留出记录在第一版和本轮探索中已被评估过。官方原生分类器可能训练过其中的记录，hybrid 也继承这一风险。以上结果不能用于推断隐藏榜单成绩。
- 控制 Task 3 训练数据的另一组比较使用[本地重训](results/refit.json)的官方架构和 events。两者都冻结官方 Task 2，均不加载官方 Task 3 权重。events 三项相对提升 3.13%、3.21%、2.38%。官方架构采用本地 AdamW 配置训练 5 轮，按校准 BCE 选轮次，无法保证完全复现官方训练过程。
- [事后阈值诊断](results/limits.json)固定 hybrid 风险排序，遍历所有可能的分类截点，F1 和归一化 MCC 分别最多达到 0.76832 和 0.76993。两者可能对应不同截点。这些上界仅针对现有排序，没有用于选阈值或训练。
- [部署 hybrid](../checkpoints/task3_hybrid.pt) 和 [部署 events](../checkpoints/task3_events.pt) 的自研分支用全部公开窗口重训，沿用校准参数，没有独立测试成绩。

## 输入筛选和建模

1. 保留所有窗口。额外构造一个筛选后的视图，只使用 50–210 bpm 的有限观测。相对 9 点局部中位数偏差超过 9 bpm 的位置单独记录为伪差候选。既保留原始特征，也记录清洁片段覆盖度和被屏蔽的变化。
2. 以冻结的分割概率估计背景、加速和减速，量化持续时间、深度、面积、恢复、反弹及不确定性。缺失区间不能单独构成事件。新增 126 个描述量和 17 个序列通道，合计 339 个描述量和 28 个通道，每 5 秒形成一个时间单元。
3. 公开记录呈现每 11 个采样间隔中有 5 个位置可更新的规律。训练对中，两种相位对应前窗和后窗。两种窗口正例率相同，但官方模型在校准集上的 AUROC 分别为 0.8020、0.8858。分时段网络分别汇聚前后 10 分钟的有效观测和高权重局部事件，学习共享及分相位的分类头。训练时以 20% 概率屏蔽相位，未知采样格点使用中性编码。换设备或更改裁窗方式可能破坏此规律。
4. 训练时加入同组同标签窗口的联合损失。推理时相位只从单条波形的变化位置估计，绝不拼接相邻记录。校准集上拟合非负逻辑回归并正则化相位相关的斜率和截距。固定 0.5 决策，无额外阈值偏移。hybrid 的非零权重来自分时段网络、官方原生分类器、第一版时序和局部形态网络。
5. 校准集上只对融合与校准步骤做按组五折交叉验证。基础融合 AUROC 为 0.85030，加入分时段网络后为 0.85419，再加相位校准为 0.85506。前序的[三点中值与单点修复](results/probe.json)、[去重复更新的 120 个特征](results/cadence.json)及[中间窗口增强](results/augmentation.json)均未进入默认配置。增强仅在拟合组中，对重叠部分完全相同且标签一致的两个窗口拼接中段序列特征。增强模型与原模型使用不同种子，结果仅作为探索对照。

## 复现

使用仓库原有 NumPy、SciPy、PyTorch，无需新增依赖。实测环境为 Windows、Python 3.11、PyTorch 2.7.1+cpu。所有缓存写入 `runs/task3/`。保留本地数据及逐条预测，不随 Git 推送。以下流程沿用仓库内的第一版评估和全量权重。如需一并重训第一版，见[原训练命令](V1.md#复现及接入)，用 `--base-eval` 和 `--base-full` 分别指定相应产物。

```bash
python -m task3.prepare --input-root data --workers 4
python -m task3.reference
python -m task3.refit_reference --batch-size 48
python -m task3.prepare_events
python -m task3.fit_events --threads 3
python -m task3.fit_intervals
python -m task3.upgrade
python -m task3.diagnostics
python -m task3.fit_events --full --threads 4
python -m task3.fit_intervals --full
python -m task3.upgrade --package
python -m unittest discover -s tests -p "test_task3*.py" -v
```

可选消融命令如下。

```bash
python -m task3.probe
python -m task3.cadence
python -m task3.fit_intervals --middle
python -m task3.upgrade --audit-augmentation
```

`task3.upgrade` 只将报告和权重写到 `runs/task3/upgrade/`，不会覆盖发布文件。不同平台、线程数和数值库可能造成差异。评估权重只应在对应留出清单上复核，部署权重用于新的无标签输入。
