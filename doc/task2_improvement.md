# Task2 改进说明

> 分支：`task2-models-results`。本文记录 Task2（FHR 事件分割：基线/加速/减速）从发布版到改进版 R4 的问题诊断、迭代过程和最终方案。

## 1. 问题诊断

发布版权重 `checkpoints/task2_light_unet.pt` 在 Task4 本地评测（`output/local_eval.py` mode a，400 条 Task4 训练集抽样，输入真值 FHR，对照 Task4 分割标注）上：

| | baseline | accel | decel | macro |
|---|---|---|---|---|
| 发布版 | 0.911 | 0.460 | **0.163** | 0.511 |

减速（decel）几乎分不出来，是 Task4 端到端流水的最大瓶颈：它同时拖累 Flow Dice（占 Task4 总分 20%）和 Evidence F1。

## 2. 训练数据与评测口径

- **训练数据**：独立的 Task2 数据集 `data/task2`
  - `data/train/` 下 1387 个 CSV，列为 `fhr,baseline,accAndDec`（4Hz；`baseline`/`accAndDec` 是数据集标注，`accAndDec` ∈ {-1,0,1}）
  - `manifests/train_windows.csv` 共 5296 个 4800 点（20 分钟）窗口
  - 按**录音**分组做 85/15 验证划分（seed 42），避免同一录音窗口跨集合；`best.pt` 按验证集指标挑选
- **本地评测口径**：`output/local_eval.py` mode a
  - 抽 Task4 训练集 400 条（按风险标签分层 200/200），输入 Task4 真值 FHR（`.fetal`）
  - 与 Task4 分割真值比 Dice（三类 + macro）；另统计 evidence F1（事件区间 IoU≥0.3 贪心一对一匹配）
  - 这是 Task2 自身的训练数据集未曾接触过的数据，用于各版本横向对比（非官方隐藏集）
- **事件后处理**：推理时对逐点类别做 `clean_events`（`ctg_baseline/tools.py`）：间隔 ≤20 点的同类事件合并，长度 <60 点（15 秒）的事件丢弃

## 3. 迭代过程与结果

核心思路：发布版权重只吃了 FHR 单通道；而 Task2 数据集里带的 `baseline` 标注在推理时不可得（Task4 只有 wav→FHR）。用可部署的**中值滤波估计基线**作为额外输入通道，让模型在 FHR 曲线之外显式看到基线位置，事件（尤其加速/减速）判定显著改善。

| 版本 | 做法 | baseline | accel | decel | macro | evidence F1 |
|---|---|---|---|---|---|---|
| 发布版 | 题目自带权重（单通道 FHR） | 0.911 | 0.460 | 0.163 | 0.511 | 0.568 |
| 复现版 | `train_task2.py`，同结构重训，单通道 FHR | 0.940 | 0.557 | 0.310 | 0.602 | 0.683 |
| 变体 A（2ch 估计基线） | `train_task2_v2.py --baseline-channel --baseline-source estimate`（600s 中值滤波基线通道） | 0.964 | 0.739 | 0.499 | 0.734 | 0.826 |
| R2 双尺度 | `train_task2_v3.py --baseline-scales 600,120` | 0.959 | 0.671 | 0.530 | 0.720 | 0.821 |
| **R4 三尺度（最终）** | `train_task2_v3.py --baseline-scales 600,120,1800` | **0.966** | **0.752** | **0.580** | **0.767** | **0.851** |
| R4 e80 | 同 R4，80 epoch | 0.962 | 0.746 | 0.525 | 0.744 | 0.837 |

要点：

- 只做同结构复现（单通道）macro 0.511→0.602；加入估计基线通道后到 0.734（decel 0.163→0.499）
- 多尺度基线通道里，600/120/1800 秒组合最好（macro 0.767，decel 0.580，evidence F1 0.851）
- 80 epoch 反而略降，40 epoch 已收敛；最终采用 R4 40 epoch 权重

## 4. 最终方案（R4）算法说明

- **模型**：`CTGSegUNet`（`ctg_baseline/models/task2.py`，轻量 1D U-Net + 残差块，filters [16,32,64,128]，dropout 0.1），3 类输出通道对应 `INDEX_TO_LABEL = (0, 1, -1)` 即 baseline/accel/decel
- **输入**（4 通道）：
  1. FHR：缺失/越界（不在 50–210 bpm）先插值填补，再 `clip((fhr - 110) / 50, -1.2, 2.0)`
  2. 600s 基线通道：对整条 FHR 做 `median_filter(size=600*4+1)`
  3. 120s 基线通道：`median_filter(size=120*4+1)`
  4. 1800s 基线通道：`median_filter(size=1800*4+1)`
  
  三个基线通道都 `clip((base - 140) / 20, -1.2, 2.0)`；尺度列表在训练时写入 checkpoint 的 `arch.scales`，推理时 `Task2Tool` 按它自动构建 1+len(scales) 通道（见 `ctg_baseline/tools.py` 中 `Task2Tool`）
- **损失**：`CombinedSegmentationLoss` = DiceLoss + 0.5 × FocalLoss（`ctg_baseline/models/task2.py`）
- **训练配置**：Adam lr=1e-3，batch 32，40 epoch，分组 85/15 验证（seed 42）
- **输出**：逐点 3 类概率 `probabilities`（3×4800，供 Task3 使用）；`labels = clean_events(argmax)` 用于报告/evidence

## 5. 文件清单

- 模型：`checkpoints/task2_ms_unet.pt`（R4，训练配置 `--baseline-scales 600,120,1800`）
- 训练脚本：`scripts/train_task2.py`（v1，单通道/标注基线）、`scripts/train_task2_v2.py`（v2，单尺度估计基线）、`scripts/train_task2_v3.py`（v3，多尺度估计基线）
- 评测脚本与结果（`output/`，因 `.gitignore` 用强制添加）：
  - `local_eval.py`、`local_eval_a*.json`、`local_eval_b.*`（Task4 抽样评测）
  - `exp_ms_600_120*.log`（R2/R4/e80 结果）、`exp_paper_baseline*.py/.log`（基线估计对照）、`exp_variantA_eval*.py/.log`（变体 A 评测）、`exp_baseline_estimate.py`、`exp_multiscale_eval.py`、`analyze_task2.py`、`sweep_clean.py`

## 6. 复现命令

```bash
# 训练 R4
python scripts/train_task2_v3.py --baseline-scales 600,120,1800 --out output/task2_run_r4

# Task4 本地评测（400 条抽样，mode a）
python output/local_eval.py --mode a --task2-ckpt checkpoints/task2_ms_unet.pt
```

## 7. 已知限制 / 后续

- 本地评测是 Task4 训练集抽样（400 条），非官方隐藏测试集，仅作版本间相对比较
- Task4 实际链路输入是 Task1 重建的 FHR：用 R4 概率在 3016 条重建 FHR 上对比，Dice macro 从真值 FHR 的 0.782 降到 0.519（decel 0.597→0.102），Task2 目前**尚未**针对重建 FHR 微调/重训；这是一个待做的改进方向
- 各中间版本（复现版/2ch/R2/e80）的 checkpoint 存于服务器，本仓库仅归档最终 R4 权重
