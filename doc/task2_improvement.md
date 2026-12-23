# Task2 模型建立过程与结果

> 分支：`task2-training`。本文记录 Task2（FHR 事件分割：基线/加速/减速）从问题诊断、模型建立、版本迭代到最终方案 R4 和结果。文件归档在 `task2-training/`（总览见 `task2-training/README.md`）。

## 1. 问题诊断

发布版权重 `checkpoints/task2_light_unet.pt` 在 Task4 本地评测（`task2-training/eval/local_eval.py --mode a`，400 条 Task4 训练集抽样，输入真值 FHR，对照 Task4 分割标注）上：

| | baseline | accel | decel | macro |
|---|---|---|---|---|
| 发布版 | 0.911 | 0.460 | **0.163** | 0.511 |

减速（decel）几乎不能区分，同时拖累 Flow Dice（占 Task4 总分 20%）和 Evidence F1。原因是发布版只吃了 FHR 单通道，而事件判断依赖“相对基线”的偏离，模型要从曲线里隐式学出基线，训练信号不足。

## 2. 模型建立

### 2.1 训练数据

- 独立的 Task2 数据集 `data/task2`
  - `data/train/` 下 1387 个 CSV，列为 `fhr,baseline,accAndDec`（4Hz；`baseline`/`accAndDec` 为数据集标注，`accAndDec` ∈ {-1,0,1}）
  - `manifests/train_windows.csv` 共 5296 个 4800 点（20 分钟）窗口
  - 按**录音**分组做 85/15 验证划分（`split_groups`，seed 42），避免同一录音的窗口同时出现在训练和验证；`best.pt` 按验证集 macro Dice 挑选
- 标签映射：`LABEL_LUT = np.array([2, 0, 1])`，按 `raw + 1` 索引，即 softmax 通道 0/1/2 对应 baseline/accel/decel，推理时 `INDEX_TO_LABEL = (0, 1, -1)`（`ctg_baseline/tools.py`）
- 数据集的 `baseline` 列只用于做对照实验，**不作为推理输入**（Task4 只有 wav→FHR，没有基线标注，用了会造成训练/推理不一致）

### 2.2 模型结构

`CTGSegUNet`（`ctg_baseline/models/task2.py`），轻量 1D U-Net：

- `ResidualConvBlock(in, out, kernel=5, dropout=0.1)`：Conv1d(k=5, same pad) → BN → ReLU → Dropout → Conv1d → BN → + shortcut（通道不匹配时 1×1 Conv）→ ReLU
- 编码器 filters `[16, 32, 64]`，每级后接 `MaxPool1d(2)`；瓶颈 128
- 解码器 filters `[64, 32, 16]`：`Upsample(nearest, ×2)` → `Conv1d(1×1)` → 对齐长度 → concat 跳跃连接 → `ResidualConvBlock`
- 输出 `Conv1d(1×1)` → `softmax(dim=1)`，3 类逐点概率（3×4800）
- 损失：`CombinedSegmentationLoss = DiceLoss(smooth=1.0) + 0.5 × FocalLoss(gamma=2.0, alpha=0.25)`

### 2.3 输入：FHR + 可部署的估计基线

思路：推理时拿不到 `baseline` 标注，就用**中值滤波从 FHR 曲线估计基线**作为额外输入通道，让模型显式看到基线位置再判断偏离。

- 通道 0 FHR：缺失/越界（不在 50–210 bpm）先线性插值填补（`fill_fhr`），再 `clip((fhr - 110) / 50, -1.2, 2.0)`
- 通道 1..k 基线：对整条 FHR 做 `median_filter(size=scale*4+1)`（无效点为 NaN → `nanmedian` 填补），再 `clip((base - 140) / 20, -1.2, 2.0)`
- 尺度列表在训练时写入 checkpoint 的 `arch.scales`；推理时 `Task2Tool`（`ctg_baseline/tools.py`）按 `1 + len(scales)` 自动构建输入通道，无 `arch` 的旧权重退化为单通道

### 2.4 训练配置

Adam lr=1e-3，batch 32，默认 40 epoch，验证集 macro Dice 选最优。

### 2.5 推理后处理

推理输出 `probabilities`（3×4800，供 Task3 使用）；`labels = argmax` 后做 `clean_events`：间隔 ≤20 点的同类事件合并，长度 <60 点（15 秒）的事件丢弃（`ctg_baseline/tools.py`）。

## 3. 版本迭代与结果

评测口径：`task2-training/eval/local_eval.py --mode a`，抽 Task4 训练集 400 条（按风险标签分层 200/200），输入 Task4 真值 FHR（`.fetal`），与 Task4 分割真值比三类 Dice 和 macro；另统计 evidence F1（事件区间 IoU≥0.3 贪心一对一匹配）。这是 Task2 训练数据未接触过的数据，用于版本横向对比（非官方隐藏集）。

| 版本 | 做法 | baseline | accel | decel | macro | evidence F1 | 结果目录 |
|---|---|---|---|---|---|---|---|
| 发布版 | 题目自带权重（单通道 FHR） | 0.911 | 0.460 | 0.163 | 0.511 | 0.568 | `results/published/` |
| 复现 v1 | `train_task2.py`，同结构重训，单通道 FHR | 0.940 | 0.557 | 0.310 | 0.602 | 0.683 | `results/repro_v1/` |
| 变体 A | `train_task2_v2.py --baseline-channel --baseline-source estimate`（600s 估计基线） | 0.964 | 0.739 | 0.499 | 0.734 | 0.826 | `results/variantA_2ch_600s/` |
| R2 双尺度 | `train_task2_v3.py --baseline-scales 600,120` | 0.959 | 0.671 | 0.530 | 0.720 | 0.821 | `results/multiscale_r2_600_120/` |
| **R4 三尺度（最终）** | `train_task2_v3.py --baseline-scales 600,120,1800` | **0.966** | **0.752** | **0.580** | **0.767** | **0.851** | `results/multiscale_r4_600_120_1800/` |
| R4 e80 | 同 R4，80 epoch | 0.962 | 0.746 | 0.525 | 0.744 | 0.837 | `results/multiscale_r4_e80/` |

要点：

- 只做同结构复现（单通道）macro 0.511→0.602；加入估计基线通道后到 0.734（decel 0.163→0.499）
- 多尺度基线通道里，600/120/1800 秒组合最好（macro 0.767，decel 0.580，evidence F1 0.851）
- 80 epoch 反而略降，40 epoch 已收敛；最终采用 R4 40 epoch 权重
- R4 在 Task4 端到端联动指标（`local_eval_a_r4_t3r4.json`，搭配 R4 权重训练时的 Task3）：Task3 原生 AUROC 0.956，F1 0.848，evidence F1 0.853，pooled 0.846（发布版为 0.482）；mode b 小样本（n=24）flow Dice macro 0.483，Task3 flow AUROC 0.965

### 已知局限

R4 在 Task1 **重建** FHR 上评测（3016 条 Task4，非真值 FHR）：Dice 0.948/0.506/0.102，macro 0.519（真值 FHR 口径为 0.970/0.779/0.597，macro 0.782）。重建 FHR 的基线与事件幅度失真是主要瓶颈，端到端提升受 Task1 质量限制。

## 4. 文件清单

- 权重：`task2-training/checkpoints/task2_light_unet.pt`（发布版）、`task2-training/checkpoints/task2_ms_unet.pt`（R4；`checkpoints/task2_ms_unet.pt` 为配置默认路径副本）
  - 复现 v1、变体 A、R2、R4 e80 权重未存本地，在服务器 `task2_train_output/` 下，需要时按上表参数重训
- 训练脚本：`task2-training/scripts/train_task2.py`（v1）、`train_task2_v2.py`（v2）、`train_task2_v3.py`（v3）
- 评测与对照脚本：`task2-training/eval/`（`local_eval.py`、`analyze_task2.py`、`sweep_clean.py`、`exp_baseline_estimate.py`、`exp_paper_baseline*.py`、`exp_variantA_eval*.py`、`exp_multiscale_eval.py`）
- 结果：`task2-training/results/<版本>/`

## 5. 复现命令

在仓库根目录执行：

```bash
# 训练 R4
python task2-training/scripts/train_task2_v3.py --baseline-scales 600,120,1800 --out output/task2_run_r4

# Task4 本地评测（400 条抽样，mode a）
python task2-training/eval/local_eval.py --mode a --task2-ckpt task2-training/checkpoints/task2_ms_unet.pt
```
