# Task2 训练版本归档

Task2（FHR 事件分割：baseline / accel / decel）从发布版到 R4 的全部训练脚本、评测脚本、权重与结果。模型建立过程和结果分析见 `doc/task2_improvement.md`。

## 目录

```text
task2-training/
├── scripts/                     # 训练脚本（按迭代顺序）
│   ├── train_task2.py           # v1：同结构复现（单通道 FHR）
│   ├── train_task2_v2.py        # v2：+ 单尺度估计基线通道
│   └── train_task2_v3.py        # v3：多尺度估计基线通道（R4 最终用）
├── eval/                        # 本地评测与对照实验脚本
├── checkpoints/                 # 本地存档权重（见下表）
└── results/<版本>/              # 每个版本的评测 json / 训练日志
```

## 版本一览

同一口径：`task2-training/eval/local_eval.py --mode a`（Task4 训练集抽样 400 条，输入真值 FHR）。

| 版本 | 脚本 / 参数 | 权重 | results 目录 | macro Dice | evidence F1 |
|---|---|---|---|---|---|
| 发布版 | 题目自带 | `checkpoints/task2_light_unet.pt` | `results/published/` | 0.511 | 0.568 |
| 复现 v1 | `train_task2.py` | 仅服务器 | `results/repro_v1/` | 0.602 | 0.683 |
| 变体 A | `train_task2_v2.py --baseline-channel --baseline-source estimate` | 仅服务器 | `results/variantA_2ch_600s/` | 0.734 | 0.826 |
| R2 | `train_task2_v3.py --baseline-scales 600,120` | 仅服务器 | `results/multiscale_r2_600_120/` | 0.720 | 0.821 |
| R4（最终） | `train_task2_v3.py --baseline-scales 600,120,1800` | `checkpoints/task2_ms_unet.pt` | `results/multiscale_r4_600_120_1800/` | 0.767 | 0.851 |
| R4 e80 | 同 R4，`--epochs 80` | 仅服务器 | `results/multiscale_r4_e80/` | 0.744 | 0.837 |

本地只归档了发布版和 R4 权重；复现 v1、变体 A、R2、R4 e80 的权重留在训练服务器 `task2_train_output/` 下（见各结果日志里的路径），需要时按上表脚本参数重训即可复现。

## 复现命令

在仓库根目录执行：

```bash
# 训练 R4
python task2-training/scripts/train_task2_v3.py --baseline-scales 600,120,1800 --out output/task2_run_r4

# 本地评测（mode a，400 条抽样）
python task2-training/eval/local_eval.py --mode a --task2-ckpt task2-training/checkpoints/task2_ms_unet.pt
```

评测结果写到仓库根 `output/local_eval_*.json`。
