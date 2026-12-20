# Task 3 单窗胎心率风险分类

**单窗 AUROC 最高点估计 0.84923，相对官方公开权重本地重放提高 1.43%。** 相对提升 5% 需要 0.87910，提升 15% 需要 0.96282。两项目标均未达到。这里的数字来自公开训练数据上的开发实验，不能当作 Codabench 隐藏集成绩。

输入为一条 20 分钟、4 Hz、4,800 点的 FHR。程序在本地调用公开网络，无须等待 Task 1、Task 2 的新模型。推理不读取 UC、相邻窗口、记录编号、记录顺序或标签作为特征。Task 4 保留上游流程。仅供竞赛研究。

## 选用模型

| 5,260 条留出窗口 | AUROC | AP | F1 | 归一化 MCC | 漏判 | 误报 | 前 2,605 条命中 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 官方公开权重 | 0.83723 | 0.86167 | 0.74702 | 0.76186 | 830 | 442 | 2,015 |
| [V6 chase（默认）](results/chase.json) | 0.84830 | 0.87524 | 0.76656 | 0.76519 | 677 | 560 | 2,041 |
| [V6 pooled](results/pool.json) | 0.84859 | 0.87541 | 0.76909 | 0.76678 | 663 | 565 | 2,042 |
| [V7 deep](results/deep.json) | 0.84870 | **0.87550** | **0.76917** | 0.76677 | 662 | 566 | **2,044** |
| [V7 joint（探索）](results/joint.json) | **0.84923** | 0.87446 | 0.76692 | 0.75808 | 617 | 654 | 2,040 |

| 2,656 条低变异窗口 | AUROC | AP | F1 | 归一化 MCC | 漏判 | 误报 | 前 546 条命中 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 官方公开权重 | 0.73275 | 0.59855 | 0.44882 | 0.66431 | 557 | 143 | 337 |
| V6 chase | 0.74756 | 0.61664 | 0.50465 | 0.67532 | 489 | 204 | 347 |
| V6 pooled | 0.74831 | 0.61673 | 0.51173 | 0.67882 | 482 | 205 | 352 |
| V7 deep | 0.74825 | 0.61675 | 0.51067 | 0.67826 | 483 | 205 | 353 |
| V7 joint | **0.75226** | **0.61964** | **0.52575** | 0.67748 | 454 | 246 | 353 |

- **追求排序能力时优先在新数据上验证 `joint`**。这个单模型用一组线性系数读取三个预训练网络的局部特征。新增权重约 86 KB，需另备公开网络。它在查看各分支留出成绩后选出。与官方相比，整体 AUROC 差值为 +0.01200，按重叠组配对重抽 500 次的 95% 区间为 [0.00753, 0.01706]。低变异 F1 相对提升 17.14%，少漏判 103 条，也多误报 103 条。全体窗口归一化 MCC 低于官方。
- **固定预警数量时优先验证 `deep`**。它在校准集五折分组交叉验证的 20 种组合中按整体 AUROC 入选。相比 V6 pooled，整体 AUROC 只增加 0.00011，差值区间为 [−0.00028, 0.00048]，小于预定发布门槛 0.0005。相较 deep，joint 的差值区间也跨零。保留 `chase` 为默认模型。
- F1 按正类计算，归一化 MCC 为 (MCC + 1) / 2。AP 是非插值平均精确率。固定条数取组内风险排名，截点同分按比例分摊。V7 沿用 V6 的 +0.20 logit 偏移和 0.5 阈值。偏移不改变 AUROC。

## 评估边界

共 26,294 条训练窗口。用整窗和半窗波形指纹确定 13,147 对重叠窗口。每对共享 10 分钟，训练清单中同对标签一致。种子 18457 按组切分为 18,404 条拟合、2,630 条校准和 5,260 条留出。留出组中 2,708 条阳性。低变异指有效 FHR 标准差不超过拟合集的中位数 7.5268755 bpm，留出组中这一子集有 842 条阳性。

这份留出集在多轮研发中重复使用。缺少可靠患者编号，无法证实患者完全隔离。公开预训练网络可能见过评估波形。区间仅反映当前预测在组间重抽时的波动，不含反复选型或重训的不确定性。全量权重在全部训练窗口上重训自研分支，不能用上述数字表示全量模型的独立表现。

另以种子 77731 按重叠组做[全数据五折复核](deep_oof.py)，每次只重训 joint 的读出层。五折中每一折都高于同折官方重放。合并折外预测的整体 AUROC 从 0.84307 提高到 0.85474（+1.38%），低变异组从 0.73801 提高到 0.75301。低变异 F1 从 0.44409 提高到 0.53802（+21.15%），多命中 586 条，多误报 512 条。该复核在选定模型后进行，仍使用同一批来源。

## 三个并行方向

| 单分支排序 | 校准 AUROC | 留出 AUROC | 低变异留出 AUROC |
|---|---:|---:|---:|
| 分割器编码与解码层 | 0.85199 | 0.83653 | 0.72403 |
| 原生分类网络 | 0.85847 | 0.84894 | 0.75264 |
| 重建信号分类网络 | 0.85576 | 0.84544 | 0.74822 |
| 分割解码器与原生分类器 | 0.85950 | 0.84844 | 0.74908 |
| 三网络联合特征 joint | 0.85888 | 0.84923 | 0.75226 |
| 分层压缩与时序卷积 | 0.85414 | 0.84423 | 0.74209 |
| 跨源迁移对照 | 0.85654 | 0.84832 | 0.74794 |
| 跨源迁移 | 0.85743 | 0.84816 | 0.74818 |
| 不确定性对照 | 0.85993 | 0.84750 | 0.74753 |
| 不确定性分支 | 0.86008 | 0.84722 | 0.74674 |

1. [深层预训练特征](deep_maps.py)将公开 Task 2 网络的 7 个层级与两个 Task 3 分类器各 6 个层级对齐到 60 个 20 秒区间。每个分类器保留 3 个波形块、2 个事件块以及局部融合层。[joint](deep_readout.py)取其中 8 个层级，分前后半窗计算通道均值和标准差，拼接 339 个窗口特征，使用稳健缩放与采样相位交互。另测试分层主成分压缩、时序卷积和随机傅里叶特征。
2. [跨数据源迁移](domain7.py)额外读取官方 Task 4 的 3,016 条训练参考 FHR，其中 1,165 条阳性。排除与 Task 3 的整窗、半窗精确重叠，分来源归一化，拟合共享与来源专用参数。校准收益未在整体留出复现，两个发布的 V7 推理模型均未加入这一分支。
3. [标签不确定性](uncertain7.py)在拟合集按重叠组交叉拟合，利用两视图预测分歧估计信息不足的可能性，再由单窗特征预测混合权重。分歧不能证实标签有误。该分支单独未超过对照，但与 V6 pooled 组合后的折外校准 AUROC 为 0.86213，V6 pooled 为 0.86150。

## 换方向后的结果

[补充实验](results/deep_followups.json)保留成功和失败的对照。每种单窗方法都使用原始标签，未删除困难窗口。

- [核蒸馏](deep_privileged.py)按训练组计算留一教师分数，九种学生设置中校准 AUROC 最高 0.85585。加入[双窗联合损失](deep_context.py)后，校准 AUROC 从 0.85888 下滑到 0.85846 或更低。
- 保留更细时间分段、分钟极值和时间趋势的三种读出最高为 0.85582。[推理增强](deep_views.py)中时间抖动、偏移和增益均未超过原始信号。
- [低秩微调](deep_adapter.py)在原生与重建分类器的融合层各加入秩 8 的增量矩阵。两组随机种子下取平均分数，校准 AUROC 为 0.85113，冻结层对照为 0.85153。
- [窗外信息诊断](deep_diagnostic.py)仅用于研究。joint 前窗 AUROC 为 0.82048，后窗为 0.87416。单独训练一个可看两个窗口的模型，三个版本在 2,630 对记录上的 AUROC 为 0.87621～0.87852。它们实际看到了 30 分钟，不能算作单窗成绩，也无法据此断言单窗的理论上限。预测入口不使用双窗推理。

## 独立运行

按[主办方仓库](https://github.com/wenlizeng/ctg-agent-fetal-assessment-baseline)说明获取授权波形及真实权重，确认 Git LFS 指针已经替换。在仓库根目录运行。将清单路径替换为对应赛段清单。

~~~bash
python -m ctg_baseline.run task3 --task3-model joint --device cpu --input-root data --manifest data/task3/manifests/train.csv --output-root output_joint
python -m ctg_baseline.run task3 --task3-model deep --device cpu --input-root data --manifest data/task3/manifests/train.csv --output-root output_deep
~~~

清单包含唯一的 `record_id` 和相对于输入根目录的 `fhr_path`。按清单顺序写入 `task3/classification.jsonl`，每行包含 `record_id`、`risk_probability`、`risk_class`。全缺失窗口回退到训练正类比例。可用 `--task3-operating-point` 选择 `neutral`、`balanced` 或 `recall`。使用 `--task3-model baseline` 重放原流程。未提交 Codabench，未验收整队终评镜像。

## 从原始波形重放

使用现有 NumPy、SciPy 和 PyTorch，实测 Windows、Python 3.11、PyTorch 2.7.1 CPU。以下命令生成无标签清单，读取仓库内的评估版权重，校验顺序、格式、指标和固定预算命中数。

~~~bash
python -m task3.prepare --input-root data --workers 4
python -m task3.reference
python -m task3.prepare_events
python -m task3.research
python -m task3.deep_experiment verify --published --input-root data
python -m task3.deep_compact --published --input-root data
~~~

[全量 joint](../checkpoints/task3_joint.pt)、[全量 deep](../checkpoints/task3_deep.pt)、[评估 joint](results/joint_eval.pt)、[评估 deep](results/deep_eval.pt) 及[分支权重](results/deep_study.pt)均有对应的 SHA-256 记录。原始数据、特征缓存和逐条预测不分发。

## 重训与复现实验

先执行上面的四项数据准备。V7 依赖仓库中已发布的旧版评估与全量权重。跨源对照另需官方 Task 4 训练参考波形。19 层本地缓存约 3.53 GB。先单独构建两个共享缓存，再运行其他模块以避免同时写入。以下为 Bash 命令，Windows 也可逐条执行开发训练和带 `--full` 的全量重训。

~~~bash
python -m task3.deep_maps
python -m task3.uncertain7
for mode in "" "--full"; do
  python -m task3.deep_readout $mode
  python -m task3.deep_sequence $mode
  python -m task3.domain7 --input-root data $mode
  python -m task3.kernel7 $mode
done
python -m task3.uncertain7 --full
python -m task3.deep_scores --part cal
python -m task3.deep_experiment freeze
python -m task3.deep_scores --part test
python -m task3.deep_experiment evaluate
python -m task3.deep_experiment refit
python -m task3.deep_experiment verify --input-root data
python -m task3.deep_compact --input-root data
python -m task3.deep_readout --routes drift sustain traces
python -m task3.deep_context
python -m task3.deep_privileged
python -m task3.deep_adapter
python -m task3.deep_views
python -m task3.deep_diagnostic
python -m task3.deep_oof
python -m unittest discover -s tests -p "test_*.py"
~~~

历史记录见 [V6](V6.md)、[V5](V5.md)、[V4](V4.md)、[V3](V3.md)、[V2](V2.md) 和 [V1 章程核对](V1.md#章程核对)。以[赛事页面](https://www.codabench.org/competitions/18457/#/pages-tab)最新说明为准。
