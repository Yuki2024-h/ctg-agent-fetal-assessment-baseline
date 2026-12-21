# Task 3 单窗胎心率风险分类

**[V9 minute](V9.md) 单窗 AUROC 为 0.85263，相对官方公开权重本地重放提高 1.84%。** 相对提升 5% 需要 0.87910，提升 15% 需要 0.96282。两项目标均未达到。这里的数字来自公开训练数据上的开发实验，不能当作 Codabench 隐藏集成绩。

**V9 只发布源码和汇总指标。** `minute` 和 `marginal` 需要[先在本地训练](V9.md#运行与复核)。下方 V9 推理和复核命令均假定已备好对应权重。现有默认入口 `chase` 及 `tangent` 可照常使用。

输入为一条 20 分钟、4 Hz、4,800 点的 FHR。程序在本地调用公开网络，无须等待 Task 1、Task 2 的新模型。推理不读取 UC、相邻窗口、记录编号、记录顺序或标签作为特征。Task 4 保留上游流程。仅供竞赛研究。

[V8 重叠窗口研究与复现说明](V8.md)记录了规则核查和对照实验。使用额外 10 分钟的双窗研究模型得到 0.87983。相对单窗官方重放提高 5.09%，相对同样使用两窗的官方分数加权对照提高 0.80%。主办方尚未明确允许跨记录推理，比赛入口仅接收单窗。

## 选用模型

| 5,260 条留出窗口 | AUROC | AP | F1 | 归一化 MCC | 漏判 | 误报 | 前 2,605 条命中 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 官方公开权重 | 0.83723 | 0.86167 | 0.74702 | 0.76186 | 830 | 442 | 2,015 |
| [V6 chase（默认）](results/chase.json) | 0.84830 | 0.87524 | 0.76656 | 0.76519 | 677 | 560 | 2,041 |
| [V6 pooled](results/pool.json) | 0.84859 | 0.87541 | 0.76909 | 0.76678 | 663 | 565 | 2,042 |
| [V7 deep](results/deep.json) | 0.84870 | 0.87550 | 0.76917 | 0.76677 | 662 | 566 | 2,044 |
| [V7 future（探索）](results/future.json) | 0.84902 | 0.87432 | 0.77072 | 0.76149 | 602 | 651 | 2,043 |
| [V7 joint（探索）](results/joint.json) | 0.84923 | 0.87446 | 0.76692 | 0.75808 | 617 | 654 | 2,040 |
| [V7 gate（探索）](results/gate.json) | 0.85064 | 0.87699 | 0.76969 | 0.76605 | 651 | 580 | 2,045 |
| [V8 horizon](horizon8.py) | 0.84992 | 0.87633 | 0.77118 | 0.76693 | 642 | 584 | 2,045 |
| [V8 transition](sequence8.py) | 0.85079 | 0.87711 | 0.77015 | 0.76642 | 649 | 580 | 2,046 |
| [V8 tangent](tangent8.py) | 0.85130 | 0.87738 | 0.77110 | 0.76694 | 643 | 583 | 2,047 |
| [V9 marginal](marginal9.py) | 0.85180 | 0.87748 | 0.77362 | 0.76898 | 632 | 583 | 2,056 |
| [V9 minute](minute9.py) | **0.85263** | **0.87833** | **0.77407** | **0.77084** | 642 | 564 | **2,059** |

| 2,656 条低变异窗口 | AUROC | AP | F1 | 归一化 MCC | 漏判 | 误报 | 前 546 条命中 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 官方公开权重 | 0.73275 | 0.59855 | 0.44882 | 0.66431 | 557 | 143 | 337 |
| V6 chase | 0.74756 | 0.61664 | 0.50465 | 0.67532 | 489 | 204 | 347 |
| V6 pooled | 0.74831 | 0.61673 | 0.51173 | 0.67882 | 482 | 205 | 352 |
| V7 deep | 0.74825 | 0.61675 | 0.51067 | 0.67826 | 483 | 205 | 353 |
| V7 future | 0.75223 | 0.61809 | **0.53557** | 0.68235 | 443 | 249 | 353 |
| V7 joint | 0.75226 | 0.61964 | 0.52575 | 0.67748 | 454 | 246 | 353 |
| V7 gate | 0.75215 | 0.62239 | 0.51445 | 0.67864 | 477 | 212 | 353 |
| V8 horizon | 0.75084 | 0.61955 | 0.51753 | 0.67960 | 473 | 215 | 352 |
| V8 transition | 0.75253 | 0.62267 | 0.51481 | 0.67906 | 477 | 211 | 351 |
| V8 tangent | 0.75332 | 0.62450 | 0.51690 | 0.68018 | 475 | 211 | 356 |
| V9 marginal | 0.75457 | 0.62692 | 0.52867 | 0.68670 | 464 | 210 | 360 |
| V9 minute | **0.75457** | **0.62819** | 0.52780 | **0.68759** | 467 | 204 | **366** |

- **优先在新数据验证 [minute](results/transfer9.json)**。相对官方，前窗 AUROC 从 0.80558 提高到 0.82563。相同预警条数下，整体多命中 44 条，低变异组多命中 29 条。与 V8 相比，整体增量为 0.00133，前窗增量为 0.00214。校准组整体分数低于 V8，保留 chase 为默认模型。详见 [V9 训练与复核](V9.md)。
- **V8 [tangent](results/context8.json)**。同样的预警条数下，整体比官方多命中 32 条，低变异组多命中 19 条。与 gate 相比，整体多命中 2 条，AUROC 高 0.00066。V8 使用固定的 0.5 阈值与 +0.20 logit 偏移，三个候选均在查看过的同一留出集上比较，保留 chase 为默认模型。
- **V7 的 [gate](deep_gate.py)**。相比官方重放，在同样的 2,605 次预警下多命中 30 条，低变异组同样的 546 次预警下多命中 16 条。相比上一版最佳点估计 pooled，整体 AUROC 增加 0.00205。相对官方，AUROC 绝对差值为 +0.01341，按重叠组配对重抽的 95% 区间为 [0.00907, 0.01771]。相对 deep 的差值为 +0.00195，区间为 [0.00085, 0.00318]。该模型在多轮查看开发结果后设计，尚未通过独立集验证。
- **希望减少模型依赖时可验证 `joint`**。这个单模型用一组线性系数读取三个预训练网络的局部特征。新增权重约 86 KB，需另备公开网络。它在查看各分支留出成绩后选出。与官方相比，整体 AUROC 差值为 +0.01200，按重叠组配对重抽 500 次的 95% 区间为 [0.00753, 0.01706]。低变异 F1 相对提升 17.14%，少漏判 103 条，也多误报 103 条。全体窗口归一化 MCC 低于官方。
- **预先规定的选型流程选中 `deep`**。它在校准集五折分组交叉验证的 20 种组合中按整体 AUROC 入选。相比 V6 pooled，整体 AUROC 只增加 0.00011，差值区间为 [−0.00028, 0.00048]，小于预定发布门槛 0.0005。相较 deep，joint 的差值区间也跨零。保留 `chase` 为默认模型。
- **关注低变异组召回时可验证 [future](../checkpoints/task3_future.pt)**。该模型只在训练时用后窗教师指导前窗。推理时单独输入任意一窗。低变异组比官方少漏判 114 条，多误报 106 条，F1 相对提高 19.33%。其整体 AUROC 比 joint 低 0.00022。
- F1 按正类计算，归一化 MCC 为 (MCC + 1) / 2。AP 是非插值平均精确率。固定条数取组内风险排名，截点同分按比例分摊。V7 沿用 V6 的 +0.20 logit 偏移和 0.5 阈值。偏移不改变 AUROC。

## 评估边界

共 26,294 条训练窗口。用整窗和半窗波形指纹确定 13,147 对重叠窗口。每对共享 10 分钟，训练清单中同对标签一致。种子 18457 按组切分为 18,404 条拟合、2,630 条校准和 5,260 条留出。留出组中 2,708 条阳性。低变异指有效 FHR 标准差不超过拟合集的中位数 7.5268755 bpm，留出组中这一子集有 842 条阳性。

这份留出集在多轮研发中重复使用。缺少可靠患者编号，无法证实患者完全隔离。公开预训练网络可能见过评估波形。区间仅反映当前预测在组间重抽时的波动，不含反复选型或重训的不确定性。全量权重在全部训练窗口上重训自研分支，不能用上述数字表示全量模型的独立表现。

另以种子 77731 按重叠组做[全数据五折复核](deep_oof.py)，每次只重训 joint 的读出层。这项复核不包含后续开发的 gate 和 future。五折中每一折都高于同折官方重放。合并折外预测的整体 AUROC 从 0.84307 提高到 0.85474（+1.38%），低变异组从 0.73801 提高到 0.75301。低变异 F1 从 0.44409 提高到 0.53802（+21.15%），多命中 586 条，多误报 512 条。该复核在选定模型后进行，仍使用同一批来源。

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

[补充实验](results/deep_followups.json)保留成功和失败的对照。训练阶段比较了不同标签权重和筛选策略，所有校准和留出指标保留对应集合的全部窗口。

- [核蒸馏](deep_privileged.py)按训练组计算留一教师分数，九种学生设置中校准 AUROC 最高 0.85585。加入[双窗联合损失](deep_context.py)后，校准 AUROC 从 0.85888 下滑到 0.85846 或更低。
- 保留更细时间分段、分钟极值和时间趋势的三种读出最高为 0.85582。[推理增强](deep_views.py)中时间抖动、偏移和增益均未超过原始信号。
- [低秩微调](deep_adapter.py)在原生与重建分类器的融合层各加入秩 8 的增量矩阵。两组随机种子下取平均分数，校准 AUROC 为 0.85113，冻结层对照为 0.85153。
- [训练窗口筛选与单向蒸馏](deep_robust.py)在拟合集内五折预测，生成同对两窗的折外置信度。筛掉对已知类别置信度低于 0.22 的 1,120 条拟合窗口后，校准 AUROC 从 0.85889 降至 0.85744。共比较 12 种策略，最好的 future 对前窗使用 60% 原标签和 40% 后窗教师概率，后窗保留原标签。校准 AUROC 达到 0.85952，反向指导仅 0.85201。该对照在查看 joint 的结果后进行。
- [窗外信息诊断](deep_diagnostic.py)仅用于研究。joint 前窗 AUROC 为 0.82048，后窗为 0.87416。单独训练一个可看两个窗口的模型，三个版本在 2,630 对记录上的 AUROC 为 0.87621～0.87852。它们实际看到了 30 分钟，不能算作单窗成绩，也无法据此断言单窗的理论上限。预测入口不使用双窗推理。

## 为什么改用动态权重

用 [固定融合检查](deep_bound.py) 考察 joint、future、deep、chase、pooled 和官方重放的 6,910,816 个正负样本对。前五个模型在其中 854,010 对上一致把负类排得更高。加入官方重放后，枚举 6 个非负权重的 720 种大小顺序。给定顺序后，融合分差可写成各前缀分差的非负线性组合，系数为相邻权重之差，最后一个系数为最小权重。若某对样本所有前缀分差都严格为负，任何符合该顺序的非零权重向量都会排错这一对。

取全部顺序中不可避免的最少错序数，得到概率加权、logit 加权和名次加权各自的 AUROC 上界 0.87830、0.87805 和 0.87770。这些数字只约束同一组冻结分数、同一留出集和全局固定的非负权重。它们不能代表实际可达到的成绩，也不能限制其他模型。

[gate](deep_gate.py) 让 6 个权重随单窗信号变化。校准集按重叠组分五折，对三种已有融合器重新拟合折外分数，另三路使用固定评估模型。用采样相位、变异度、平均风险和模型分歧等 8 个输入拟合 softmax 权重。推理时共享编码结果，一次处理单条 FHR 即可。为防止混用版本，gate 校验同目录下 deep、joint、future 三个依赖文件的 SHA-256。全量与评估模型分别加载对应版本。

## 独立运行

按[主办方仓库](https://github.com/wenlizeng/ctg-agent-fetal-assessment-baseline)说明获取授权波形及真实权重，确认 Git LFS 指针已经替换。在仓库根目录运行。将清单路径替换为对应赛段清单。

~~~bash
python -m ctg_baseline.run task3 --task3-model minute --device cpu --input-root data --manifest data/task3/manifests/train.csv --output-root output_minute
python -m ctg_baseline.run task3 --task3-model tangent --device cpu --input-root data --manifest data/task3/manifests/train.csv --output-root output_tangent
python -m ctg_baseline.run task3 --task3-model gate --device cpu --input-root data --manifest data/task3/manifests/train.csv --output-root output_gate
python -m ctg_baseline.run task3 --task3-model joint --device cpu --input-root data --manifest data/task3/manifests/train.csv --output-root output_joint
python -m ctg_baseline.run task3 --task3-model future --device cpu --input-root data --manifest data/task3/manifests/train.csv --output-root output_future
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
python -m task3.audit9 --input-root data
python -m task3.deep_experiment verify --published --input-root data
python -m task3.deep_compact --published --input-root data
python -m task3.deep_compact --future --published --input-root data
python -m task3.deep_compact --gate --published --input-root data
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
python -m task3.deep_robust
python -m task3.deep_robust --future
python -m task3.deep_robust --future --full
python -m task3.deep_compact --future --input-root data
python -m task3.deep_context
python -m task3.deep_privileged
python -m task3.deep_adapter
python -m task3.deep_views
python -m task3.deep_diagnostic
python -m task3.deep_oof
python -m task3.deep_bound
python -m task3.deep_gate
python -m unittest discover -s tests -p "test_*.py"
~~~

固定融合检查使用本地复现的各路评分和三份逐条重放结果。gate 按仓库内的依赖版本打包，若要替换成不同训练得到的基础权重，需要同步重训并更新对应的评估报告和文件摘要。

历史记录见 [V6](V6.md)、[V5](V5.md)、[V4](V4.md)、[V3](V3.md)、[V2](V2.md) 和 [V1 章程核对](V1.md#章程核对)。以[赛事页面](https://www.codabench.org/competitions/18457/#/pages-tab)最新说明为准。
