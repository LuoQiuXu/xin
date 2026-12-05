# DaSC 与 NTC-BCL v2.2 类别级离线归因报告

## 1. 数据核验

分析锁定提交 2a21e1594de649cfffcb0be183f002a16f0a9d25 中的六份文本归档。DaSC 逐类表有 100 行，两份 BCL 表各有 300 行。Seeds 42、43、44 各完整覆盖 0–99 类，Many、Medium、Few 分别为 35、35、30 类。固定 clean 和 observed TRAIN 总数均为 10,847。

300 组 seed–class 键的分组、计数恒等式和跨 seed 不变性均通过精确校验。逐行用诊断表的 v2.2 EMA 减去 v2.1 EMA，所得差值与门控表中的归档差值逐键完全一致。逐类重算值与两份报告的 40 项汇总交叉核验通过，最大显示差异为 0.005 pp，容许显示差为 0.02 pp。源文件哈希以 Git blob 原始字节为准，详见 [数据核验](data_validation.json) 和 [运行凭证](run_manifest.json)。

未打开原始官方 TEST 数据文件或图像，仅读取归档 TEST 指标表。 分析仅用 CPU，原始 truth 文件、模型和训练入口的访问数均为零。

## 2. 总体与分组差值

Δ 为 DaSC 减 BCL v2.2 EMA，单位为百分点。分组指标先在单个 seed 内按类取宏平均，再在三个 seed 上计算均值与样本标准差（ddof=1）。

| 范围 | 类数 | DaSC % | BCL v2.2 % | Δ pp | Seed 42 Δ | Seed 43 Δ | Seed 44 Δ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Overall | 100 | 43.70 ± 0.36 | 42.22 ± 0.41 | +1.48 ± 0.05 | +1.44 | +1.47 | +1.54 |
| Many | 35 | 57.90 ± 0.75 | 54.89 ± 0.15 | +3.01 ± 0.85 | +3.77 | +2.09 | +3.17 |
| Medium | 35 | 46.96 ± 0.47 | 43.43 ± 0.69 | +3.53 ± 1.11 | +4.77 | +3.20 | +2.63 |
| Few | 30 | 23.34 ± 1.31 | 26.03 ± 2.12 | -2.69 ± 2.15 | -5.17 | -1.27 | -1.63 |

种子级两种方法的绝对准确率见 [分组表](group_summary.csv)。同一 seed 标签只用于描述性配对。两套方法的初始化、架构与训练过程独立。

## 3. 逐类胜负与方向稳定性

稳定胜出要求同一类别三个 seed 的差值都严格同号。下表右列统计 seed–class 比较，每个类最多贡献三次。逐类均值严格平局、逐 seed 平局和方向混合在明细表中可分别核对。

| 范围 | DaSC 稳定 / BCL 稳定 / 混合或含平局 | DaSC 胜 / BCL 胜 / 平局（seed–class） |
| --- | --- | --- |
| Overall | 36 / 20 / 44 | 172 / 120 / 8 |
| Many | 16 / 4 / 15 | 69 / 34 / 2 |
| Medium | 17 / 5 / 13 | 69 / 35 / 1 |
| Few | 3 / 11 / 16 | 34 / 51 / 5 |

- **DaSC 稳定胜出（36 类）** 0、1、2、3、6、7、8、9、10、13、16、19、22、27、29、34、36、37、43、44、45、46、47、48、49、53、54、55、59、60、62、64、69、73、95、96
- **BCL v2.2 稳定胜出（20 类）** 17、28、31、32、38、40、52、61、68、72、75、76、79、81、84、86、87、92、98、99
- **混合方向或含平局（44 类）** 4、5、11、12、14、15、18、20、21、23、24、25、26、30、33、35、39、41、42、50、51、56、57、58、63、65、66、67、70、71、74、77、78、80、82、83、85、88、89、90、91、93、94、97

排序两端为类 62（+37.00 pp）和类 52（-26.67 pp）。全部 100 类见 [逐类排名](classwise_summary.csv)，300 条对照见 [种子–类别明细](seed_class_paired_results.csv)。

![100 类的 DaSC 减 BCL v2.2 准确率差排序](plots/classwise_delta_rank.png)

## 4. 干净监督支撑与噪声流向

以下是事后 Oracle 类别级变量。保留率为正确保留数除以原始 clean 数，流入占比为错标流入数除以 observed 数，流出占比为错标流出数除以原始 clean 数，相对净计数变化为 observed 减 clean 后除以 clean 数。所有相关均以类为单位。

| 范围 | 变量 | n | Spearman ρ | Pearson r | NA 原因 |
| --- | --- | --- | --- | --- | --- |
| All_100 | clean_kept_count | 100 | +0.281 | +0.210 | — |
| All_100 | clean_retention_rate | 100 | -0.041 | -0.021 | — |
| All_100 | noise_inflow_fraction | 100 | -0.219 | -0.165 | — |
| All_100 | noise_outflow_fraction | 100 | +0.041 | +0.021 | — |
| All_100 | net_count_shift | 100 | -0.227 | -0.084 | — |
| Many_35 | clean_kept_count | 35 | +0.335 | +0.337 | — |
| Many_35 | clean_retention_rate | 35 | +0.032 | +0.096 | — |
| Many_35 | noise_inflow_fraction | 35 | -0.392 | -0.350 | — |
| Many_35 | noise_outflow_fraction | 35 | -0.032 | -0.096 | — |
| Many_35 | net_count_shift | 35 | -0.366 | -0.267 | — |
| Medium_35 | clean_kept_count | 35 | +0.021 | +0.069 | — |
| Medium_35 | clean_retention_rate | 35 | -0.008 | +0.053 | — |
| Medium_35 | noise_inflow_fraction | 35 | +0.075 | +0.107 | — |
| Medium_35 | noise_outflow_fraction | 35 | +0.008 | -0.053 | — |
| Medium_35 | net_count_shift | 35 | +0.107 | +0.151 | — |
| Few_30 | clean_kept_count | 30 | -0.202 | -0.285 | — |
| Few_30 | clean_retention_rate | 30 | -0.325 | -0.352 | — |
| Few_30 | noise_inflow_fraction | 30 | +0.413 | +0.433 | — |
| Few_30 | noise_outflow_fraction | 30 | +0.325 | +0.352 | — |
| Few_30 | net_count_shift | 30 | +0.387 | +0.359 | — |

绝对干净支撑与原始长尾频次共变。All 的支撑数与保留率 ρ 分别为 +0.281 和 -0.041、Many 的支撑数与保留率 ρ 分别为 +0.335 和 +0.032、Medium 的支撑数与保留率 ρ 分别为 +0.021 和 -0.008、Few 的支撑数与保留率 ρ 分别为 -0.202 和 -0.325。此处应同时查看组内系数。保留率与流出占比互补，两列镜像关联共享同一计数信息。

### Few 的固定支撑分层

档位只由正确保留数量决定。每档中每类等权，分档用于描述，统计完整见 [Few 支撑分层](few_support_strata.csv)。

| 正确保留数 | N | Class ID | 平均保留数 | DaSC % | BCL v2.2 % | Δ pp | Seed 42 Δ | Seed 43 Δ | Seed 44 Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <=2 | 5 | 72,91,96,97,99 | 1.20 | 10.87 | 10.53 | +0.33 | -3.60 | +4.20 | +0.40 |
| 3–5 | 13 | 74,79,80,81,85,87,89,90,92,93,94,95,98 | 4.38 | 16.41 | 19.05 | -2.64 | -4.23 | -3.62 | -0.08 |
| >=6 | 12 | 70,71,73,75,76,77,78,82,83,84,86,88 | 8.42 | 36.06 | 40.06 | -4.00 | -6.83 | -1.00 | -4.17 |

![Few 类干净保留数与准确率差](plots/few_delta_vs_clean_kept.png)

### Few 的噪声流向案例

高流入与高流出各取相应比例最高的五类。低支撑标签膨胀包括所有保留数 ≤2 且 observed > clean 的类。高支撑保留在保留数 ≥6 的类中取保留率最高的五类。并列按 class ID 排列。同一类可命中多个条件，案例选取只用计数和比例。完整比率见 [Few 案例表](few_noise_flow_cases.csv)。

| 类 | 案例类型 | Clean | 保留 | 流入 | 流出 | Observed | DaSC % | BCL v2.2 % | Δ pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 72 | HIGH_INFLOW、HIGH_OUTFLOW、LOW_SUPPORT_OBS_RAISED | 17 | 2 | 45 | 15 | 47 | 8.33 | 15.00 | -6.67 |
| 73 | HIGH_OUTFLOW | 16 | 6 | 36 | 10 | 42 | 40.33 | 33.67 | +6.67 |
| 74 | HIGH_OUTFLOW | 15 | 4 | 54 | 11 | 58 | 12.00 | 10.67 | +1.33 |
| 78 | HIGH_SUPPORT_RETAINED | 13 | 10 | 23 | 3 | 33 | 18.67 | 19.00 | -0.33 |
| 82 | HIGH_SUPPORT_RETAINED | 11 | 10 | 35 | 1 | 45 | 64.33 | 69.33 | -5.00 |
| 83 | HIGH_SUPPORT_RETAINED | 10 | 10 | 27 | 0 | 37 | 18.67 | 18.33 | +0.33 |
| 84 | HIGH_SUPPORT_RETAINED | 10 | 8 | 50 | 2 | 58 | 13.33 | 20.33 | -7.00 |
| 85 | HIGH_INFLOW | 9 | 5 | 94 | 4 | 99 | 11.67 | 6.67 | +5.00 |
| 86 | HIGH_SUPPORT_RETAINED | 9 | 8 | 13 | 1 | 21 | 43.00 | 56.00 | -13.00 |
| 91 | HIGH_INFLOW、HIGH_OUTFLOW、LOW_SUPPORT_OBS_RAISED | 7 | 0 | 53 | 7 | 53 | 8.33 | 6.00 | +2.33 |
| 96 | HIGH_INFLOW、HIGH_OUTFLOW、LOW_SUPPORT_OBS_RAISED | 5 | 0 | 37 | 5 | 37 | 27.67 | 14.33 | +13.33 |
| 97 | HIGH_INFLOW、LOW_SUPPORT_OBS_RAISED | 5 | 2 | 47 | 3 | 49 | 7.33 | 6.67 | +0.67 |
| 99 | LOW_SUPPORT_OBS_RAISED | 5 | 2 | 27 | 3 | 29 | 2.67 | 10.67 | -8.00 |

![Few 类噪声流入和流出占比与准确率差](plots/few_delta_vs_noise_flow.png)

## 5. 有限门控背景

先对每个类别的门控字段取三 seed 均值，再计算 Spearman ρ。v2.2−v2.1 是 BCL EMA 的内部版本差值，跨系统差仍为 DaSC−v2.2。其余四项来自归档的第 160 轮观测标签分组统计，包括一致性、160 到 180 轮稳定性、平均 β 和 anchor support。 [既有门控字段背景](../NTC_BCL_V22_PAIRED_3SEED_20261202/V22_GATE_FAILURE_ATTRIBUTION_REPORT.md)

| 范围 | 变量 | n | 完整 n | Spearman ρ | NA 原因 |
| --- | --- | --- | --- | --- | --- |
| All_100 | v22_minus_v21_test_ema | 100 | 100 | -0.459 | — |
| All_100 | ep160_obs_agree | 100 | 100 | -0.047 | — |
| All_100 | ep160_obs_stable_160_180 | 100 | 100 | -0.094 | — |
| All_100 | ep160_obs_mean_beta | 100 | 100 | +0.049 | — |
| All_100 | anchor_support_ep160 | 100 | 100 | +0.183 | — |
| Few_30 | v22_minus_v21_test_ema | 30 | 30 | -0.535 | — |
| Few_30 | ep160_obs_agree | 30 | 30 | -0.486 | — |
| Few_30 | ep160_obs_stable_160_180 | 30 | 30 | -0.160 | — |
| Few_30 | ep160_obs_mean_beta | 30 | 30 | +0.495 | — |
| Few_30 | anchor_support_ep160 | 30 | 30 | -0.154 | — |

按每类三 seed 平均值判断两条差值的正负。正的内部差值表示 v2.2 相比 v2.1 改善。

| 范围 | BCL 优且内部改善 | BCL 优且内部未改善 | DaSC 优且 BCL 内部改善 | 其他或混合 |
| --- | --- | --- | --- | --- |
| Overall | 27 | 13 | 18 | 42 |
| Many | 10 | 3 | 10 | 12 |
| Medium | 8 | 2 | 6 | 19 |
| Few | 9 | 8 | 2 | 11 |

Few 中有 12/30 类出现 BCL 内部改善。在 BCL 平均高于 DaSC 的 Few 类中，改善比例为 9/17 (52.9%)。其余 Few 类的改善比例为 3/13 (23.1%)。BCL 相对占优的 Few 类更常出现内部改善。两条差值都含有 v2.2，且符号相反，因此相关系数还含有共享项的数学关联。交叉分类只描述共同出现的结果。完整 class ID 见 [门控背景表](gate_context_summary.csv)。

## 6. 结论与局限

**直接对照。** DaSC−BCL v2.2 的 Overall、Many、Medium、Few 宏平均差分别为 +1.48、+3.01、+3.53、-2.69 pp。Few 中 DaSC 和 BCL 分别稳定胜出 3 和 11 类。分组差异应与三个 seed 的方向以及完整逐类胜负一起解读。

**事后关联。** Few 的干净保留数、保留率、噪声流入占比与差值的 Spearman ρ 分别为 -0.202、-0.325、+0.413。对绝对支撑与保留率给出不同方向的范围，以及系数接近零的范围，当前数据不支持将相应变量解释为稳定的跨系统差异来源。这些 clean-label audit 导出的事后计数在训练时不可用。

**比较边界。** DaSC 使用两套 PreAct ResNet-18，共 100 Epoch，BCL v2.2 使用不同的结构与训练协议，此处取其 EMA Teacher。这是两种完整方案在三个同标签 seed 上的系统级对照，独立重复的尺度为三个 seed。逐类相关和分层用于解释观察到的差异，现有证据不足以判断任何门控或 DaSC 模块的因果贡献，也无法预估合并两种方法后的收益。 [DaSC 对齐说明](../G2_EXTERNAL_VALIDATION_20261204/DASC_PAPER_ALIGNMENT_IMPLEMENTATION_REPORT.md) · [BCL 确认报告](../NTC_BCL_V22_PAIRED_3SEED_20261202/NTC_BCL_V22_3SEED_CONFIRMATION_REPORT.md)
