# G2 外部验证启动阻塞报告

2026-12-04（Asia/Shanghai）

**执行状态 `BLOCKED_BEFORE_FORMAL`**

固定的 DaSC 源码与论文式 (9) 的 MIDL 正样本目标存在可复现的冲突。当前任务只允许数据适配、环境兼容和最终评估等改动，并要求保留 DaSC 的训练更新。改写 MIDL 标签会改变这些更新。任务书第 7 节把 DaSC 双网络 Smoke 列为任何正式 GPU 运行的前置条件。因此 Phase A、B、C 的正式运行均未启动。

## 代码审核证据

### MIDL 正样本标签索引

1. 论文第 8–9 页式 (7)–(9) 定义每条查询的正样本为同一图像的另一个增强视图，记忆队列中的 key 只进入分母。第 10–11 页表 1 给出 MIDL 温度 0.5。[ECCV 2024 正文](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/02177.pdf#page=8)
2. 作者固定提交把每条查询的正样本分数写入第 0 列，随后拼接队列分数。紧接着却以行号作为交叉熵类别目标。对于行号大于零且被低置信度掩码保留的查询，该目标选择的是队列里的负样本列。[DaSC 训练代码第 314–346 行](https://github.com/JaesoonBaik1213/DaSC/blob/1937cede167940b45d4468ebfb7ecc95a33f3843/experiment/train_cifar_ssl.py#L314-L346)
3. 下表给出真实 PyTorch 运算的无数据复核。使用上游第 327–331 行的运算、3 条查询、3 个队列 key 和温度 0.5。两个版本共享同一 logits，仅比较目标列。对正样本 logit 的正梯度表示梯度下降会压低该 logit。该对照没有运行数据集、模型训练或优化器更新。

| 查询行 | 固定源码目标列 | 式 (9) 目标列 | 固定源码 loss | 式 (9) loss | 固定源码正样本 logit 梯度 | 式 (9) 梯度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0.2538561 | 0.2538561 | −0.4483931 | −0.4483931 |
| 1 | 1 | 0 | 2.2538562 | 0.2538561 | +1.5516069 | −0.4483931 |
| 2 | 2 | 0 | 2.2538562 | 0.2538561 | +1.5516069 | −0.4483931 |

最小复算代码使用原始 logit 为求导变量。

```python
import torch
from torch.nn import functional as F

q = torch.eye(3)
positive = torch.einsum("nc,nc->n", [q, q]).unsqueeze(-1)
negative = torch.einsum("nc,kc->nk", [q, -q])
logits = torch.cat([positive, negative], dim=1).requires_grad_()
source_targets = torch.arange(len(logits))
equation_targets = torch.zeros_like(source_targets)
for targets in (source_targets, equation_targets):
    loss = F.cross_entropy(logits / 0.5, targets, reduction="none")
    print(targets.tolist(), loss.tolist())
    print(torch.autograd.grad(loss.sum(), logits)[0][:, 0].tolist())
```

### GMM 置信度的样本关联

第二处静态问题发生在半监督数据路径。上游 GMM 返回按完整 TRAIN 子集位置排列的概率。labeled Dataset 按 `select_index` 筛选图像和观测标签，却按子集局部位置读取未筛选的概率。该概率作为 `w_x`，实际参与标签细化和后续训练。举例取概率 `[0.15, 0.82, 0.30, 0.93]` 并按 0.5 筛选，原位置 `[1, 3]` 应对应 `[0.82, 0.93]`，上游索引路径给出 `[0.15, 0.82]`。这项证据定位到代码索引，没有测量它对任一实训指标的影响。 [GMM 返回及选择](https://github.com/JaesoonBaik1213/DaSC/blob/1937cede167940b45d4468ebfb7ecc95a33f3843/experiment/train_cifar_ssl.py#L634-L654) · [labeled Dataset](https://github.com/JaesoonBaik1213/DaSC/blob/1937cede167940b45d4468ebfb7ecc95a33f3843/datas/data_utils.py#L202-L303) · [`w_x` 用途](https://github.com/JaesoonBaik1213/DaSC/blob/1937cede167940b45d4468ebfb7ecc95a33f3843/experiment/train_cifar_ssl.py#L223-L253)

### 其他需要在执行前明确的配置

- 原始脚本以 `range(args.num_epochs+1)` 运行。默认参数 100 包含 0 至 100，共 101 次 epoch 循环。任务书要求 100 个完整 epoch。[默认参数](https://github.com/JaesoonBaik1213/DaSC/blob/1937cede167940b45d4468ebfb7ecc95a33f3843/settings/configs.py#L62-L68) · [epoch 循环](https://github.com/JaesoonBaik1213/DaSC/blob/1937cede167940b45d4468ebfb7ecc95a33f3843/experiment/train_cifar_ssl.py#L1120-L1135)
- 原始 DataLoader 的 warmup 使用两倍配置 batch，半监督两路各用配置 batch。若配置值是 64，warmup 的真实 loader batch 是 128，半监督 labeled/unlabeled 各为 64。本轮保留这一区别，未选择换算口径。[官方 DataLoader](https://github.com/JaesoonBaik1213/DaSC/blob/1937cede167940b45d4468ebfb7ecc95a33f3843/datas/data_utils.py#L647-L671)
- 原始脚本提前构建 TEST loader，并在每轮完成后评估。任务书已授权把它迁移到末轮一次。源码的最终总体准确率和逐类准确率均可采用两个网络、两套分类头的四路 logits 相加。此次未实际执行评估。[提前构建](https://github.com/JaesoonBaik1213/DaSC/blob/1937cede167940b45d4468ebfb7ecc95a33f3843/experiment/train_cifar_ssl.py#L1088-L1104) · [逐轮 TEST](https://github.com/JaesoonBaik1213/DaSC/blob/1937cede167940b45d4468ebfb7ecc95a33f3843/experiment/train_cifar_ssl.py#L1164-L1171) · [评估聚合](https://github.com/JaesoonBaik1213/DaSC/blob/1937cede167940b45d4468ebfb7ecc95a33f3843/experiment/train_cifar_ssl.py#L418-L468)

## 已验证的本地数据和配对初始状态

| 锁定输入 | 复算 SHA256 | 状态 |
| --- | --- | --- |
| IF=100 TRAIN 索引 | `be73a9441289dbadec4190c8c30a1bfc551434f17b33f6dc0ceea7fb77340ac7` | 匹配 |
| CIFAR-100N 观测标签 | `a19cd32002d581a832ca314e2b7d0561a9e7e71cc8c6cad68141c81e45cb7d5c` | 匹配 |
| CIFAR-100 TRAIN pickle | `735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b` | 匹配 |
| CIFAR-100 meta | `a5d4786345c961390f865e93b434dbd5c6904ce880667e0cb888c97d449f28b9` | 匹配 |

10,847 个索引全部唯一。TRAIN clean 类别计数与固定 IF=100 规则匹配，观测计数与 regime manifest 匹配。共有 3,902 个样本的观测标签与 clean 标签不同，噪声率 35.973080%。固定 Many / Medium / Few 包含 35 / 35 / 30 个类。

从现有 `BCLCIFARModel` 构造器在 CPU 上重新生成初始 state dict，三个哈希均等于任务书锁定值。没有加载历史初始化或训练 checkpoint。

| Seed | 初始 model-state SHA256 |
| --- | --- |
| 42 | `11c52fe9e2b082b0c36ef025f19ae2d963dbc19c456e0d5aa17aac14fffdf440` |
| 43 | `e0331cf2eb7aefbe71f69258d252995f4fab6d880e63c95b841c56a6d47546c6` |
| 44 | `5571242b5af0162a235f65e0a28bb7a415173a72ea3963cc2cd2df1c5a95164f` |

## 实际执行状态

| 阶段 | 本轮状态 |
| --- | --- |
| Phase A | 锁定数据和初始化审核通过。Seed 43/44 的参数化实现、回归测试、GPU Smoke 和正式训练未进入。历史 seed 42 未重跑。 |
| Phase A2 | 仅核对已有指标。缺少 Original BCL seed 43/44，未形成三种子配对比较。 |
| Phase B | 固定提交和论文一致性审核失败。未改写 DaSC、未启动双网络 Smoke 或正式训练。 |
| Phase C | 未进入 CIFAR-10N 标签下载、数据准备、单元测试、Smoke 或正式训练。 |

本轮正式训练 0 次，新 optimizer updates 0 次，官方 TEST 打开 0 次。已有 pytest 套件未执行。本报告展示的单项 CPU 数值对照已运行。环境为 Python `D:\app\minicondaaa\envs\xiaoju\python.exe`、PyTorch 2.14.1+cu132、torchvision 0.29.1+cu132、CUDA 13.2、RTX 5070 Laptop GPU。

## 已保存历史结果核对

下表只抄录历史 Student 结果。各分组按历史保存的宏平均准确率展示，单位为百分比。没有新增 TEST 指标。

| 已有结果 | Overall | Many | Medium | Few |
| --- | ---: | ---: | ---: | ---: |
| Original BCL 42 | 39.73 | 50.23 | 41.14 | 25.83 |
| G2 42 | 42.50 | 54.34 | 43.14 | 27.93 |
| G2 43 | 42.15 | 54.71 | 43.51 | 25.90 |
| G2 44 | 41.79 | 54.86 | 43.40 | 24.67 |

以上四份指标文件按表顺序的 SHA256 如下。

- `782bf390f00ed82a756f3364de1c0997f08ca848491c07ce175f5ba0a256c634`
- `d56cb884eaace1832d8f642bbcfea9364a9a5020358ea2cb4472d80c8828c925`
- `d1014c2b0bb34058002463665958ff7cfa41ae2899ea801f9dd1600295a299b9`
- `b834740532bfd3c1d899719f5807955cd3412a64d46d29913dda9a33000cc516`

历史 Original BCL 42 记录了一次最终评估，评估阶段内部做了两次 TEST pickle 文件打开。历史 G2 三组各记录一次 TEST 打开。以上均为旧凭证的记载。本轮未重新打开这些 TEST 文件。

## 版本和 SHA256

- 当前任务分支 `research/ntc-bcl-g2-external-validation-20261204`，审计基点 `a4ba71c9f011174b0919744b84e278f7a7296bcd`，任务书指定父提交 `0bed1bfbdf3092b755a87d4d2160fff274452709`。工作区中的其他暂存、修改和历史目录不属于此次报告。
- 本轮没有更改 `BCL_AUDIT/`、冻结的 G2 模块和历史结果。
- DaSC 上游提交 `1937cede167940b45d4468ebfb7ecc95a33f3843`。以下 SHA256 按 GitHub 返回的原始 blob 字节计算。[固定源码提交](https://github.com/JaesoonBaik1213/DaSC/commit/1937cede167940b45d4468ebfb7ecc95a33f3843)

| 审计源文件 | SHA256 |
| --- | --- |
| 本地任务书 | `e7856df10c9deda76d51b5b735c4e6acb1e3cf702d0fb4b0317f0de8fb67f9fd` |
| 本地 `BCL_LTN/train_noisy_bcl.py` | `dcc84755f12c36b51b0468fa172c09c5b833ef5e138f1634ae3c4cf0634ee859` |
| 本地冻结 `BCL_LTN/train_ntc_bcl_v2.py` | `fd920a57d734a73e5d1fb44f083f2799fb433637106d9c37ddcb45e95008a2cb` |
| DaSC `experiment/train_cifar_ssl.py` | `e9bbcd959745b5026428864df2c425c78cf367b85368c09b1b80396093d6db9a` |
| DaSC `datas/data_utils.py` | `0d92536a0f294c12472c9afdbd1951ab6799e758844beb74e642d5d032e70617` |
| DaSC `settings/configs.py` | `d77b7403a49ada279358623da6a3b7b2c78c17510a20e21f9032a2970ec26398` |
| DaSC `models/PreResNet.py` | `001e5437709b02494da28dcaf05077b412119b65ed3811659f74535e06d963a4` |
| DaSC `validates/validation.py` | `2031e831d5f66c90c017dc14e489a7ca0437162c7e2f43e9c1a864809688672d` |
| DaSC `LICENSE` | `1026e154c750894345eee911e4dd172100cfb386a4c33f15164755ae3b20f1cb` |

恢复执行前需确认 DaSC 以固定提交原样为基准，还是授权对 MIDL 正样本列与 GMM 概率关联进行有明确差异说明的最小修正。这两种口径会产生不同的训练更新。
