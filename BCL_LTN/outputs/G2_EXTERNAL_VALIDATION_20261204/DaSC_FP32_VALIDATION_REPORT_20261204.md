# DaSC 固定数据 FP32 预检查与双网络 Smoke 验收

2026-12-04（Asia/Shanghai）

- **代码与 CPU 验证通过。** 18 个 Python 文件编译通过，14 项辅助单测、5 项真实 Dataset 集成测试、2 项 clean-label 隔离测试通过。
- **GPU Smoke 通过。** Seed 42、43、44 依次执行。每个种子的两个官方 PreAct ResNet-18 各完成一次有效 SGD 更新。
- **正式训练未启动。** DaSC 三个正式种子完成数为 0/3，正式 epoch 为 0，官方 TEST 打开次数为 0。无正式评估指标。原始 BCL Phase A 与 CIFAR-10N-LT Phase C 的协议与状态保留，依各自门禁推进。

执行分支 `research/ntc-bcl-dasc-paper-aligned-20261204`，源码基点 `ff7ffa3b2532ea559698c1f771da3be3a8b55563`。DaSC 上游固定提交 `1937cede167940b45d4468ebfb7ecc95a33f3843`。本轮在该分支的独立工作树执行。`BCL_AUDIT/`、冻结 G2/V23 模块、历史结果、数据和 checkpoint 没有本轮改动。 [固定 DaSC 源码](https://github.com/JaesoonBaik1213/DaSC/commit/1937cede167940b45d4468ebfb7ecc95a33f3843)

## A–D 编译、测试和数据隔离

| 阶段 | 结果 | 证据 |
| --- | --- | --- |
| A 静态编译 | PASS 18 文件 | 解释器 `D:/app/minicondaaa/envs/xiaoju/python.exe`，`py_compile` |
| B 辅助单测 | PASS 14 | MIDL 正样本目标与梯度、GMM 索引、异常输入、FP32、100 epoch 边界、分组宏平均、TEST 防护 |
| C 固定数据集成 | PASS 5 | 真实数据模式 `warmup/eval_train/labeled/unlabeled/single` 的返回字段数为 5/5/5/3/3 |
| D Clean Label 隔离 | PASS 2 | Dataset 标签与观测标签对齐。访问审计及临时路径的负向测试通过。 |

TEST 门禁用独立的临时 pickle 验证了 seal 前拒绝、seal 后恰好打开一次、再次请求拒绝。真实数据集成、DaCC 和 Smoke 的证据来自 CPython 文件打开和目录扫描拦截。所有真实操作的 `truth_access_attempts`、`test_access_denied`、`test_open_count` 均为 0。`truth_directory_opened` 从实测审计事件派生。固定 DataLoader 使用 `num_workers=0`。

锁定索引的 10,847 个源位置全部唯一。真实 warmup batch 为 128，符合官方 loader 的两倍配置。真实半监督 labeled 和 unlabeled batch 各为 64。被标记的 GMM 样本与其图片、观测标签、概率按同一局部位置取值。Many / Medium / Few 为互斥的 35 / 35 / 30 类，覆盖全部 100 类。观测类别样本数范围为 14 到 445。TRAIN clean 标签仅用于核对固定类频和确定报告分组。

| 锁定输入 | SHA256 |
| --- | --- |
| 固定 IF=100 TRAIN 索引 | `be73a9441289dbadec4190c8c30a1bfc551434f17b33f6dc0ceea7fb77340ac7` |
| CIFAR-100N 观测标签 | `a19cd32002d581a832ca314e2b7d0561a9e7e71cc8c6cad68141c81e45cb7d5c` |
| CIFAR-100 TRAIN | `735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b` |
| CIFAR-100 meta | `a5d4786345c961390f865e93b434dbd5c6904ce880667e0cb888c97d449f28b9` |

第一次编译的 Windows 缓存路径过长。重试用短临时文件名，最终源码重新编译通过。第一次 pytest 收集时发现 vendored 数据模块导入了未安装且未被调用的 `requests`。移除该导入后完整运行 B–D。两次首次失败的原始日志均保留。

## E 真实 DaCC/GMM 预检查

Seed 42、43、44 各运行两个独立初始化的官方模型。用诊断 epoch 0 对应尚未训练的权重。六次 `prototypical_eval_train` 各覆盖 10,847 个唯一位置，得到 10,847 项概率和有限的 `[100,128]` prototype。每个观测类均满足两分量 GMM 的样本要求。原始分数范围非零，归一化及概率范围检查通过。选择位置和完整概率掩码严格一致。该阶段的 optimizer 更新数为 0，正式流程仍从 30 个 warmup epoch 之后启动 DaCC。

| Seed | GMM 来源 | 已选 | 未选 | 归一化前分数范围 | GMM 概率范围 | 选中数为零的类别 |
| ---: | --- | ---: | ---: | --- | --- | ---: |
| 42 | net1 | 5080 | 5767 | -0.01000172 到 -0.00999849 | 0.000 到 1.000 | 0 |
| 42 | net2 | 5340 | 5507 | -0.01000067 到 -0.00999928 | 1.031e-29 到 1.000 | 0 |
| 43 | net1 | 5511 | 5336 | -0.01000302 到 -0.00999632 | 0.000 到 1.000 | 0 |
| 43 | net2 | 5217 | 5630 | -0.01000261 到 -0.00999808 | 0.000 到 1.000 | 0 |
| 44 | net1 | 5023 | 5824 | -0.01000153 到 -0.00999895 | 1.401e-45 到 1.000 | 0 |
| 44 | net2 | 5597 | 5250 | -0.01000647 到 -0.00999174 | 0.000 到 1.000 | 0 |

## F 真实 GPU Smoke

每个 seed 运行一次官方双网络 co-training 方向。两个网络使用对方的真实选样结果，并分别使用官方投影层从 128 个真实 TRAIN 弱增强视图生成诊断队列。两次 `train()` 均执行完整的伪标签、MixMatch、Balanced Softmax、SBCL 和非空队列 MIDL 路径。每网络的 128 条 MIDL 查询均以第 0 列为正样本标签，64 条低置信查询实际参与 MIDL。128 条高置信视图实际参与 SBCL。每队列由 128 项更新至 256 项。检测到的损失和梯度均有限。

| Seed | 网络 | 实际更新 | 变更参数张量 | 有限梯度张量 | 总损失 | 原始 SBCL | 原始 MIDL | SBCL / MIDL 活跃数 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | net1 | 1 | 72 | 72 | 12.957512 | 5.385868 | 4.391047 | 128 / 64 |
| 42 | net2 | 1 | 72 | 72 | 12.997108 | 5.115660 | 4.340230 | 128 / 64 |
| 43 | net1 | 1 | 72 | 72 | 13.041402 | 5.458800 | 4.352203 | 128 / 64 |
| 43 | net2 | 1 | 72 | 72 | 13.145544 | 5.562621 | 4.581215 | 128 / 64 |
| 44 | net1 | 1 | 72 | 72 | 12.822408 | 5.204743 | 4.637722 | 128 / 64 |
| 44 | net2 | 1 | 72 | 72 | 13.473828 | 5.905774 | 4.416188 | 128 / 64 |

运行时设备为 `cuda:0`、NVIDIA GeForce RTX 5070 Laptop GPU。Python 3.12.12，PyTorch `2.14.1+cu132`，torchvision `0.29.1+cu132`，CUDA `13.2`。两网络参数、六个图像视图和损失均核验为 `torch.float32`。运行时 autocast 关闭，无 GradScaler。CUDA matmul TF32 与 cuDNN TF32 均为 false，矩阵乘精度为 `highest`。

| Seed | DaCC 进程计时（s） | Smoke 进程计时（s） | Smoke 峰值 allocated（GiB） | Smoke 峰值 reserved（GiB） |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 27.77 | 2.51 | 2.594 | 2.951 |
| 43 | 27.30 | 2.33 | 2.594 | 2.951 |
| 44 | 27.28 | 2.21 | 2.594 | 2.951 |

Smoke 验证的范围是固定初始权重上的一批真实双网络更新。正式训练后期的数值稳定性和泛化指标仍需正式运行。

## 改动与协议影响

| 文件 | 修改原因及影响 |
| --- | --- |
| `BCL_LTN/CODEX_DASC_PAPER_ALIGNMENT_20261204.txt` | 保存补充门禁、顺序和可复算命令。正式命令需匹配对应 seed 的 Smoke 凭证。|
| `BCL_LTN/third_party/DaSC/experiment/train_cifar_ssl.py` | 将初始化留在入口。增加独立预检查与 Smoke、匹配凭证校验、真实更新和显存统计、显式最终 TEST 阶段和独立输出。将旧 DataLoader `.next()` 改为 Python 迭代接口，耗尽时才重新取迭代器，保留原本的遍历意图。固定单进程路径跳过未使用的 Gloo 初始化。以 `max_batches=1` 调用真实 `train()` 仅发生在 Smoke。|
| `BCL_LTN/third_party/DaSC/dasc_validation.py` | FP32、GMM、损失、梯度和凭证的运行时检查。GMM 的两分量模型、配置、温度和阈值沿用固定实现。|
| `BCL_LTN/third_party/DaSC/datas/fixed_cifar100n.py` | 路径及文件打开审计、全长概率核查、隔离 TEST、真实单次打开计数。固定图像、标签和数据增强沿用既有实现。|
| `BCL_LTN/third_party/DaSC/datas/data_utils.py` | 仅移除已无调用的 `requests` 与 `AUCMeter` 导入，解决当前环境的过时依赖。|
| `BCL_LTN/third_party/DaSC/settings/configs.py` | 新增 preflight、smoke、凭证参数。|
| `BCL_LTN/tests/test_dasc_paper_alignment.py`、`BCL_LTN/tests/test_dasc_fixed_cifar100n.py` | 增加运行时门禁、真实 DataLoader、标签隔离和临时 TEST 测试。|

分支已有的 MIDL 正样本列修正与 GMM 样本对应修正均已复核，仍是相对上游计算的两项论文对齐修正。本轮新增运行时检验和兼容性处理。模型、损失公式、GMM 参数、阈值、RandAugment、SGD 参数、数据及 100 epoch 的预算均沿用冻结协议。正式输出目录拒绝覆盖。若后续正式运行成功，最终阶段将记录实际 epoch 和 optimizer updates、一次 TEST 文件打开及 SHA256、逐类准确率与分组宏平均。

## 复现与 SHA256 凭证

使用任务书第 6 节的锁定 `$Common`，以及第 9 节的 A–F 命令。CPU 使用 `CUDA_VISIBLE_DEVICES=-1`，真实集成测试从 `DASC_DATA_ROOT`、`DASC_INDICES_FILE` 和 `DASC_STAGE1_ROOT` 读取原项目路径。所有 E 完成后才按 42、43、44 顺序进入 F，每组传入同种子的 `preflight_receipt.json`。使用新的未占用输出目录。

本地凭证根目录为 `C:/Users/xiaoju/.codex/worktrees/ntc-bcl-g2-external-validation/xin/BCL_LTN/outputs/G2_EXTERNAL_VALIDATION_20261204`，控制台日志在 `DaSC_validation_20261204_01/`。下面的 SHA256 在本轮结束时复算。实验数组和完整日志保留本地。

| 关键凭证 | SHA256 |
| --- | --- |
| `DaSC_preflight_seed42_20261204_01/preflight_receipt.json` | `37c88ca808b1d4ea2ebbf8e8655c9a77662e01589086dd44d80ae73b8264ddc5` |
| `DaSC_preflight_seed42_20261204_01/data_identity.json` | `8d5d520d6353317c2d5a49e32611fe33652d096a7cee4433c2a162776d4dceed` |
| `DaSC_preflight_seed42_20261204_01/gmm_selection.npz` | `55d414be83c0c860eda94eb088383af87644422e2595746c815868bc00a3ff38` |
| `DaSC_smoke_seed42_20261204_01/smoke_receipt.json` | `70ba77589d4a8190fb7d5a257ecdbaa711007de0ab626a7782fd3f6ab0695ee9` |
| `DaSC_smoke_seed42_20261204_01/data_identity.json` | `8d5d520d6353317c2d5a49e32611fe33652d096a7cee4433c2a162776d4dceed` |
| `DaSC_preflight_seed43_20261204_01/preflight_receipt.json` | `b27434a86ddc2ce03656a7de41ca476e43d77b06f3e631cd71641693b4bd77c2` |
| `DaSC_preflight_seed43_20261204_01/data_identity.json` | `8d5d520d6353317c2d5a49e32611fe33652d096a7cee4433c2a162776d4dceed` |
| `DaSC_preflight_seed43_20261204_01/gmm_selection.npz` | `867fb7a155d6852b3ca9ab3adf3604f7e6d899ceacbf48db183100bfe3829222` |
| `DaSC_smoke_seed43_20261204_01/smoke_receipt.json` | `5957a4c97a24e84b5744cb256825bac4a0cf8afd364d48e89d72327b305b0f56` |
| `DaSC_smoke_seed43_20261204_01/data_identity.json` | `8d5d520d6353317c2d5a49e32611fe33652d096a7cee4433c2a162776d4dceed` |
| `DaSC_preflight_seed44_20261204_01/preflight_receipt.json` | `3733388b0e9a6ab6d8649c5a806fb9b2fa5a5d684c1198d7fce8e7f828320696` |
| `DaSC_preflight_seed44_20261204_01/data_identity.json` | `8d5d520d6353317c2d5a49e32611fe33652d096a7cee4433c2a162776d4dceed` |
| `DaSC_preflight_seed44_20261204_01/gmm_selection.npz` | `181f88633a34c41565ce76470543bb106567e868ea605657a5c2035dca60aec3` |
| `DaSC_smoke_seed44_20261204_01/smoke_receipt.json` | `ccca262f3dc4769084fa9ba8e5c9616f8a28504ce518a8978f409d66da60b530` |
| `DaSC_smoke_seed44_20261204_01/data_identity.json` | `8d5d520d6353317c2d5a49e32611fe33652d096a7cee4433c2a162776d4dceed` |

| 执行日志 | SHA256 |
| --- | --- |
| `A_static_compile.log` | `72343b53fc9198ae202f9557d2da60884d84b80a31c20111c4180f2fd80f6f80` |
| `A_static_compile_final_code.log` | `89075ad148c74cc8b40fd0410eea12cd39f70de04a4d5035efe4b4bdaf1a25b4` |
| `A_static_compile_retry.log` | `89075ad148c74cc8b40fd0410eea12cd39f70de04a4d5035efe4b4bdaf1a25b4` |
| `B_helper_unit_tests.log` | `70f82664eb9c631ac5faa9a7880705e6b97fc0bfa7224d8337728a8f4cc8445c` |
| `B_helper_unit_tests_retry.log` | `fb9a7dade5acd801224aaa4e94500777280b892113f98420fc5e839de2207290` |
| `C_fixed_data_integration.log` | `c42704677be7e881f8a54a84bde6510ff8f34a54756ab131246a09d0938c0e6a` |
| `D_clean_label_isolation.log` | `308b92702fadd12bae91a255306ab0fe8e82f649c570a5fc6fcbed6f985107b3` |
| `E_preflight_seed_42.log` | `b595fe414a9787dc290dfc29ae145c204ce9e4b21837efdd486f9aa7d003b38a` |
| `E_preflight_seed_43.log` | `d0e0b1c8c5b288796ce028b34539eb3ae7e4c6f581d35271f0a9e08a60137f93` |
| `E_preflight_seed_44.log` | `fcc023d11f691e1c40db85a5a5e48fcd63b39eda81ef9f49604eed9a289653b7` |
| `F_smoke_seed_42.log` | `7f15d4bbe1df0bf0546ed35b1a82c7efaae6d240f517f1a615a8c0d82c949304` |
| `F_smoke_seed_43.log` | `45f7fed75ad3d5072cf3d19685e0600ee3da5b6074d61fb2713ac76883d17970` |
| `F_smoke_seed_44.log` | `6c525e84ef36c7974dfd1996a60bbd59727493eb2f89da31596f262d3ef16a7b` |

此次执行的 DaSC 源码指纹聚合 SHA256 为 `f7e7f5a247d2a371771964cb3b2bbff61ab0467950f99534b0b9956d802579e2`。各文件按 Windows 执行工作区实际字节计算，Git 可按仓库设置规范化换行。六份 GPU 凭证中的源码指纹均与本轮最终源码复算值一致。

| 执行源文件 | SHA256 |
| --- | --- |
| `experiment/train_cifar_ssl.py` | `e8d410405e69be38e90de5764ab6cc83f565b31ad734d72488203d6ff0078126` |
| `datas/data_utils.py` | `e1dcc10e4a82558afa35143e0728b5150527a1e130cd1ca9273f0ec41aa9a7ef` |
| `datas/fixed_cifar100n.py` | `861efd0bf369ea2cf2ecb6d8e73300c21e497694894d319c9678b687043fb1c3` |
| `dasc_validation.py` | `6d238a45eccf3ce3750be8e0b723eed4255fd874b1deb807e5bd134240734023` |
| `dasc_paper_alignment.py` | `7b5918a3f49b667ef48950caea6a5151abe3957a8e355aedd5dda2a8149f542c` |
| `models/PreResNet.py` | `001e5437709b02494da28dcaf05077b412119b65ed3811659f74535e06d963a4` |
| `randaugment.py` | `2967037c36690142bb413bbb319ba0ab84d11071755ca40a5a21a644253e026e` |
| `settings/configs.py` | `2b1b471da64b97b3881f9504a06bc7ca464a715aea9d7cd122f58c2d35dd5989` |
| `settings/config.json` | `5ffbe29eea205f8076c4b2250819b57e8eb0573fc2b49ace805ebcb2c467427d` |
| `validates/validation.py` | `2535eecc01d2efd4618ad24ae002e69e1944247458234c00e370484df6bbda7b` |
| `utils/util.py` | `516eb34fd343f572e7604a3d225e30af5d4adbe7a29d2752c2fe438e6d2d4ce8` |
| `UPSTREAM_SOURCE_MANIFEST.json` | `33b1dbd529cbe0f5774954e6700c2ce29ba2b747b70d3b6c3586b55d68bdab33` |
| `LICENSE` | `d9bb9e471abd6df2d8c0e63bbdbe3a6e70512dcf9ac8e08445b9aee186b19f1f` |

| Seed | net1 初始状态 SHA256 | net2 初始状态 SHA256 |
| ---: | --- | --- |
| 42 | `8774473dfbc8f186bd2297cd4ff9ab7aad843eb0cd1d96a4d08f471872571256` | `d35b9cbac998903a36a1e79358180095c4caf3a43b89f5ca445a108527f1b703` |
| 43 | `9d256f034fa33935401407e4e5b755bd2730dbae4beff1b09a81adccd99bb0bf` | `5455dbb85fa30b5c9521c76f44893f640580c8d092baa4af1d6c68206c3862df` |
| 44 | `fc5c40426c2bf4b51a877690a4cd8a4632479a9714a0252bbba215d63cfd391d` | `dbee44854ad64d6095eb306c400580379f975de5dbc2a5d915f0368bea2625e7` |
