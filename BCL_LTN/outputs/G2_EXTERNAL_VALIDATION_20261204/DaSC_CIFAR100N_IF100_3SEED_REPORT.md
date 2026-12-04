# DaSC CIFAR-100N-LT IF=100 三种子正式复现报告

**DaSC final-epoch, test-once, paper-aligned corrected reproduction**

执行时间为 2026-12-04 至 2026-12-05，时区 Asia/Shanghai。Seed 42、43、44 均完成并通过验收。三组串行完成 300 个 epoch、63,996 次实际 SGD 更新，训练进程累计 10 小时 38 分 13 秒。每一次更新对应的训练损失记录均有限。

## 末轮 TEST 结果

每个类别先单独计算准确率。Overall 对 100 个类别取宏平均，Many、Medium、Few 分别对预先锁定的 35、35、30 个类取宏平均。下表单位为 %，标准差为样本标准差，分母为 n−1。

| Seed | Overall | Many | Medium | Few |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 43.95 | 58.49 | 47.40 | 22.97 |
| 43 | 43.87 | 57.06 | 47.03 | 24.80 |
| 44 | 43.29 | 58.14 | 46.46 | 22.27 |
| **均值 ± 样本标准差** | 43.70 ± 0.36 | 57.90 ± 0.75 | 46.96 ± 0.47 | 23.34 ± 1.31 |

论文补充材料表 2 报告 CIFAR-100N 人工噪声、失衡比 0.01 条件下的 DaSC 参考准确率为 44.59%。本报告三种子结果使用固定的 G2 TRAIN 子集和末轮单次 TEST。作者发布的训练入口逐轮调用 TEST 并记录最佳值，评价口径存在差异。 [ECCV 补充材料表 2](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/02177-supp.pdf) · [固定上游训练入口](https://github.com/JaesoonBaik1213/DaSC/blob/1937cede167940b45d4468ebfb7ecc95a33f3843/experiment/train_cifar_ssl.py#L1120-L1174)

## 正式执行与数值证据

| Seed | 完整 epoch | Net 1 实际更新 | Net 2 实际更新 | 损失记录条数 | 总损失范围 | GPU 峰值 allocated / reserved（GiB） | 已记录进程耗时 |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 42 | 100 | 10,648 | 10,640 | 21,288 | 1.905871–15.574670 | 2.690 / 3.201 | 3 小时 29 分 29 秒 |
| 43 | 100 | 10,679 | 10,649 | 21,328 | 1.897381–15.041478 | 2.691 / 3.203 | 3 小时 34 分 17 秒 |
| 44 | 100 | 10,688 | 10,692 | 21,380 | 1.868771–16.555639 | 2.691 / 3.203 | 3 小时 34 分 27 秒 |

每组执行 30 个 warmup epoch、总计 100 个 epoch。批量配置 64，官方 warmup loader 使用 128，半监督 labeled / unlabeled loader 各用 64。两个 PreAct ResNet-18 独立初始化。SGD 学习率 0.02、动量 0.9、weight decay 0.0001。锁定命令未启用 LR decay。DaCC 与两分量 GMM 沿用验收配置。SBCL 权重 0.5、温度 0.1，MIDL 权重 0.3、温度 0.5、队列 1,024 项，置信阈值 0.9，DaCC 温度缩放 0.1。

| Seed | 本地开始 | 本地退出 | 封存训练时 TEST 打开次数 | 最终 TEST 打开次数 | `truth/` 访问尝试 | TEST 拒绝计数 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 42 | 2026-12-04 18:41:45 | 2026-12-04 22:11:14 | 0 | 1 | 0 | 0 |
| 43 | 2026-12-04 22:12:35 | 2026-12-05 01:46:52 | 0 | 1 | 0 | 0 |
| 44 | 2026-12-05 01:47:25 | 2026-12-05 05:21:52 | 0 | 1 | 0 | 0 |

每个后续种子都在前一进程退出且验收凭证通过后才启动。TEST 运行时汇总的是末轮两个网络、两套分类头的四路 logits。未使用 TEST 选模或调整参数。冻结入口产生两份 warmup 权重，正式末轮模型在内存中完成评估。三组 initial state 各自对应本 seed 的 Smoke 凭证。

### 运行环境与冻结范围

任务分支为 `research/ntc-bcl-dasc-paper-aligned-20261204`，三组运行源码提交均为 `134f6e2c530d415e4b2cdf5a5f798d7ee444b4f2`。固定上游为 `1937cede167940b45d4468ebfb7ecc95a33f3843`。本轮核心源码、配置和数据保持冻结。代码验收阶段原有的 MIDL 正样本第 0 列修正与 GMM 概率按选中位置对齐修正仍然有效。此前的 MIDL/GMM 回归测试、真实 Dataset 集成测试和三组双网络 GPU Smoke 已通过。 [冻结代码与预验收报告](https://github.com/LuoQiuXu/xin/blob/134f6e2c530d415e4b2cdf5a5f798d7ee444b4f2/BCL_LTN/outputs/G2_EXTERNAL_VALIDATION_20261204/DaSC_FP32_VALIDATION_REPORT_20261204.md)

- Python 3.12.12，解释器 `D:/app/minicondaaa/envs/xiaoju/python.exe`。
- PyTorch `2.14.1+cu132`，torchvision `0.29.1+cu132`，CUDA `13.2`，NVIDIA GeForce RTX 5070 Laptop GPU（`cuda:0`）。
- FP32，autocast 关闭，未使用 GradScaler。CUDA matmul 与 cuDNN 的 TF32 均关闭，FP32 matmul 精度为 `highest`。
- 本地观测器在冻结入口已有检查点读取每批 loss，并记录 PyTorch allocator 峰值。每个网络的有限 loss 记录条数与 SGD post-step 计数一致。运行参数、训练张量、梯度和优化器未被观测器修改。

## 数据与 SHA256 证据

固定 TRAIN 数据为 CIFAR-100-LT IF=100 的 10,847 个唯一位置，训练标签为该位置对应的官方 CIFAR-100N 人工噪声标签。既有数据审核记录 3,902 个不一致标签，噪声率 35.9731%。正式数据加载记录中 clean TRAIN 标签用于固定类频核验与报告分组。每组两份数据访问凭证均核实训练期间官方 TEST 打开 0 次，`truth/` 访问 0 次。

| 锁定对象 | SHA256 |
| --- | --- |
| TRAIN pickle | `735e79b04f092ca3d2e6d07f368c0a7d70d48c48d28865950cc24454cf45129b` |
| meta | `a5d4786345c961390f865e93b434dbd5c6904ce880667e0cb888c97d449f28b9` |
| 固定 TRAIN 索引 | `be73a9441289dbadec4190c8c30a1bfc551434f17b33f6dc0ceea7fb77340ac7` |
| 固定观测标签 | `a19cd32002d581a832ca314e2b7d0561a9e7e71cc8c6cad68141c81e45cb7d5c` |
| 官方 TEST（3 个种子及冻结的 G2 证据一致） | `4b67687d9933c4db8f0831104447f15b93774f4f464bd0516f0f0f2ac83b7864` |
| 运行源码集合 | `f7e7f5a247d2a371771964cb3b2bbff61ab0467950f99534b0b9956d802579e2` |

| Seed | Net 1 初始状态 SHA256 | Net 2 初始状态 SHA256 | Smoke 凭证 SHA256 |
| ---: | --- | --- | --- |
| 42 | `8774473dfbc8f186bd2297cd4ff9ab7aad843eb0cd1d96a4d08f471872571256` | `d35b9cbac998903a36a1e79358180095c4caf3a43b89f5ca445a108527f1b703` | `70ba77589d4a8190fb7d5a257ecdbaa711007de0ab626a7782fd3f6ab0695ee9` |
| 43 | `9d256f034fa33935401407e4e5b755bd2730dbae4beff1b09a81adccd99bb0bf` | `5455dbb85fa30b5c9521c76f44893f640580c8d092baa4af1d6c68206c3862df` | `5957a4c97a24e84b5744cb256825bac4a0cf8afd364d48e89d72327b305b0f56` |
| 44 | `fc5c40426c2bf4b51a877690a4cd8a4632479a9714a0252bbba215d63cfd391d` | `dbee44854ad64d6095eb306c400580379f975de5dbc2a5d915f0368bea2625e7` | `ccca262f3dc4769084fa9ba8e5c9616f8a28504ce518a8978f409d66da60b530` |

| 执行源文件（相对 DaSC 目录） | SHA256 |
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

| Seed | Warmup 权重（本地保留） | SHA256 |
| ---: | --- | --- |
| 42 | `cifar100_0.0_human_0.4warm_net1.pt` | `cea7c1a2fa5718c7c19c96a1b48abb47c184667a89aec69e2fbd36b019ff3784` |
| 42 | `cifar100_0.0_human_0.4warm_net2.pt` | `f23222c38a8035ef9b66b82c0bd04a400cb3431ad61e4c853d11ab59453c86af` |
| 43 | `cifar100_0.0_human_0.4warm_net1.pt` | `f865ae7b3358443f335b931662313cebca8892761719cf6420753da1ac77222d` |
| 43 | `cifar100_0.0_human_0.4warm_net2.pt` | `f5874b054014ddc7890c9438bad243a51b0102157d137197c87c2d120c47aaf3` |
| 44 | `cifar100_0.0_human_0.4warm_net1.pt` | `ec23c445e2c4139f50a899c327ecfa94c7ab221b830d427f6612dfae7f9a6724` |
| 44 | `cifar100_0.0_human_0.4warm_net2.pt` | `70cf6fd6166d6a32f4ebd502519ecb3954543da4f03e51bc570e73df2f045ca5` |

## 本地结果与验收记录

结果根目录为 `C:/Users/xiaoju/.codex/worktrees/ntc-bcl-g2-external-validation/xin/BCL_LTN/outputs/G2_EXTERNAL_VALIDATION_20261204`。每组文件保存在 `DaSC_paper_aligned_seed42/`、`DaSC_paper_aligned_seed43/`、`DaSC_paper_aligned_seed44/`。控制台日志、退出记录、逐步观测器及最终验收脚本保存在 `DaSC_formal_execution_20261204_01/`。原始训练日志、数据和权重留在本地。

| Seed | 运行产物 | SHA256 |
| ---: | --- | --- |
| 42 | `DaSC_paper_aligned_seed42/training_completed.json` | `a1f9efbcbd59e4d676ab0ff368fa3f1dfba90655d5d0e8ac140e07b45edada08` |
| 42 | `DaSC_paper_aligned_seed42/final_test_metrics.json` | `2bc80676b1fa0a376b9f3966f326ede1bb61c1903dacc3e45b76d824c6ff7df1` |
| 42 | `DaSC_paper_aligned_seed42/data_identity.json` | `8d5d520d6353317c2d5a49e32611fe33652d096a7cee4433c2a162776d4dceed` |
| 42 | `DaSC_paper_aligned_seed42/environment.json` | `9e8e53eb2ee368a1313480c79e2f2077a2aa8d5ad482b7f883671bcd26e905db` |
| 42 | `DaSC_paper_aligned_seed42/run_config.json` | `6029d61e92fc6a9324ee3b2dc3604bde1dcb2db0256995546c76698cc6c3cb34` |
| 42 | `DaSC_paper_aligned_seed42/runtime_observation.json` | `507070f9f5e0237d40876126370b336f2323ff02c2cd91c848f1a4f6e666f7a6` |
| 42 | `DaSC_paper_aligned_seed42/runtime_loss_observation.jsonl` | `4e39e81e589e1ac5eb2e60eea3c0de7f16c9728d19b7dbf8e8789fbc1b1a2e35` |
| 42 | `DaSC_formal_execution_20261204_01/seed42_formal.log` | `e4336381a75be7dcc341a44d38996e21d54a7d5d7510ca84fea360bc3d29d267` |
| 42 | `DaSC_formal_execution_20261204_01/seed42_launch.json` | `67be5ed2d4aa30894deeaa0d123be4437d26ef057f261932a6a11551aa1ec4a6` |
| 42 | `DaSC_formal_execution_20261204_01/seed42_exit.json` | `eaf8fa03e0e52a277cdc77778e04a9e40fc525a10ff6245cde8c74a6361c41e2` |
| 43 | `DaSC_paper_aligned_seed43/training_completed.json` | `7b502804c86bbf2e772611708b04e3fd51cbae494b1ea24fd686f7f4a614a437` |
| 43 | `DaSC_paper_aligned_seed43/final_test_metrics.json` | `128f3311592071137d729ed8d966c361e6ca361603ac95afd4079382ad6d1a9c` |
| 43 | `DaSC_paper_aligned_seed43/data_identity.json` | `8d5d520d6353317c2d5a49e32611fe33652d096a7cee4433c2a162776d4dceed` |
| 43 | `DaSC_paper_aligned_seed43/environment.json` | `9e8e53eb2ee368a1313480c79e2f2077a2aa8d5ad482b7f883671bcd26e905db` |
| 43 | `DaSC_paper_aligned_seed43/run_config.json` | `11956c753a995d76e0990762fa476786ef84efde6d0a7c57f790f1a109671778` |
| 43 | `DaSC_paper_aligned_seed43/runtime_observation.json` | `04ff9142c41abf4e3ad82125ad7ad337fe4b4e9f830747e4216829d50a1a3cb4` |
| 43 | `DaSC_paper_aligned_seed43/runtime_loss_observation.jsonl` | `5e97d6308b946b5e2ff91f7040cf3b027bc9f9b263f1126ece58ac3829c5059b` |
| 43 | `DaSC_formal_execution_20261204_01/seed43_formal.log` | `638e1ee34fffa83b5a52530e36338ba90a5d4a7f7704a6cc4a72ce2a94e4650b` |
| 43 | `DaSC_formal_execution_20261204_01/seed43_launch.json` | `c486ff3f9b2dc0175dd4a1cd4169ed2c28c18c626c206ecde599f74c41173f6a` |
| 43 | `DaSC_formal_execution_20261204_01/seed43_exit.json` | `a03b0ffe15c0bdba4c82c17c32eca9b37810e6a7b677421a354eb9b18d4bc602` |
| 44 | `DaSC_paper_aligned_seed44/training_completed.json` | `59f335286fe98163194b79b10e6a0b2f6eed804cd5e6b02b90a9a9bc97b253ae` |
| 44 | `DaSC_paper_aligned_seed44/final_test_metrics.json` | `c1cf4f99317f9cb8bd01388880209841a93873e2d95eaacd49843d680cceade9` |
| 44 | `DaSC_paper_aligned_seed44/data_identity.json` | `8d5d520d6353317c2d5a49e32611fe33652d096a7cee4433c2a162776d4dceed` |
| 44 | `DaSC_paper_aligned_seed44/environment.json` | `9e8e53eb2ee368a1313480c79e2f2077a2aa8d5ad482b7f883671bcd26e905db` |
| 44 | `DaSC_paper_aligned_seed44/run_config.json` | `2afaf6dfc1001c3b43d6a5254549b51d01f171f613da3f02014c51d2e8700182` |
| 44 | `DaSC_paper_aligned_seed44/runtime_observation.json` | `de8d09f16703bffbcb30486b461c927533620bf1b48f824472567e45f4ab66f7` |
| 44 | `DaSC_paper_aligned_seed44/runtime_loss_observation.jsonl` | `b5aec17098ab8285fb1cf6ac190bfa1ba6a575cbbc4d5d715abd500087578cd5` |
| 44 | `DaSC_formal_execution_20261204_01/seed44_formal.log` | `f59e0d1b142b8b4a068d7dbf410ed43e1cc9021b1c6df1b10e817c2c3cd0a64b` |
| 44 | `DaSC_formal_execution_20261204_01/seed44_launch.json` | `c1044c24f33ce35f9a13e586e171c788ead40cd67d2dfb79d18b5abaa341a995` |
| 44 | `DaSC_formal_execution_20261204_01/seed44_exit.json` | `4cdaebd65ba0983a8c44c715376a99442d80047740ed8d0da486e85f998fdacd` |
| 42 | `DaSC_formal_execution_20261204_01/seed42_validated.json` | `e1626ac270860a94e7641fd734d6533000b8ba333be439a5f7bdd22c777ea9fd` |
| 43 | `DaSC_formal_execution_20261204_01/seed43_validated.json` | `0e59a45062019adf6b13d3d81047ffa1d44636b98c47b154df92f3b54d2f2752` |
| 44 | `DaSC_formal_execution_20261204_01/seed44_validated.json` | `4d52aa10acbaf5db81e868c548fe8c9ec6dd790065473d2262a78cc116147634` |

| 辅助验收文件（相对执行记录目录） | SHA256 |
| --- | --- |
| `sitecustomize.py` | `ad2b2cb9d70ae1ccb67072a53723d9579e9e2c300f5a5e92d397b0facf809455` |
| `verify_formal_run.py` | `8c06b86e231914f98fb550c9d4cd2179c8cd77ad19c394cd4a89b48660c66fd2` |
| `verify_formal_run_from_frozen_manifest.py` | `02f6bee04110903f33cf1028613978868a4e31b842f0fabd82d4210a65a726a1` |
| `seed42_validation.log` | `499274029d01eb2c80b3dd97fc8cb93c31e199dba91d4764e04fbaceae2c2594` |
| `seed42_validation_from_frozen_manifest.log` | `0e0508f29be8a75b634abc5d6cb2c6ccbed7787621fa1cf33bcc5dd78f967da0` |
| `seed43_validation.log` | `cba9970473c96d85c5b23e5c582d831a7c7727677ed87a4b8062f9c3f11ecd4c` |
| `seed44_validation.log` | `28b376cfc7ae6248793de710b2d6dd25d4dc74d87e9b5bb40900ea0d7591d57e` |
| `prelaunch_provenance.json` | `24fd52bb6d9ac14447b0881ad0cfbf84d4ccddbf6f09496638aed722e437367e` |

三个正式进程均以退出码 0 结束，没有训练或评估异常。Seed 42 的首次离线验收将参考 TEST 哈希误录为 62 个十六进制字符，原日志保留。改由核验器直接从两份冻结的 G2 指标文件读取一致的 64 字符 SHA256，并以该值重验三个种子。修正只涉及本地核验器，原训练结果完整保留，官方 TEST 没有因此重开。

## 逐类准确率

每个测试类包含 100 张图像。训练类别组由预定 clean LT 计数定义，观测训练列只用于描述各类人工噪声后的频次。准确率单位为 %。

| 类别 ID | 类别组 | 固定 clean TRAIN 数量 | 观测 TRAIN 标签数量 | Seed 42 | Seed 43 | Seed 44 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Many | 500 | 445 | 84.00 | 90.00 | 89.00 |
| 1 | Many | 477 | 339 | 76.00 | 71.00 | 67.00 |
| 2 | Many | 455 | 381 | 72.00 | 62.00 | 72.00 |
| 3 | Many | 434 | 353 | 46.00 | 54.00 | 42.00 |
| 4 | Many | 415 | 86 | 10.00 | 11.00 | 11.00 |
| 5 | Many | 396 | 329 | 78.00 | 75.00 | 69.00 |
| 6 | Many | 378 | 259 | 56.00 | 56.00 | 55.00 |
| 7 | Many | 361 | 272 | 59.00 | 56.00 | 55.00 |
| 8 | Many | 344 | 286 | 81.00 | 88.00 | 84.00 |
| 9 | Many | 328 | 334 | 80.00 | 83.00 | 83.00 |
| 10 | Many | 314 | 199 | 43.00 | 36.00 | 38.00 |
| 11 | Many | 299 | 267 | 57.00 | 58.00 | 43.00 |
| 12 | Many | 286 | 152 | 56.00 | 54.00 | 61.00 |
| 13 | Many | 273 | 180 | 52.00 | 48.00 | 57.00 |
| 14 | Many | 260 | 213 | 56.00 | 58.00 | 64.00 |
| 15 | Many | 248 | 203 | 61.00 | 58.00 | 66.00 |
| 16 | Many | 237 | 172 | 63.00 | 64.00 | 67.00 |
| 17 | Many | 226 | 188 | 73.00 | 76.00 | 78.00 |
| 18 | Many | 216 | 152 | 41.00 | 39.00 | 50.00 |
| 19 | Many | 206 | 174 | 60.00 | 55.00 | 57.00 |
| 20 | Many | 197 | 226 | 88.00 | 87.00 | 85.00 |
| 21 | Many | 188 | 181 | 68.00 | 69.00 | 73.00 |
| 22 | Many | 179 | 144 | 63.00 | 66.00 | 64.00 |
| 23 | Many | 171 | 149 | 76.00 | 78.00 | 83.00 |
| 24 | Many | 163 | 176 | 76.00 | 74.00 | 72.00 |
| 25 | Many | 156 | 121 | 48.00 | 43.00 | 43.00 |
| 26 | Many | 149 | 107 | 49.00 | 43.00 | 47.00 |
| 27 | Many | 142 | 101 | 47.00 | 43.00 | 31.00 |
| 28 | Many | 135 | 142 | 62.00 | 63.00 | 60.00 |
| 29 | Many | 129 | 86 | 59.00 | 54.00 | 57.00 |
| 30 | Many | 123 | 110 | 48.00 | 50.00 | 56.00 |
| 31 | Many | 118 | 120 | 50.00 | 43.00 | 41.00 |
| 32 | Many | 112 | 136 | 14.00 | 17.00 | 17.00 |
| 33 | Many | 107 | 117 | 54.00 | 35.00 | 52.00 |
| 34 | Many | 102 | 107 | 41.00 | 40.00 | 46.00 |
| 35 | Medium | 98 | 128 | 41.00 | 32.00 | 24.00 |
| 36 | Medium | 93 | 123 | 71.00 | 57.00 | 78.00 |
| 37 | Medium | 89 | 134 | 71.00 | 71.00 | 75.00 |
| 38 | Medium | 85 | 60 | 34.00 | 33.00 | 29.00 |
| 39 | Medium | 81 | 80 | 76.00 | 76.00 | 83.00 |
| 40 | Medium | 77 | 88 | 39.00 | 41.00 | 35.00 |
| 41 | Medium | 74 | 80 | 69.00 | 72.00 | 67.00 |
| 42 | Medium | 70 | 57 | 45.00 | 39.00 | 44.00 |
| 43 | Medium | 67 | 83 | 63.00 | 64.00 | 64.00 |
| 44 | Medium | 64 | 92 | 23.00 | 23.00 | 25.00 |
| 45 | Medium | 61 | 29 | 23.00 | 18.00 | 26.00 |
| 46 | Medium | 58 | 155 | 38.00 | 40.00 | 49.00 |
| 47 | Medium | 56 | 37 | 34.00 | 37.00 | 37.00 |
| 48 | Medium | 53 | 69 | 84.00 | 89.00 | 84.00 |
| 49 | Medium | 51 | 84 | 77.00 | 69.00 | 66.00 |
| 50 | Medium | 48 | 101 | 9.00 | 17.00 | 20.00 |
| 51 | Medium | 46 | 66 | 39.00 | 42.00 | 45.00 |
| 52 | Medium | 44 | 63 | 60.00 | 57.00 | 45.00 |
| 53 | Medium | 42 | 61 | 87.00 | 84.00 | 75.00 |
| 54 | Medium | 40 | 55 | 54.00 | 46.00 | 57.00 |
| 55 | Medium | 38 | 145 | 3.00 | 6.00 | 2.00 |
| 56 | Medium | 36 | 49 | 61.00 | 68.00 | 67.00 |
| 57 | Medium | 35 | 45 | 55.00 | 67.00 | 57.00 |
| 58 | Medium | 33 | 92 | 66.00 | 70.00 | 59.00 |
| 59 | Medium | 32 | 29 | 28.00 | 24.00 | 34.00 |
| 60 | Medium | 30 | 58 | 83.00 | 81.00 | 81.00 |
| 61 | Medium | 29 | 92 | 56.00 | 67.00 | 53.00 |
| 62 | Medium | 27 | 61 | 63.00 | 60.00 | 61.00 |
| 63 | Medium | 26 | 26 | 9.00 | 10.00 | 3.00 |
| 64 | Medium | 25 | 69 | 17.00 | 6.00 | 10.00 |
| 65 | Medium | 24 | 40 | 11.00 | 12.00 | 8.00 |
| 66 | Medium | 23 | 84 | 17.00 | 14.00 | 14.00 |
| 67 | Medium | 22 | 44 | 5.00 | 8.00 | 4.00 |
| 68 | Medium | 21 | 46 | 88.00 | 75.00 | 85.00 |
| 69 | Medium | 20 | 81 | 60.00 | 71.00 | 60.00 |
| 70 | Few | 19 | 36 | 29.00 | 33.00 | 35.00 |
| 71 | Few | 18 | 67 | 60.00 | 64.00 | 56.00 |
| 72 | Few | 17 | 47 | 7.00 | 10.00 | 8.00 |
| 73 | Few | 16 | 42 | 45.00 | 43.00 | 33.00 |
| 74 | Few | 15 | 58 | 14.00 | 15.00 | 7.00 |
| 75 | Few | 15 | 33 | 47.00 | 39.00 | 50.00 |
| 76 | Few | 14 | 37 | 51.00 | 72.00 | 52.00 |
| 77 | Few | 13 | 36 | 6.00 | 13.00 | 7.00 |
| 78 | Few | 13 | 33 | 23.00 | 20.00 | 13.00 |
| 79 | Few | 12 | 44 | 9.00 | 13.00 | 8.00 |
| 80 | Few | 12 | 49 | 3.00 | 2.00 | 8.00 |
| 81 | Few | 11 | 32 | 16.00 | 27.00 | 12.00 |
| 82 | Few | 11 | 45 | 68.00 | 74.00 | 51.00 |
| 83 | Few | 10 | 37 | 23.00 | 15.00 | 18.00 |
| 84 | Few | 10 | 58 | 18.00 | 11.00 | 11.00 |
| 85 | Few | 9 | 99 | 12.00 | 14.00 | 9.00 |
| 86 | Few | 9 | 21 | 46.00 | 40.00 | 43.00 |
| 87 | Few | 8 | 15 | 38.00 | 31.00 | 36.00 |
| 88 | Few | 8 | 28 | 20.00 | 32.00 | 37.00 |
| 89 | Few | 7 | 55 | 0.00 | 4.00 | 6.00 |
| 90 | Few | 7 | 20 | 28.00 | 25.00 | 32.00 |
| 91 | Few | 7 | 53 | 6.00 | 9.00 | 10.00 |
| 92 | Few | 6 | 17 | 3.00 | 4.00 | 3.00 |
| 93 | Few | 6 | 38 | 2.00 | 4.00 | 4.00 |
| 94 | Few | 6 | 14 | 57.00 | 70.00 | 72.00 |
| 95 | Few | 6 | 53 | 5.00 | 8.00 | 8.00 |
| 96 | Few | 5 | 37 | 33.00 | 32.00 | 18.00 |
| 97 | Few | 5 | 49 | 7.00 | 7.00 | 8.00 |
| 98 | Few | 5 | 52 | 12.00 | 9.00 | 10.00 |
| 99 | Few | 5 | 29 | 1.00 | 4.00 | 3.00 |
