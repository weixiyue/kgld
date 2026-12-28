# KGLD 论文修订与实验交接

**2026-12-28 · Phase 1 工程验收通过，Phase 2 已发布。仅执行当前阶段。** 基线代码 [63d530e](https://github.com/weixiyue/kgld/tree/63d530ef6b9cb0f49db01e3174880eda34e024f8)，该版本的[历史重构记录](https://github.com/weixiyue/kgld/blob/63d530ef6b9cb0f49db01e3174880eda34e024f8/docs/PROJECT_STATUS.md)可追溯。

目标是补足 2025–2026 年对比，分别检验无标签标量 HI 和冻结表征能否恢复健康状态。每阶段一次提交交接，性能高低不作为通过条件。

## 协作约定

- 用户让 Codex 执行当前阶段时，先读 [AGENTS.md](../AGENTS.md) 和本页。检查工作区，安全快进同步 main，记录起始 SHA，简报计划后按用户授权执行。保留本地未提交工作。遇到分叉或冲突不强推、不重置。
- Codex 在同一阶段自行完成实现、测试、实测与修复，不逐项等待验收。结束时更新本页末尾的交付记录，只提交相关变更，推送到 main，回复提交 SHA、结果与阻塞项。无权推送时明确说明。不要自行发布下一阶段。
- 用户告知已推送后，ChatGPT 比对起止 SHA，检查实现、测试、数值与产物来源，在本页记录验收结论、必要修复并发布下一阶段。缺少服务器证据的结论保留为未验证。仅重大协议错误或关键产物缺失阻止进入下一阶段。
- 沿用 [接入指南](ADDING_BASELINE.md) 和 [运行目录规范](EXPERIMENT_GUIDE.md)。不引入注册表、通用 Trainer、额外调度器或整套外部仓库。已有入口增量修改，模型专用逻辑就近放置。原始数据、缓存、权重、日志及完整 runs 留在服务器。公开仓库不提交机器绝对路径、凭据或原始数据。

## 阶段安排

| 阶段 | 交付与验收重点 | 状态 |
| --- | --- | --- |
| 1 | DS03 论文基线核验 + NeurIPS 2025 Frame Projections 真实训练与线性探测 | 已验收，探测稳定性待复核 |
| 2 | 同任务 HI 对比。优先 UIHAE，再选 Contrastive HI 或 DTC-VAE。核验原文、代码及监督条件，完成 DS03 训练、统一重评和探测复核 | 当前 |
| 3 | H-CDE 慢状态与 KGLD 交叉探测，视原文可得性加入 DCD-VAE。比较相同健康水平下的额外工况信息 | 待发布 |
| 4 | 固定 FiLM 比较双分支先验的四种组合，补工况不变对照、逐设备误差与关键模型多种子实验 | 待发布 |
| 5 | 核验电池代码来源、容量标定和 ID/OOD 划分后迁移核心方法。按证据决定 DS03 留一工况实验，汇总论文表图及限制 | 待发布 |

后续候选与依据：[UIHAE](https://doi.org/10.1016/j.measurement.2026.120571)、[Contrastive HI](https://doi.org/10.1109/TR.2024.3397394)、[H-CDE 源码](https://github.com/EPFL-IMOS/hcde/tree/b5cfa1e069bd824ad65fc0ad427dd0e828ebf936)、[DCD-VAE](https://doi.org/10.1016/j.ress.2024.110653)。H-CDE 原文采用 DS01 短航程，迁移 DS03 须报告改动。UIHAE 仅比较 HI 模块，缺少可靠细节时不凭摘要实现。当前 main 无电池入口，不据此推断服务器没有电池代码。

## Phase 1 验收结论

[交付提交 bc2a261](https://github.com/weixiyue/kgld/commit/bc2a26111e10d94e9698b4a2017ebc4d91f87baf) · [原任务与证据](https://github.com/weixiyue/kgld/blob/bc2a26111e10d94e9698b4a2017ebc4d91f87baf/docs/PROJECT_STATUS.md) · [逐机汇总](PHASE1_TEST_AGGREGATES.csv)

- 评审通过，允许进入 Phase 2。核对父提交 974ee24、12 个文件变更、训练仅取 train X/mask、上游 IsoAlign 损失和两阶段映射、重载与仅表征探测路径。8 个变更 Python 文件通过语法解析。服务器报告 97 项测试通过，评审端没有 PyTorch、原始数据及权重，未独立重跑训练或测试。
- 从 48 行重算 5 组 HI MAE/RMSE 和 3 组 OLS MAE/RMSE/R²，均与下方交付表六位小数一致。各组 U10–15 分别 66/59/93/77/76/67 条，共 438 条。三组探测目标矩一致。四个正式模型误差与 Table II、两项原始表征 R² 与 Table V 在稿件精度下一致。仅凭汇总无法核验逐 flight 键、原始权重哈希或四个轨迹指标。
- Frame Projections 只按 DS03 适配版报告。OLS 384 维、秩 142，test R² = −27.662947。复算 U10 与 U13 合计占测试平方误差 99.78%。两条异常预测及贡献来自服务器报告。保留完整 OLS，暂不据此判断表征优劣。
- 修稿时明确式 (12) 包含 8 维 W 摘要，区分分数仅依赖 X 与当前完整 forward 的实际调用。论文运行 200 轮选第 198 轮，初始化 seed 未知。X 采用各机全轨迹统计，只支持离线结果。另需核对 Table II 的 Prog 与代码 FC 分母差异，见下。

## Phase 2 执行范围

**一个批次完成 A–C，再交接一次。** 主目标为补入近期原生无监督 HI 方法。先确认来源，随后直接实现、实测和提交。不要重新训练 KGLD、旧基线或 Frame Projections，不改 Phase 1 产物、默认清单或历史指标实现。

### A. 同任务 HI 复现

1. 优先查 [UIHAE，Measurement 2026](https://doi.org/10.1016/j.measurement.2026.120571) 和 [Contrastive HI，IEEE TR 2025](https://arxiv.org/abs/2208.13288)。核实能合法取得的全文、作者代码或本地论文，列出版本与方法章节、公式或函数。每个可核实的方法完成一次正式训练，最多两个，目标至少一个近期 HI。UIHAE 只做 HI 模块。若第一篇信息不全，直接继续第二篇。两篇都无法核实时才用 [DTC-VAE](https://doi.org/10.1109/TMECH.2021.3098737) 做经典对照，近期对比保持未完成。缺来源继续 B、C，不用摘要猜结构，不提交论文原件。
2. 明确各方法的监督边界、输入、时间代理、健康参考集、损失、评分方向和原生标量提取规则。DS03 适配项与原文分开记录。只能用训练集构建特征学习目标或参考库，不用数值 HI/RUL、未来寿命或测试结果定方向、选模及调参。原方法若依赖额外标签或仅输出向量，单列说明，不伪造 HI。运行前固定 seed 42、训练预算和选模准则，按现有 DS03 离线协议及 516/147/438 划分运行。不扫参。
3. 按 [新增基线](ADDING_BASELINE.md) 接入，复用 dataset、模型构建、checkpoint、推理及 evaluate.py。每种方法仅按实际需要增加模型、独立 YAML 和训练入口。沿用现有模块和测试，不另建框架。记录 mask、变长处理与每个 (unit, cycle) 唯一输出。统一高分健康，dev 拟合一次全局 Min–Max，test 只变换，不裁剪、不平滑。先合成短测和重载，再用可用 GPU 正式训练。
4. 用独立修订清单或 runs 下的临时清单将四个原始论文来源与已完成的新 HI 合并，排除 test-kgld。通过 experiments.comparison.run_comparison 先 dry-run 再实跑到新目录。核对 summary.json 全部状态、参考键、非有限值、旧结果差异及 dev 缩放参数。保留每个新方法完整运行快照，README 给出训练和重评命令。

### B. 统一探测稳健性复核

- 复用 Phase 1 的三个 checkpoint，对 KGLD mu_d、Proposal-C Z、Frame Projections 同时保留原 OLS，并单列 Ridge 敏感性分析。复用 utils/linear_probe.py 与现有入口，默认行为不变，避免另建平行脚本。特征冻结、float64，只用 516 条 fit 拟合 StandardScaler 和带截距 Ridge，147 条 val 按 RMSE 从 alpha = [0.001, 0.01, 0.1, 1, 10, 100, 1000] 选择，平局取较大值。各模型独立选择，保留 fit 参数，不用 val 重拟合。记录验证曲线及最终选值后再汇总 test。该诊断使用参考标签，不进入无监督 HI 表。
- 报告三组 OLS/Ridge 的维数、秩、fit/val/test 指标，解释极端值。检查 U10 cycle 9、U13 cycle 54 的键、有效长度、mask、特征范围、标准化后范数和预测值。检查映射特征的近共线性、奇异值和系数范数。不得删除异常点、裁剪预测或按 test 改网格。若旧 checkpoint 不可用，报告缺项。
- 复核原及新增 HI 的 FC。对每台测试机按 cycle 排序，令 d = 首值 − 末值。代码 utils/metrics.py 用 mean(d)，稿件式 (18) 用 mean(abs(d))，分子均取末值总体标准差。报告每台 d、两种分母和结果，非正分母标注无效风险。仅做离线核对，不静默改公式、名称或旧结果。

### C. 可验收交付

- 测试包括关键损失/评分与独立公式对照、有限梯度、mask、重载等价、无标签训练、仅 fit 拟合及改变 test 标签不影响 alpha。运行 `python -m unittest discover -s tests -v`，记录通过、失败、跳过和环境。每个已完成的新模型须有真实 DS03 训练及重评证据。
- 在本页新增 Phase 2 交付记录，保留 Phase 1 结果。写清起始 SHA、来源、差异、指令、耗时、运行相对路径、seed、epoch、SHA-256、指标表、诊断和限制。提交一份小型 docs/PHASE2_TEST_AGGREGATES.csv，沿用第一阶段列，区分 scaled_hi、OLS、Ridge，补 alpha、每机首末 HI 等适用字段。保留足够精度复算各方法结果。不提交 runs 或绝对路径。
- 仅在当前范围完成后标为待验收。来源或真实实验不足则标部分完成并说明缺什么。提交并推送后停止，报告 SHA，不启动 Phase 3。

## Phase 2 交付记录

待执行。

## Phase 1 交付记录

**Phase 1 · 工程验收通过。** 从 GitHub `main` 快进至 `974ee24768bfe3483e8b8a81934dd965da6dd292` 后执行。旧模型重评 5/5、旧表征探测 2/2，均无跳过或失败。Frame Projections 完成一次 seed 42 正式 GPU 训练、独立重载与冻结探测。验收材料包括本节和 [逐设备测试汇总](PHASE1_TEST_AGGREGATES.csv)。

### A. 论文参照与来源

清单锁定的四个论文来源和第五个探索来源均有 `config.yaml`、`best.pt`、`history.csv`。下表的 seed 指实际训练 seed；各运行划分 seed 都是 42。各行共 663 dev、438 test flight，全部重评成功。

| 方法 | 运行路径 | 实际 seed | checkpoint epoch / 训练预算 | 输入 | checkpoint SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| KGLD | `runs/kgld` | 未记录 | 198 / 200 | flight X、W、u | `d99b057275fc1add41f5bbf11c2171d00948e4553432e7d1145829116d71faf0` |
| Proposal-C（Hybrid AE） | `runs/proposal_cnn_c` | 42 | 50 / 50 | flight X、W；Z 只用 X | `7b8d591420d713e2c6e2b39a15bc597b8d0aab31bc4abdd31ca6eb494c615c11` |
| Residual-A（AE） | `runs/residual_a_short_window` | 42 | 20 / 20 | X/W，50 步，stride 1 | `70062d8f35f9695ded755b6c8bf5b144c1b62fc7f36e1e5fed945c169149e8a1` |
| Residual-B（Regression） | `runs/residual_b_short_window` | 42 | 50 / 50 | W 预测 X，50 步，stride 1 | `53b67d2ae32b7e78ba716fb2e1443305e73e8175944059e9a1cbe92ea43e2747` |
| test-kgld（探索） | `runs/test_kgld` | 未记录 | 87 / 100 | flight X、W、u | `fdc8d63a87bcb36bfe5d5a084773a503c9961c119efaad499881a152a48abc0e` |

- 论文 KGLD 的历史快照设 200 轮、patience 100，现行默认分别为 100 和 30。历史日志完成 200 轮，第 198 轮的验证重构损失最低（0.90896874666214），与旧权重元数据吻合。该旧权重无内嵌完整 YAML，重评用相邻快照并显式指定清单中实际权重。快照遗留的 `run_dir` 指向 `runs/kgld_tuning`。论文与当前默认的 `beta_c=0.25`、`lambda_spearman=0.5`、`decoder_use_W_summary=true` 一致。探索项的 `beta_c=0.2`、`lambda_spearman=0`；两个历史 KGLD 的采样起始 seed 都是 42。
- 另四项 checkpoint 内嵌配置与快照相符。Proposal-C 的配置按缓存解析长度 1542。Residual-A/B 的短窗模型及训练数值与对应现行 YAML 一致。Proposal-C 和 Residual 来源为 [UnsupervisedHI 的固定提交](https://github.com/KBaja/UnsupervisedHI/tree/157ebfae7baeee1e0cd52180f8e58ead3dcb448e)。
- 相比任务所述论文式 (12) 的潜变量输入，实际 decoder 拼接 `[z_d (2), z_c (8), W_summary (8)]`，输入投影宽度为 18。四个 W 通道的有效步均值及标准差组成后八维，来自截断/补齐后的 W 和 mask。公共 HI 的完整 forward 还计算工况后验、先验和重构，最终分数依赖 `HIHead(mu_d)`。探测只执行共享 backbone 和退化后验，返回完整 `mu_d`。真实 DS03 固定 12 个测试 flight 上，完整 forward 的 HI 与对提取表征直接应用 HIHead 的最大绝对差为 0；固定 X/mask 改写 u/W 后的最大差也为 0。

| 输出分组 | 方法 | test MAE ↓ | RMSE ↓ | Mon ↑ | Tren ↑ | FC ↑ | MI ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Table II | KGLD | 0.035804 | 0.048970 | 0.284594 | 0.969705 | 0.924510 | 0.810861 |
| Table II | Proposal-C | 0.072155 | 0.091764 | 0.167974 | 0.928970 | 0.850285 | 0.727262 |
| Table II | Residual-A | 0.085983 | 0.112900 | 0.150433 | 0.715976 | 0.865851 | 0.499089 |
| Table II | Residual-B | 0.300376 | 0.355775 | 0.063442 | 0.033404 | 0.186494 | 0.024351 |
| 探索 | test-kgld | 0.079161 | 0.124639 | 0.128486 | 0.936864 | 0.856145 | 0.699084 |

四行三位小数 MAE/RMSE 分别为 0.036/0.049、0.072/0.092、0.086/0.113、0.300/0.356，全部对应 Table II。历史保存的四行 MAE 与本次 CPU 结果相差约 `1.5e-8` 至 `1.0e-4`，其 `metrics.json` 无 RMSE 字段。未隔离旧结果与本次 CPU 环境间微小差异的来源。

### DS03 数据核验

- 从原始 HDF 的 `A` 重新提取 flight 键，并与整段、短窗两份实际缓存逐键比对。按 `NCMAPSSDataset._split_units` 用缓存 dev 设备、快照比例 0.2 和记录的 seed 42 重建，得到 train `[1,2,3,4,5,7,8]`（516）、val `[6,9]`（147），原 test `[10,11,12,13,14,15]`（438）。测试各机分别 66、59、93、77、76、67 条。
- `prepare_data` 按 flight 以 10 倍降采样。传感器 X 的设备均值/方差用该设备全轨迹，包含各测试设备自身的完整生命周期；W 和 P90 长度使用完整 dev（含 val）、截断前的降采样数据。整段缓存 `L_max=1542`，有效长度 313–1542，截取尾部、头部补齐。Residual 短窗使用相同统计的未截断序列，按原有协议拟合 dev PCA/方向、聚合 flight 再缩放。这些结果对应离线协议。
- 两套参考 HI 均读取 `data/raw/N-CMAPSS_DS03_cycle_{dev,test}.h5`，分别验证 663 和 438 个键。源文件缺少 cycle 列，按单位内行序推定，并检查索引、行序、计数及原始 cycle 连续性。语义行序无独立标签可再核实。两文件 SHA-256 依次为 `91558e2ccab66846f42d50e026f6bec570205184900125a739f8adc80bb56432`、`f99959b44c14c29c9496a0ff65ac2245768890222dd0a4c6daf6c6bc1dc85f96`。

### B. Frame Projections 与冻结表征

采用完整三视图 IsoAlign。对照论文 §2.3–2.5、§3.3 和附录 E.3，并检查固定版本的实际入口和流程。入口为 `main.py::main_SSL_LE`，视图参考 `utils.py::FourierTransform.compute_FT`、`WaveletTransform.compute_cwt` 与 `data_preprocess/data_preprocess_IEEE_small.py` 的调用。目标对应 `models/frameworks.py::IsoAlign.calc_loss/cont_loss`，第二阶段对应 `trainer_SSL_LE.py::train_mappers`，推理对应 `models/frameworks.py::IntegratedEncoder.forward`。固定版本的 Git 树和 README 未提供源码许可证，仓库内实现依据论文公式及核对到的训练行为独立编写。 [NeurIPS 2025 论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b05616c9f202380cd3075ddabb6bf86d-Abstract-Conference.html) · [上游 `4461e916a107e7a64003286e72c866c62c647ba3`](https://github.com/eth-siplab/Learning-with-FrameProjections/tree/4461e916a107e7a64003286e72c866c62c647ba3)

- 每条公共缓存 flight 使用 14 通道 X 和有效 mask，保留现有末段截断后按归一化时间线性重采样到 128 点。单条 flight 即一个视图对齐实例。Fourier 使用 `rfft(norm='ortho')` 的幅度和相位；Gabor 使用 cmor1-1 的离散复高斯调制核，48 个对数尺度 1–128，取零边界卷积幅值。信号边界的零延拓用于计算卷积，缓存补齐步不进入视图。卷积直接采样解析核，与上游 PyWavelets 的积分核离散方式不同。
- 用精简 1D/2D 卷积编码器适配多通道 flight；上游使用 ResNet、Fourier 幅相分支及 2D U-Net。每路编码 128 维，分别通过两层投影头并 L2 归一化。三组对称 NT-Xent 采用温度 0.15、同 flight 为正样本，以及两个从 time 到变换域的投影空间 L1 项（各为元素均值再除以 batch 大小）。第二阶段冻结编码器，仅以各自的 L1 训练两个小卷积映射器，目标取未投影的编码。推理单次拼接 `[mapped Fourier, time, mapped Gabor]`，每 flight 一条 384 维特征。
- 两阶段都用固定配置的 Adam（lr 0.001、weight decay 1e-6），分别 50、25 轮，batch 32，均取末轮。上游论文使用更长训练、1024 batch 和 cosine schedule，代码的预训练按最小训练损失选权重。DS03 适配预训练每轮打乱 516 个 train flight 并丢尾批，16 步，50 轮共 800 步；映射阶段完整遍历 train，每轮 17 步，共 425 步。两个阶段只读取 train X/mask，不读取 HI、RUL 或测试特征作为训练或选模信号。
- 正式输出为 `runs/training/frame_projections/v1_seed42`。seed 42，checkpoint epoch 75（50+25），SHA-256 `4795aea8b961f71dda2ed2b53f753704599c2b948f535942bb31ef321f49aa0a`。预训练的平均对比损失 15.972444 → 1.859240，投影映射项 0.031876 → 0.001103；第二阶段平均映射损失 0.710327 → 0.293227。

冻结探测均用同一组 516 fit、147 val、438 test flight。StandardScaler 与有截距 OLS 只在 fit 设备拟合，输出在所有测试 flight 上等权汇总。

| 表征 | 探测产物 | 维数 / OLS 秩 | test R² ↑ | MAE ↓ | RMSE ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| KGLD `mu_d` | `runs/probe/revision_v1/probes/001_kgld` | 2 / 2 | 0.944792 | 0.047401 | 0.058045 |
| Proposal-C Z | `runs/probe/revision_v1/probes/002_proposal_cnn_c` | 1 / 1 | 0.844079 | 0.081266 | 0.097547 |
| Frame Projections | `runs/probe/frame_projections/v1` | 384 / 142 | −27.662947 | 0.148750 | 1.322578 |

前两行 R² 四舍五入为 0.945 / 0.844，与 Table V 一致。Frame Projections 在 fit 上的 R² 为 0.986，在 val 上为 −15.786。test 的两个外推值（unit 10 cycle 9、unit 13 cycle 54）分别为 26.830 和 10.337，贡献约 99.6% 的 test 平方误差。保留无裁剪的指定 OLS 结果及秩亏记录。单次运行只证实本适配与划分下的结果。

### C. 验证与复算

[逐设备测试汇总](PHASE1_TEST_AGGREGATES.csv) 包含 48 行。对同一方法和输出类型的六个 test unit 分别求和，令 `n` 为总样本数、`AE` 为绝对误差和、`SE` 为平方误差和、`Y` 为目标和、`YY` 为目标平方和。复算 `MAE = AE/n`、`RMSE = sqrt(SE/n)` 和探测 `R² = 1 - SE/(YY - Y²/n)`。已从服务器逐 flight 产物聚合并校验，与官方入口的 JSON 指标数值一致。`scaled_hi` 对应公共 dev Min–Max 后 HI，`frozen_representation_ols` 对应冻网探测的 OLS 输出。服务器保留权重、运行快照、历史和完整逐 flight 产物。

- 完整 unittest 实测 97 通过、0 失败、0 跳过（143.1 秒）。固定双精度 DFT/Gabor 样本匹配独立离散公式，绝对误差在 `2e-14` 内；对称对比损失匹配显式指数求和至 14 位小数。测试覆盖 padding 隔离、空有效步报错、有限梯度、两阶段 CPU CLI、冻结和重载等价、仅 fit 设备拟合及既有模型回归。
- 正式 GPU 训练耗时 29.14 秒（训练 history 两阶段计时合计 21.11 秒），重载和探测 7.47 秒。另在 CUDA 上跑过合成 1+1 次更新短测。正式产物再次独立 CUDA 重载，1,101 个 flight 的 384 维特征逐元素一致，冻结前后 state dict 一致，复核 fit scaler 均值和 OLS 预测。旧模型重评和历史探测在 CPU 进行，保留独立汇总，未单独计时。
- 环境为 Python 3.11.15、PyTorch 2.5.1+cu121、CUDA 12.1、cuDNN 9.1、驱动 595.80、RTX 3090、NumPy 2.4.6、SciPy 1.17.1、pandas 3.0.3、scikit-learn 1.9.1、h5py 3.16.0。CUDA 命令从可读 GPU 设备的宿主机环境执行。

执行命令如下。重评使用已有权重，`summary.json` 与 `comparison_summary.json` 已逐项核对。训练和探测输出目录均为首次创建。

```bash
python -m experiments.comparison.run_comparison --config config/comparison/main.yaml --output-dir runs/comparison/revision_v1 --dry-run
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -m experiments.comparison.run_comparison --config config/comparison/main.yaml --output-dir runs/comparison/revision_v1 --device cpu
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -m experiments.probe.run_linear_probe_comparison --run-dirs runs/kgld runs/proposal_cnn_c --output-dir runs/probe/revision_v1 --device cpu
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.baselines.train_frame_projections --config config/baselines/frame_projections.yaml --run-dir runs/training/frame_projections/v1_seed42 --device cuda --threads 2
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.probe.evaluate_linear_probe --config runs/training/frame_projections/v1_seed42/config.yaml --checkpoint runs/training/frame_projections/v1_seed42/best.pt --output-dir runs/probe/frame_projections/v1 --device cuda --threads 2
```
