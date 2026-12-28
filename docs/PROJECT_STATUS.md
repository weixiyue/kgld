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

**Phase 2 · 部分完成，交付验收。** 起始提交 `8236b99bbfac25527f6d368cded0dab27315cbc4`。完成一项近期原生 HI 方法的 DS03 GPU 训练、五项 HI 统一重评和三组冻结表征复核。UIHAE 的方法来源仍不足。逐机复算数据见 [PHASE2_TEST_AGGREGATES.csv](PHASE2_TEST_AGGREGATES.csv)。

### A. 来源、适配与正式运行

- **UIHAE（Measurement 268, 120571）**。核对出版商预览、重庆交通大学机构知识库条目，并检索作者代码、开放全文与工作区论文。能确认论文把 HI 构造和基于相似度的 RUL 分成不同阶段，HI 使用注意力、工况门控融合及物理正则。可取得的正文片段缺 §2 的完整损失、权重、输入与标量读出细节，未核实作者实现，也无法独立确认 HI 训练的监督边界。该项停在资料核验。 [出版商预览](https://www.sciencedirect.com/science/article/pii/S0263224126002800) · [机构知识库](https://ir.specialsci.cn/cqjt/department/result?department=41db5bc78de7)
- **Contrastive HI 原方法（IEEE TR 2025）**。依据作者预印本 arXiv:2208.13288v3（2024-05-28）的 §4.1.1、式 (1)、§4.1.2 和 §5.1，选铣削磨损方案。原方案用相近运转时间构造正样本、相远时间构造负候选，从正样本球外选最近的负样本。其原生标量来自健康样本线性 OC-SVM 的决策边界距离。铣削实例用 ±3 cycle、两层 2D CNN（32/64 filters，kernel 4）、10 维输出、Adam 0.0002、batch 256、1000 轮，参考集取每台训练铣床前 5 个 cycle。特征训练使用运行时间代理，原铣削实验的架构和结果选择使用验证磨损标签，评分还涉及移动平均、历史峰值记录及评估标定。论文、ETH 条目及作者仓库检索未找到可确认的官方实现，代码根据预印本独立编写。DTC-VAE 的回退条件未触发。 [作者预印本](https://arxiv.org/html/2208.13288v3) · [IEEE 论文记录](https://doi.org/10.1109/TR.2024.3397394)
- **Contrastive HI（DS03）**。沿用离线 14 通道 X 缓存和 516/147/438 划分。先忽略 mask 外数据，按有效步顺序将每条 flight 重采样到 128 点，保留缓存的尾段截断。按传感器作输入通道改用两层 1D CNN，使用 stride 2、ReLU、4 段平均池化、10 维投影。仅将训练 flight 的当前 cycle 序号用于配对，跨设备和同设备均可配对，包含相同 cycle 且排除自身。超过 ±3 的 flight 为候选负样本，无球外候选时取距离最远的候选。正距离按 §4.1.1 文字取均值（式 (1) 写为求和），用欧氏距离、margin 1 和逐 anchor hinge 均值。每轮全 516 条训练 flight 各作一次 anchor，500 轮共 500 步，末轮选模。仅使用训练设备前五个 cycle 的 35 条记录拟合 OC-SVM，固定 `nu=0.1`。早期健康为时间代理假设；训练和方向无需 HI、RUL、剩余寿命或验证标签。每条 flight 以 `(w·z+b)/‖w‖₂` 输出一个标量，inlier 侧为正。使用 dev 全局 Min–Max 后仅变换 test，不平滑、取历史峰值或裁剪。500 步、网络适配、margin、挖掘回退、`nu` 和带符号距离均为本次预先确定的 DS03 实现选择。
- **运行产物**。`runs/training/contrastive_hi/v1_seed42`，seed 42，末轮 500，checkpoint SHA-256 `4c1c96bc270c4420034086dce507bcb64042c4f3e5ea3f886d4dd2a9280a9384`。GPU 训练命令耗时 11.49 秒，triplet loss 第 1、500 轮分别为 0.930911、0.005771。公共数据协议含 X 按各设备全轨迹统计，结果适用于离线比较。

[修订清单](../config/comparison/phase2.yaml) dry-run 五项待执行。CPU 重评耗时 153.77 秒，`runs/comparison/revision_v2/summary.json` 五项成功、零跳过、零失败。四个原始来源的路径、实际 seed、epoch 与 SHA-256 见下方 Phase 1 交付表，逐 flight 原始分数、缩放 HI、dev/test 指标及缩放参数都与 Phase 1 重评相同。每项的参考 HI 键和值完全一致，每项 663 dev、438 test 条且分数有限。参考文件哈希与 Phase 1 相同，cycle 键仍采用已核验的单位内行序。

| 方法 | test MAE | RMSE | Mon | Tren | FC | MI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| KGLD | 0.035804 | 0.048970 | 0.284594 | 0.969705 | 0.924510 | 0.810861 |
| Proposal-C | 0.072155 | 0.091764 | 0.167974 | 0.928970 | 0.850285 | 0.727262 |
| Residual-A | 0.085983 | 0.112900 | 0.150433 | 0.715976 | 0.865851 | 0.499089 |
| Residual-B | 0.300376 | 0.355775 | 0.063442 | 0.033404 | 0.186494 | 0.024351 |
| Contrastive HI (DS03) | 0.378508 | 0.428866 | 0.041312 | 0.183128 | 0.211771 | 0.064661 |

下表的 `scale` 和 `offset` 由 663 个 dev 原始分数拟合，逐条验证 `HI = score × scale + offset`，test 使用同一参数。

| 方法 | dev raw min | dev raw max | scale | offset | test HI min | test HI max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| KGLD | -1.884935975 | 0.7040560246 | 0.3862507108 | 0.7280578601 | -0.00273630 | 1.01417524 |
| Proposal-C | -13.3813591 | 5.099556923 | 0.05410987198 | 0.7240636278 | -0.01433010 | 1.02727838 |
| Residual-A | -1.52192459 | 0.4219572078 | 0.5144345716 | 0.7829306246 | -0.05311558 | 0.99084008 |
| Residual-B | -12.89312602 | 4.765312772 | 0.05663014788 | 0.730139633 | 0.04744632 | 0.97682225 |
| Contrastive HI (DS03) | -0.1844387801 | 0.6370240808 | 1.217340488 | 0.2245247946 | 0.03877032 | 0.94938112 |

### B. 冻结探测与 FC 复核

同一批 516 fit、147 val、438 test flight 分别从既有 checkpoint 冻结提取 `mu_d`、Z 和拼接视图表征。三组特征与 Phase 1 CSV 逐元素一致，旧 OLS 预测逐值一致。新增 Ridge 使用同一 fit-only float64 StandardScaler，带截距 SVD Ridge 的参数也只用 fit 训练，从 147 条 val 的 RMSE 选 alpha，平局取较大值。保存选中的候选参数直接预测。维数／秩使用同一标准化 fit 设计矩阵的 OLS 报告秩。

| 表征 | 探测 | 维数／秩 | alpha | fit R² / MAE / RMSE | val R² / MAE / RMSE | test R² / MAE / RMSE |
| --- | --- | ---: | ---: | --- | --- | --- |
| KGLD | OLS | 2 / 2 | — | 0.959839 / 0.037657 / 0.049055 | 0.946271 / 0.046038 / 0.056210 | 0.944792 / 0.047401 / 0.058045 |
| KGLD | Ridge | 2 / 2 | 10 | 0.959343 / 0.037654 / 0.049356 | 0.948276 / 0.045013 / 0.055152 | 0.946103 / 0.046248 / 0.057351 |
| Proposal-C | OLS | 1 / 1 | — | 0.867065 / 0.070315 / 0.089247 | 0.822350 / 0.087716 / 0.102210 | 0.844079 / 0.081266 / 0.097547 |
| Proposal-C | Ridge | 1 / 1 | 100 | 0.844215 / 0.076679 / 0.096614 | 0.837968 / 0.083297 / 0.097614 | 0.856721 / 0.076394 / 0.093509 |
| Frame Projections | OLS | 384 / 142 | — | 0.985511 / 0.022935 / 0.029464 | −15.786427 / 0.128646 / 0.993554 | −27.662947 / 0.148750 / 1.322578 |
| Frame Projections | Ridge | 384 / 142 | 1000 | 0.120885 / 0.174479 / 0.229509 | −2.400137 / 0.214200 / 0.447158 | −4.103718 / 0.210041 / 0.558090 |

| alpha | KGLD val RMSE | Proposal-C val RMSE | Frame Projections val RMSE |
| ---: | ---: | ---: | ---: |
| 0.001 | 0.056210352 | 0.102210075 | 1.226980442 |
| 0.01 | 0.056209049 | 0.102208693 | 1.531832917 |
| 0.1 | 0.056196056 | 0.102194886 | 1.633773408 |
| 1 | 0.056069906 | 0.102058039 | 2.167590722 |
| 10 | **0.055151602** | 0.100809005 | 1.375995224 |
| 100 | 0.061045239 | **0.097614048** | 0.578975991 |
| 1000 | 0.138736464 | 0.167371884 | **0.447157510** |

探测产物依次为 `runs/probe/revision_v2/kgld`、`runs/probe/revision_v2/proposal_c`、`runs/probe/revision_v2/frame_projections`，耗时 28.11、31.54、7.96 秒。KGLD、Proposal-C 训练来源见下方 Phase 1 的原始记录；Frame Projections 使用 `runs/training/frame_projections/v1_seed42`、seed 42、epoch 75、SHA-256 `4795aea8b961f71dda2ed2b53f753704599c2b948f535942bb31ef321f49aa0a`。

| Frame Projections flight | 有效 mask（从 0 起） | 原始特征 min / max | 标准化 min / max | 标准化 L2（Fourier 块） | 超出 fit 逐维范围 | 参考 HI / OLS / Ridge |
| --- | --- | --- | --- | --- | ---: | --- |
| U10 cycle 9 | 219–1541 连续，1323 步 | −1.16135 / 0.83327 | −2998.85 / 2999.08 | 5195.35（5195.25） | 45 | 0.95503 / 26.83005 / 10.78758 |
| U13 cycle 54 | 219–1541 连续，1323 步 | −1.11608 / 0.76039 | −1122.57 / 1122.65 | 1946.08（1945.85） | 28 | 0.67256 / 10.33728 / 4.50134 |

两条 (unit, cycle) 在 test 缓存和探测表各唯一出现一次。用 NaN 替换这两个真实 flight 的无效步，Frame Projections 特征和 Contrastive HI 原始分数重载后均逐元素一致。fit 标准化表征 L2 中位数 15.06、最大 78.94。映射 Fourier 的 128 维有 85 维在 fit 恒定，43 个非常数列中 45 对绝对相关系数大于 0.995，第 66 列（从 0 起）fit 标准差仅 `2.0614e-6`，两点在该列分别偏离 2999.08、1122.65 个标准差。映射 Gabor 也有一对列绝对相关系数接近 1。整体 fit 奇异值首项 210.010，第 142、143 项分别为 `1.4933e-3`、`1.5677e-5`，末项 `9.6388e-15`。OLS 使用相对阈值 `1e-6`，报告秩 142。Frame OLS/Ridge 的系数 L2 为 43.4584/0.0348。两点合计解释 OLS 和 Ridge 测试平方误差的 99.58% 和 81.61%。验证集 U6 cycle 8 也有类似偏离，OLS/Ridge 分别预测 12.94949/5.44313，贡献对应验证平方误差的 99.64%/69.46%。正则降低外推幅度与 RMSE，但 test MAE 从 0.148750 增至 0.210041，test R² 仍为负。保留全部记录与原预测。

**FC 复核。** 测试机内按 cycle 排序，取每机 `d = first_hi − last_hi`，分子 `s` 为末值总体标准差。代码用 `exp(−s/mean(d))`，稿件式 (18) 用 `exp(−s/mean(abs(d)))`。两种分母对五项均为正。Residual-B 有三台单机 `d < 0`，Contrastive HI 有一台，绝对值分母使这两项的 FC 增大。

| 方法 | U10 d | U11 d | U12 d | U13 d | U14 d | U15 d | mean(d) | mean(abs(d)) | 末值标准差 | 代码 FC | 式 (18) FC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KGLD | 0.756355 | 0.938539 | 0.821770 | 0.804591 | 0.984685 | 0.842239 | 0.858030 | 0.858030 | 0.067348 | 0.924510 | 0.924510 |
| Proposal-C | 0.794585 | 1.029004 | 0.443739 | 0.946993 | 0.534516 | 0.708933 | 0.742962 | 0.742962 | 0.120496 | 0.850285 | 0.850285 |
| Residual-A | 0.829300 | 0.919010 | 0.582463 | 0.704069 | 0.682926 | 0.659131 | 0.729483 | 0.729483 | 0.105076 | 0.865851 | 0.865851 |
| Residual-B | 0.191171 | -0.012464 | -0.007950 | 0.209940 | 0.198112 | -0.014101 | 0.094118 | 0.105623 | 0.158058 | 0.186494 | 0.223927 |
| Contrastive HI (DS03) | -0.065743 | 0.077885 | 0.178207 | 0.003888 | 0.056249 | 0.314030 | 0.094086 | 0.116000 | 0.146045 | 0.211771 | 0.283936 |

### C. 验证与复算

逐机 CSV 共 66 行，每组 test 均含 U10–15 的 66/59/93/77/76/67 条。按方法和输出类型分别累加 `n`、绝对误差和 `AE`、平方误差和 `SE` 及适用的目标矩 `Y`、`YY`，可复算 `MAE = AE/n`、`RMSE = sqrt(SE/n)` 和探测 `R² = 1 − SE/(YY − Y²/n)`。HI 表的 Mon 及 MI 是逐机均值，Tren 是逐机带符号趋势系数均值的绝对值。首末值支持复算两种 FC。逐机汇总已从服务器预测生成后重新读取并与评估 JSON 对照，最大容差为 HI 指标 `2e-15`、探测 R² `2e-13`。逐 flight 预测、训练快照、权重及拟合参数保留于对应运行目录。

- 时间配对损失与独立欧氏距离枚举一致至 14 位小数，覆盖球外选择及球内回退，反向梯度有限。线性 OC-SVM 分数与独立的 sklearn 决策函数／法向量范数一致；真实 checkpoint 的两条固定测试 flight 也验证与独立矩阵计算相符。合成 CLI 在参考文件缺失时完成一次更新，后续补齐参考文件才执行公共评估；评估严格重载分数头，验证同键单行、有限分数及无重拟合。
- Ridge 单测核验仅 fit 拟合、val 选 alpha、平局选择及改变 test 标签不影响参数；三组真实运行保留原 OLS。首轮全量测试发现结构消融探测重绑定函数时无法接收新参数的关键字默认值，改为可选位置参数并复跑。全量复跑 100 通过、0 失败、0 跳过（unittest 计时 138.97 秒）。
- 环境为 Python 3.11.15、PyTorch 2.5.1+cu121、CUDA 12.1、cuDNN 9.1、驱动 595.80、RTX 3090、NumPy 2.4.6、SciPy 1.17.1、pandas 3.0.3、scikit-learn 1.9.1、h5py 3.16.0。GPU 训练和 Frame Projections 特征提取在宿主机的第二张 GPU 上执行。单 seed 结果用于本次 DS03 比较。

执行命令如下。比较和探测命令读取已保存 checkpoint，输出目录均为首次创建。

```bash
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.baselines.train_contrastive_hi --config config/baselines/contrastive_hi.yaml --run-dir runs/training/contrastive_hi/v1_seed42 --device cuda --threads 2
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -m experiments.comparison.run_comparison --config config/comparison/phase2.yaml --dry-run
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -m experiments.comparison.run_comparison --config config/comparison/phase2.yaml --device cpu
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -m experiments.probe.evaluate_linear_probe --config runs/kgld/config.yaml --checkpoint runs/kgld/best.pt --output-dir runs/probe/revision_v2/kgld --device cpu --threads 4 --ridge
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -m experiments.probe.evaluate_linear_probe --config runs/proposal_cnn_c/config.yaml --checkpoint runs/proposal_cnn_c/best.pt --output-dir runs/probe/revision_v2/proposal_c --device cpu --threads 4 --ridge
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.probe.evaluate_linear_probe --config runs/training/frame_projections/v1_seed42/config.yaml --checkpoint runs/training/frame_projections/v1_seed42/best.pt --output-dir runs/probe/revision_v2/frame_projections --device cuda --threads 2 --ridge
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```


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
