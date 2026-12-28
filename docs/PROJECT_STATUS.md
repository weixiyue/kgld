# KGLD 论文修订与实验交接

**2026-12-28 · Phase 3 已验收，Phase 4 已发布。** 基线代码 [63d530e](https://github.com/weixiyue/kgld/tree/63d530ef6b9cb0f49db01e3174880eda34e024f8)，该版本的[历史重构记录](https://github.com/weixiyue/kgld/blob/63d530ef6b9cb0f49db01e3174880eda34e024f8/docs/PROJECT_STATUS.md)可追溯。

目标是补足 2025–2026 年对比，分别检验无标签标量 HI 和冻结表征能否恢复健康状态。每阶段一次提交交接，性能高低不作为通过条件。

## 协作约定

- 用户让 Codex 执行当前阶段时，先读 [AGENTS.md](../AGENTS.md) 和本页。检查工作区，安全快进同步 main，记录起始 SHA，简报计划后按用户授权执行。保留本地未提交工作。遇到分叉或冲突不强推、不重置。
- Codex 在同一阶段自行完成实现、测试、实测与修复，不逐项等待验收。结束时更新本页末尾的交付记录，只提交相关变更，推送到 main，回复提交 SHA、结果与阻塞项。无权推送时明确说明。不要自行发布下一阶段。
- 用户告知已推送后，ChatGPT 比对起止 SHA，检查实现、测试、数值与产物来源，在本页记录验收结论、必要修复并发布下一阶段。缺少服务器证据的结论保留为未验证。仅重大协议错误或关键产物缺失阻止进入下一阶段。
- 沿用 [接入指南](ADDING_BASELINE.md) 和 [运行目录规范](EXPERIMENT_GUIDE.md)。不引入注册表、通用 Trainer、额外调度器或整套外部仓库。已有入口增量修改，模型专用逻辑就近放置。原始数据、缓存、权重、日志及完整 runs 留在服务器。公开仓库不提交机器绝对路径、凭据或原始数据。

## 阶段安排

| 阶段 | 交付与验收重点 | 状态 |
| --- | --- | --- |
| 1 | DS03 论文基线核验 + NeurIPS 2025 Frame Projections 真实训练与线性探测 | 已验收，探测异常已记录 |
| 2 | 同任务 HI 对比。优先 UIHAE，再选 Contrastive HI 或 DTC-VAE。核验原文、代码及监督条件，完成 DS03 训练、统一重评和探测复核 | 已验收 |
| 3 | H-CDE、UIHAE 及 KGLD 交叉探测。比较相同健康水平下的额外工况信息 | 已验收 |
| 4 | 固定 FiLM 比较双分支先验的四种组合，补工况不变对照、逐设备误差与关键模型多种子实验 | 当前 |
| 5 | 核验电池代码来源、容量标定和 ID/OOD 划分后迁移核心方法。按证据决定 DS03 留一工况实验，汇总论文表图及限制 | 待发布 |

后续候选与依据：[UIHAE](https://doi.org/10.1016/j.measurement.2026.120571)、[Contrastive HI](https://doi.org/10.1109/TR.2024.3397394)、[H-CDE 源码](https://github.com/EPFL-IMOS/hcde/tree/b5cfa1e069bd824ad65fc0ad427dd0e828ebf936)、[DCD-VAE](https://doi.org/10.1016/j.ress.2024.110653)。H-CDE 原文采用 DS01 短航程，迁移 DS03 须报告改动。UIHAE 仅比较 HI 模块，缺少可靠细节时不凭摘要实现。当前 main 无电池入口，不据此推断服务器没有电池代码。

## Phase 1 验收结论

[交付提交 bc2a261](https://github.com/weixiyue/kgld/commit/bc2a26111e10d94e9698b4a2017ebc4d91f87baf) · [原任务与证据](https://github.com/weixiyue/kgld/blob/bc2a26111e10d94e9698b4a2017ebc4d91f87baf/docs/PROJECT_STATUS.md) · [逐机汇总](PHASE1_TEST_AGGREGATES.csv)

- 评审通过，允许进入 Phase 2。核对父提交 974ee24、12 个文件变更、训练仅取 train X/mask、上游 IsoAlign 损失和两阶段映射、重载与仅表征探测路径。8 个变更 Python 文件通过语法解析。服务器报告 97 项测试通过，评审端没有 PyTorch、原始数据及权重，未独立重跑训练或测试。
- 从 48 行重算 5 组 HI MAE/RMSE 和 3 组 OLS MAE/RMSE/R²，均与下方交付表六位小数一致。各组 U10–15 分别 66/59/93/77/76/67 条，共 438 条。三组探测目标矩一致。四个正式模型误差与 Table II、两项原始表征 R² 与 Table V 在稿件精度下一致。仅凭汇总无法核验逐 flight 键、原始权重哈希或四个轨迹指标。
- Frame Projections 只按 DS03 适配版报告。OLS 384 维、秩 142，test R² = −27.662947。复算 U10 与 U13 合计占测试平方误差 99.78%。两条异常预测及贡献来自服务器报告。保留完整 OLS，暂不据此判断表征优劣。
- 修稿时明确式 (12) 包含 8 维 W 摘要，区分分数仅依赖 X 与当前完整 forward 的实际调用。论文运行 200 轮选第 198 轮，初始化 seed 未知。X 采用各机全轨迹统计，只支持离线结果。另需核对 Table II 的 Prog 与代码 FC 分母差异，见下。

## Phase 2 验收结论

[提交与原任务](https://github.com/weixiyue/kgld/blob/cb6745f0ed1108176eebe0ba88ef9a80d7c70fd4/docs/PROJECT_STATUS.md) · [逐机证据](PHASE2_TEST_AGGREGATES.csv)

已交付部分通过。检查训练配对、健康参考、Ridge 拟合与选择路径，11 个 Python 文件通过语法解析。复算 66 行汇总，五个模型的六项指标、两种 FC 和六组探测指标与下方记录一致。服务器训练、单测及逐 flight 数据未在评审端重跑。

- Contrastive HI 为跨设备按 cycle 配对的 DS03 独立适配，训练目标下降但各机 MAE 均高（0.285–0.492）。不能据此认定原方法普遍失效。当时 UIHAE 缺全文细节，已在 Phase 3 补齐。
- Frame Projections 映射特征近常数列导致标准化后极端外推，Ridge 仍未解决，保留失败记录。暂不以此支撑方法普遍优越性。原四项中最强 HI 对照仍是 Hybrid AE。
- 稿件表 II 的 Residual-B 采用代码 FC 0.186494，按式 (18) 应为 0.223927。Contrastive HI 对应 0.211771 / 0.283936。修稿时统一定义和表头，保留两套数值追溯。

## Phase 3 验收结论

[交付提交 69ed322](https://github.com/weixiyue/kgld/commit/69ed32259767bfb339e0fd77ecfd44ec8b83cdb5) · [原任务与完整证据](https://github.com/weixiyue/kgld/blob/69ed32259767bfb339e0fd77ecfd44ec8b83cdb5/docs/PROJECT_STATUS.md) · [逐机汇总](PHASE3_TEST_AGGREGATES.csv)

- 工程验收通过。核查两种模型、训练、窗口与 flight 聚合、冻结探测及条件诊断，13 个修改或新增 Python 文件均通过语法解析。服务器报告 103 项测试通过，两次正式 GPU 训练。评审端无 PyTorch、真实数据或 checkpoint，未独立重跑。312 行 CSV 的 52 组均覆盖 U10–15、每组 438 条；复算 MAE、RMSE、探测 R²、UIHAE 六指标及两种 FC，和交付表一致。
- UIHAE MAE 0.321958、RMSE 0.382971、MAPE 64.93%，原文 MAPE 7.60%。不能直接比较这两个 MAPE，训练设备、归一化、标签辅助搜参、跨窗口聚合及可能的评价定义不同。重构下降不等于 HI 学习成功。当前适配版保留，Phase 4 补预处理敏感性及分设备时间趋势检查。H-CDE 慢状态 OLS/Ridge R² 0.454061/0.513956，适配版使用航程均值和仅 60 次更新，与原论文高频多尺度滑窗有显著差异。只能声称当前 DS03 实现的结果。
- KGLD 的 mu_d/mu_c 健康探测 OLS R² 为 0.944792/0.244422，四个工况目标 R² 等权平均分别为 0.159718/0.934322。H-CDE 慢/快分别为 0.427966/0.894389。相对参考 HI-only，mu_d 与 H-CDE 慢状态四项增量均值为 0.246259/0.421741。支持当前任务中的语义分工和较低额外工况可预测性，受输入不对称、历史、表征维数和六台测试机限制，不等同于统计独立、因果效应或形式化可辨识性。
- Contrastive HI 的冻结向量 OLS R² 0.316170，高于 OC-SVM 标量重新拟合 OLS 的 −0.001888。弱读出与有限表征质量均可能影响最终 HI。暂不继续针对 test 调参；Frame Projections 异常记录保留。DCD-VAE 未执行，后续仅有充分资料且确实需要再补。近期主表仍缺与 KGLD 同量级的强基线，Phase 4 强化公平性与机制验证。

## Phase 4 执行范围

**一次集中交付。** 核心任务为双分支条件先验和主动工况不变对照，附关键方法三个随机种子与 UIHAE 源文归一化敏感性。继续使用仓库现有模型、训练、评估和消融入口，不改变老运行、历史配置和默认模型行为。

### A. 双分支先验与工况不变实验

1. 从已验收的 `runs/kgld/config.yaml` 与 checkpoint 核对实际论文配置，建立独立修订 YAML，固定 200 轮及 patience 100（其余保持历史快照，包括 W-summary、三阶段边界和 loss 权重）。若历史其他参数与默认不同，以核实的快照为准并记录差异；不得用新默认 100 轮偷偷替代。训练按原有无标签 val 重构选模规则。固定 516/147/438 flight、split/sampler seed 42。新 seed 42、43、44 三个显式初始化种子。旧论文 checkpoint 初始化 seed 未知，单列，不混入均值。
2. 固定 FiLM、共享 backbone、decoder W-summary、后验、HI head、KL 权重和 temporal/HSIC 约束，比较 5 组。条件化开关仅改变先验输出，关闭时对应分支的均值和 logvar 为 0，不删除 KL，不混同 no_film。
   
   | 变体 | 退化先验 | 工况先验 | 额外损失 |
   | --- | --- | --- | --- |
   | full | p(z_d\|u) | p(z_c\|u) | 无 |
   | fixed_d | N(0,I) | p(z_c\|u) | 无 |
   | fixed_c | p(z_d\|u) | N(0,I) | 无 |
   | fixed_both | N(0,I) | N(0,I) | 无 |
   | invariant_d | N(0,I) | p(z_c\|u) | HSIC(mu_d,u)，权重 1 |

   invariant_d 从 fixed_d 增加一个明确的边缘工况独立性目标，原有 z_d/z_c HSIC 保留。额外项阶段 1 为零，阶段 2/3 启用。u 使用当前已规范化的 11 维条件描述符，记录各项损失。零权重默认与旧代码计算保持一致。该实验是主动抑制工况信息的代表，不保证严格独立，不作全方法概括。
3. 同 seed 下共享初始权重、采样序列、随机数起点、训练设置和选模规则；允许各变体自然早停。优先保持先验网络参数结构不变，通过既有 ablation/vae 机制或最小显式开关控制输出。在 checkpoint 与 config 记录 variant，评估与探测重建同一变体。用测试验证固定先验不随 u 变化且 KL 数值正确、条件分支仍有梯度、FiLM/解码器保持、full 同旧实现初始前向及损失等价。扩展既有入口和 YAML，不创建多套训练循环。
4. 五变体 × 三 seed 正式训练（15 次）。按 seed 完成配对，输出独立 runs/ablation/prior/revision_v1 下的目录。每次都用原协议重评 HI 六指标及稿件 Prog，做 mu_d、mu_c 的参考 HI OLS 探测及四种连续工况的 OLS/HI+representation 探测。报告每个 seed 的结果、mean±sample std、full 与 fixed_d/invariant_d 的配对差。训练结果偏差和失败保留，禁止按 test 替换 seed、删异常值或选择 best seed。

### B. 关键对照重复及 UIHAE 公平性诊断

- 复用 seed 42 的既有 Hybrid AE、UIHAE、H-CDE 运行，新补 seed 43/44。各自保持 Phase 1/3 的实际快照、预算和选模规则，分别比较 HI 或 slow-state OLS/Ridge。总计六次额外训练。报告三 seed 所有结果与统计、实际优化步数，测试机不重分。若 Hybrid 原版存在不能独立重复的源差异，使用已记录配置说明。
- UIHAE 的 Phase 3 实现远低于原文，补一次固定 seed 42 的源文归一化敏感性：在原始 0.1 Hz X/W 上从七台 fit 设备拟合逐通道全局 Min–Max，val/test 仅变换、不裁剪；同样 50/1 窗口、训练结构、20 epochs、batch 512、eta 0.5、末轮。复用短窗机制与评估，独立 cache/run 不覆盖原数据。若当前接口难以支持，最小独立预处理选项；只用训练设备的统计量，不用测试全寿命 min/max。记录常数通道处理及配置哈希，明确这是敏感性对照，并非原文未披露的精确协议。对每台机报告 raw z 与 cycle 的 Pearson/Spearman、首末变化、窗口到 flight 的均值及误差，同 Phase 3 比较。不做 test-driven 超参搜索，不按效果择优移入公共协议主表。
- CPU 低成本时间代理基线：用负 cycle 序号与负累积有效运行时间（若原始真实时间可得）分别构造分数，统一 dev 变换、test 仅使用当前时刻累计值。不得以该设备最终寿命归一化。对 H-CDE 的时间输入与 KGLD 退化知识提供参照。输出标记为 heuristic，不纳入神经训练均值。
- H-CDE 额外一次固定 seed 42 的预算敏感性：原 60 轮只有 60 次整轨迹更新，另用 300 次更新（相同数据、模型及优化器，末轮）并做同样 OLS/Ridge，不用 test 选轮数。与 60 步结果并列报告，不混入固定预算三 seed 统计。
- 不重新训练 Frame Projections、Contrastive HI，不在本阶段额外搜索其他论文。H-CDE 预算差异、UIHAE 原文协议不明与三台/六台小样本限制在报告中明确保留。使用相同评价类型比较，不用带标签 probe 填 HI 主表。

### C. 统一验证与交付

- 运行完整 unittest，核对现有 checkpoint 和既有指标路径兼容。实际完整训练允许在两张空闲 GPU 合理并行，禁止抢占其他进程。若资源不足先完成配对 seed 42 的五变体和 UIHAE 敏感性，再完成剩余 seed；未完成如实标部分，不新增中间交接。
- 在本页提交 Phase 4 简报和一份小型 docs/PHASE4_TEST_AGGREGATES.csv，沿用前阶段字段并补 variant/seed，逐设备统计足以复算各指标、均值、std 与配对差。另在简报列出所有模型预算、checkpoint epoch、哈希、命令、seed、各阶段耗时、测试及异常。对照结果和机制实验用独立表；结论取决于实际结果，优先回答 fixed_d 对 full 的差异及主动工况不变对健康精度与工况可预测性的影响。
- 完成后更新任务页状态，提交并推送。Phase 5 再处理电池/OOD 和最终结果图表。严格在线归一化尚未验证，本阶段不宣称在线性能；不覆盖历史 artifacts。不在本阶段提交论文修改或新增大体量日志。

## Phase 4 交付记录

待执行。

## Phase 3 交付记录

**Phase 3 · 工程验收通过。** 起始 SHA `dcfe8209acb41c25ddf142588c13489ecd98d963`。完成 H-CDE 和 UIHAE 的 DS03 单 seed GPU 训练、Contrastive HI 冻结表征诊断、四个快慢／退化工况分支的交叉探测。DCD-VAE 按发布范围顺延。命令见 [README](../README.md#phase-3-h-cdeuihae-与交叉探测)，逐设备复算数据见 [PHASE3_TEST_AGGREGATES.csv](PHASE3_TEST_AGGREGATES.csv)。

### A. H-CDE 来源及适配

- 核对 Zhao 与 Fink 的 arXiv v1 §4.2–4.6、§5.2、§6.4，以及官方固定提交的 `run/configs/ncmapss/hcde.yaml`、`CMAPSSWindowedDataset._get_multiscale_item`、`HCDE.forward`、`CDEFunc.prod`、`MappingTrainer.compute_loss` 和 `DegradInferenceTask.get_latent_space`。上游为 MIT，依赖 torchcde 0.2.5 / torchdiffeq 0.2.5。本实现独立使用 PyTorch 运算和可微四阶 Runge–Kutta，不需要新增依赖。 [预印本](https://arxiv.org/html/2509.00639v1) · [期刊版本记录](https://infoscience.epfl.ch/entities/publication/5e208282-d8bf-4d09-9140-4874bf95b2a0) · [官方提交与许可证](https://github.com/EPFL-IMOS/hcde/tree/b5cfa1e069bd824ad65fc0ad427dd0e828ebf936)
- 原方法在 DS01 短航程上以 HPT 效率做诊断，源码训练用 U1/4/7，测试用 U9 的故障后记录。慢窗 100 点、dilation 20、窗口 stride 5，覆盖约三个短航程。末段快窗 5 点、dilation 2、horizon 2，慢路径末段求解间隔按代码为 `2/20` 个样本索引单位。变换路径接收四个 W 通道和十四个 X 通道，快路径接收时间、慢状态及 W。固定源码使用后向差分 Hermite 三次插值、dopri5、rtol 1e-3 / atol 1e-5，两层向量场和传感器 rollout MSE。源码 rollout 从快窗切片取传感器目标。其对照探测使用完整末端慢状态，PCA 用于可视化。
- DS03 使用整段缓存的有效步及既有尾段截断，纳入各航程类别及所有寿命阶段。按设备排序并独立初始化，保留首 flight；起点取该设备首个有效的 `[W,X]`。每个已结束 flight 的有效步通道均值经 ReLU MLP 生成九个慢路径通道，再附加 `cycle/100`，从起点连续积分至当前 flight，使用全部因果前缀。保留式 (9) `sigmoid(10v) · tanh(v)` 作用于向量场与控制导数的乘积，压低负更新，允许小的负值。慢状态维数 5。快路径在每个 flight 独立重启，以未完成当前 flight 前的慢状态、归一化 flight 时间及四个 W 为控制；有效步按顺序线性重采样至 16 点。快状态维数 10。两条路径均用后向差分 Hermite 三次插值，每相邻结点一次固定 RK4。状态 MLP 宽 64，初始化和读出用 SiLU，向量场用 ReLU，快向量场末端用 tanh。慢状态写出当前 flight 结束值，快状态写出当前末结点值。
- 训练读出前 15 个快状态，对后 15 个 X 结点计算全元素 MSE。当前 flight 的全段传感器均值只更新其末端慢状态，供后续 flight 使用。下一结点的 X 仅作损失目标。首 flight 的快状态可通过冷启动看到它的第一个有效传感器样本。快慢路径均未使用参考 HI、RUL、故障起点、标签筛选或试验集选择。对未来数据的隔离检查作用于已预处理输入。X 的既有全轨迹标准化仍限定为离线协议。
- 固定 60 轮，每轮七条独立训练轨迹的 516 个 flight 一次更新，Adam lr 0.005、weight decay 1e-5、梯度范数上限 1，末轮权重。原配置的 `adam` 实际调用 AdamW，带 plateau 日程并支持早停；本次使用固定学习率及末轮选择。训练 26.03 秒，首末训练 MSE 0.873661 / 0.190232。产物 `runs/training/hcde/v1_seed42`，seed 42，epoch 60，SHA-256 `a667fd768f69c74ec7abf5d9d0e11f21127f0b6f6dbe160ea65d7b969fb15b1f`。以 DS03 适配版报告，训练目标及数值协议与 DS01 原实验有上述差异。H-CDE 只进入表征诊断。

### B. UIHAE 原生 HI

- 依据本页发布的全文核对记录，按 Fig. 5–6、§2.3 式 (5)–(14) 实现 X-only 编码、4 头注意力、标量瓶颈、以 W 作第二输入的 GFU 和传感器解码。沿用未截断的 0.1 Hz 数据，50 步、步长 1、不跨 flight。统一标准化代替原论文 Min–Max，U6/U9 作保留设备。只比较 HI 模块，原文搜索曾使用 MAPE，本次超参数按任务冻结。 [论文](https://doi.org/10.1016/j.measurement.2026.120571)
- 每轮将每台训练机的窗口打乱成同机对，奇数尾组用三条，再混排各组装入上限 512 的批。每窗每轮恰好一次，各参与设备至少两条不同时间。时间为设备内累积下采样步数加窗口终点。训练目标为批内重构 MAE 加 0.5 倍分设备正 Pearson 均值，常数设备组贡献零并记录。Adam lr 1e-5、weight decay 0.001、20 轮、seed 42、末轮，784 步/轮，共 15,680 步。train / val 400,980 / 123,927 窗，训练仅取前者。首末重构 MAE 为 0.751740 / 0.086391，按参与设备组汇总的相关惩罚 0.004675 / 0.012636，活跃比例 4.85% / 16.45%，20 轮零方差组总数 0。
- 训练耗时 197.56 秒，`runs/training/uihae/v1_seed42`，epoch 20，SHA-256 `64f846ee97ed07bf93eeca3f477707ab51738d0ead611769e8b5d2931ba2aa9a`。公共入口重评耗时 26.52 秒，产物 `runs/comparison/revision_v3_uihae`。dev/test 分别 524,907 / 403,868 窗。每个 flight 的窗口标量取等权均值，使用全 663 dev flight 的一次 Min–Max，原始范围 [−1.1389137223, 0.2262423047]。438 条 test 仅用同一变换，无反向择优、裁剪或平滑。与 Phase 2 五项逐 flight 的参考键和值完全一致。dev/test 参考 SHA-256 与 Phase 1 一致。

Phase 2 行来自已验收重评。Prog 使用稿件式 (18)，FC 使用代码中的带符号分母。

| 方法 | MAE | RMSE | Mon | Tren | FC | MI | Prog |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KGLD | 0.035804 | 0.048970 | 0.284594 | 0.969705 | 0.924510 | 0.810861 | 0.924510 |
| Proposal-C | 0.072155 | 0.091764 | 0.167974 | 0.928970 | 0.850285 | 0.727262 | 0.850285 |
| Residual-A | 0.085983 | 0.112900 | 0.150433 | 0.715976 | 0.865851 | 0.499089 | 0.865851 |
| Residual-B | 0.300376 | 0.355775 | 0.063442 | 0.033404 | 0.186494 | 0.024351 | 0.223927 |
| Contrastive HI (DS03) | 0.378508 | 0.428866 | 0.041312 | 0.183128 | 0.211771 | 0.064661 | 0.283936 |
| UIHAE (DS03) | 0.321958 | 0.382971 | 0.060241 | 0.290981 | 0.203296 | 0.044005 | 0.261724 |

UIHAE 测试 MAPE 为 64.932706%，与 MAE 分列。U13 的末值高于首值；六机首末差均值 0.159414、绝对差均值 0.189458、末值总体标准差 0.253962。UIHAE 的测试误差高于三个较强对照，尽管窗口重构明显改善。该结果对应本次窗口聚合、固定预算与公共 DS03 协议。

### C. 冻结表征和工况诊断

复用 Phase 2 的 float64 fit-only StandardScaler 和带截距 OLS。Ridge 从相同七值网格按 val RMSE 选取，平局取较大 alpha，保留 fit 权重。全部使用相同 516/147/438 条及 7/2/6 台设备。fit/val/test 的航程类别 1/2/3 分别有 2/4/1、1/0/1、2/1/3 台。只有六台 test 设备，且同机 flight 相关。

| 表征 | 维数／OLS 秩 | OLS R² / MAE / RMSE | Ridge alpha | Ridge R² / MAE / RMSE |
| --- | ---: | --- | ---: | --- |
| KGLD `mu_d` | 2 / 2 | 0.944792 / 0.047401 / 0.058045 | 10 | 0.946103 / 0.046248 / 0.057351 |
| KGLD `mu_c` | 8 / 8 | 0.244422 / 0.157699 / 0.214734 | 0.001 | 0.244420 / 0.157699 / 0.214734 |
| H-CDE 慢 | 5 / 5 | 0.454061 / 0.141781 / 0.182529 | 1 | 0.513956 / 0.134138 / 0.172226 |
| H-CDE 快 | 10 / 10 | 0.430423 / 0.138756 / 0.186439 | 10 | 0.463031 / 0.135446 / 0.181024 |
| Proposal-C Z | 1 / 1 | 0.844079 / 0.081266 / 0.097547 | 100 | 0.856721 / 0.076394 / 0.093509 |
| Contrastive HI 编码 | 10 / 10 | 0.316170 / 0.156947 / 0.204284 | 0.1 | 0.311654 / 0.155942 / 0.204958 |

Contrastive HI 的 OC-SVM 标量即使在 fit 设备拟合 OLS，test R² 仍为 −0.001888（MAE 0.183753）。冻结向量 R² 达 0.316170，说明该向量中可线性读出部分健康信息，当前 OC-SVM 方向未充分利用。旧模型均从原权重重载，KGLD 和 Proposal-C 哈希见 Phase 1，Contrastive HI 哈希见 Phase 2。KGLD `mu_d` 的 OLS 逐 flight 与 Phase 2 完全一致，Proposal-C 最大绝对差 `3.73e-7`（本次 CPU 2 线程，Phase 2 用 4 线程，未隔离差异来源）。六组输出按命令顺序位于 `runs/probe/revision_v3`，耗时 5.13 / 5.33 / 45.31 / 20.88 / 51.09 / 5.35 秒。

工况目标为整段缓存中每条 flight 有效步的 W 均值，使用 dev 全局标准化坐标。KGLD `mu_d` 直接读 X/mask，工况仍可通过传感器体现；`mu_c` 还通过 FiLM 直接接收描述符 u，包含截断前各 W 的均值、标准差及航程类别。H-CDE 慢路径直接输入 X/W 均值及 cycle 时间；快路径直接输入当前 W 轨迹和入航慢状态。HI 仅在冻结后的诊断中使用。

| fit-only OLS 输入 | 高度 test R² | Mach test R² | TRA test R² | T2 test R² |
| --- | ---: | ---: | ---: | ---: |
| 参考 HI | −0.034011 | −0.004192 | −0.013506 | −0.050873 |
| `mu_d` | 0.187321 | 0.170515 | 0.102799 | 0.178238 |
| HI + `mu_d` | 0.246615 | 0.232702 | 0.171072 | 0.232063 |
| `mu_c` | 0.957340 | 0.902114 | 0.916175 | 0.961659 |
| HI + `mu_c` | 0.956263 | 0.905725 | 0.919928 | 0.960804 |
| H-CDE 慢 | 0.453823 | 0.369969 | 0.429835 | 0.458236 |
| HI + H-CDE 慢 | 0.417259 | 0.339133 | 0.406471 | 0.421519 |
| H-CDE 快 | 0.949758 | 0.819616 | 0.857246 | 0.950934 |
| HI + H-CDE 快 | 0.949759 | 0.819543 | 0.856992 | 0.950969 |

相对 HI-only，`mu_d` 的四项增量为 0.280626 / 0.236895 / 0.184578 / 0.282936，H-CDE 慢状态为 0.451270 / 0.343325 / 0.419977 / 0.472391。直接读取工况的 `mu_c` 和快状态增量更高，分别为 0.990274 / 0.909918 / 0.933434 / 1.011677 和 0.983770 / 0.823736 / 0.870498 / 1.001841。个别增量超过 1 源于 HI-only 的负 R²。以参考 HI 为协变量后，两种退化表征仍有工况信息。比较受输入可见性、线性模型、离线标准化、单次训练与测试机数量限制，不能据此断言统计独立。完整预测与系数保存于 `runs/analysis/revision_v3_cross`，耗时 5.95 秒。

### D. 验证与复算

- 正式训练前，两种入口各用真实 DS03 缓存完成一次 CPU 更新。合成无标签训练、重载与评估在正式训练后补齐。合成测试核对 RK4 的常向量场积分、mask、更晚飞行扰动、设备重置、快过程预测时序、有限梯度、重载、GFU 门两端、逐设备 Pearson 正负和常数情况、批覆盖与 flight 均值。测试先发现双精度重采样的插值权重类型不匹配，已修正，正式 float32 路径等价。首轮全量测试暴露旧结构消融探测重绑函数丢失关键字默认值，已改用可选位置参数并复跑。
- 完整 unittest 最终复跑 103 通过、0 失败、0 跳过，耗时 139.977 秒。训练与 UIHAE 评估在 RTX 3090（宿主 GPU 0），冻结探测在 CPU。Python 3.11.15、PyTorch 2.5.1+cu121、CUDA 12.1、cuDNN 9.1、NumPy 2.4.6、SciPy 1.17.1、pandas 3.0.3、scikit-learn 1.9.1、h5py 3.16.0。正式命令用 `CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2`，CPU 测试用 `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v`。
- 正式 H-CDE 权重在 CPU 独立重载，438 条 test 的两组特征与保存值逐元素一致。将所有无效步替换为 NaN，输出逐元素不变；改动 U10 最晚 flight 的有效数据，其他 flight 的预测及表征逐元素不变。UIHAE 独立核对 U10 cycle 9、U13 cycle 54（各 1,274 窗），改写 W 时编码逐元素一致，按正式 CUDA 批边界独立计算的 flight 均值与保存分数完全相同。CPU 单 flight 核对与正式 CUDA 数值最大绝对差为 `2.11e-4`，未分离设备内核和批型影响。
- CSV 共 312 行、52 组，每组 U10–15 的样本数为 66/59/93/77/76/67。分组累加 `n`、`AE`、`SE`、`Y`、`YY`，用 `AE/n`、`sqrt(SE/n)`、`1−SE/(YY−Y²/n)` 重算 MAE/RMSE/R²。UIHAE 的公共 HI 和标量再探测用 `scaled_hi` 和 `hi` 区分。按相同目标相减可得增量 R²。首末值和逐机 Mon、带符号 Tren、MI 支持复算 UIHAE 的轨迹指标。已从 CSV 与逐 flight 预测独立复算并和 JSON 对照，探测容差 `2e-13`、公共 HI 指标 `2e-15`。服务器保留权重、配置、训练历史、完整预测和拟合参数。

## Phase 2 交付记录

**Phase 2 · 已交付部分通过，UIHAE 在 Phase 3 补齐。** 起始提交 `8236b99bbfac25527f6d368cded0dab27315cbc4`。完成一项近期原生 HI 方法的 DS03 GPU 训练、五项 HI 统一重评和三组冻结表征复核。UIHAE 的方法来源仍不足。逐机复算数据见 [PHASE2_TEST_AGGREGATES.csv](PHASE2_TEST_AGGREGATES.csv)。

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
