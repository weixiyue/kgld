# KGLD 论文修订与实验交接

**2026-12-28 · Phase 1 已交付，待验收。仅执行当前阶段。** 基线代码 [63d530e](https://github.com/weixiyue/kgld/tree/63d530ef6b9cb0f49db01e3174880eda34e024f8)，该版本的[历史重构记录](https://github.com/weixiyue/kgld/blob/63d530ef6b9cb0f49db01e3174880eda34e024f8/docs/PROJECT_STATUS.md)可追溯。

目标是补足 2025–2026 年对比，分别检验无标签标量 HI 和冻结表征能否恢复健康状态。每阶段一次提交交接，性能高低不作为通过条件。

## 协作约定

- 用户让 Codex 执行当前阶段时，先读 [AGENTS.md](../AGENTS.md) 和本页。检查工作区，安全快进同步 main，记录起始 SHA，简报计划后按用户授权执行。保留本地未提交工作。遇到分叉或冲突不强推、不重置。
- Codex 在同一阶段自行完成实现、测试、实测与修复，不逐项等待验收。结束时更新本页末尾的交付记录，只提交相关变更，推送到 main，回复提交 SHA、结果与阻塞项。无权推送时明确说明。不要自行发布下一阶段。
- 用户告知已推送后，ChatGPT 比对起止 SHA，检查实现、测试、数值与产物来源，在本页记录验收结论、必要修复并发布下一阶段。缺少服务器证据的结论保留为未验证。仅重大协议错误或关键产物缺失阻止进入下一阶段。
- 沿用 [接入指南](ADDING_BASELINE.md) 和 [运行目录规范](EXPERIMENT_GUIDE.md)。不引入注册表、通用 Trainer、额外调度器或整套外部仓库。已有入口增量修改，模型专用逻辑就近放置。原始数据、缓存、权重、日志及完整 runs 留在服务器。公开仓库不提交机器绝对路径、凭据或原始数据。

## 阶段安排

| 阶段 | 交付与验收重点 | 状态 |
| --- | --- | --- |
| 1 | DS03 论文基线核验 + NeurIPS 2025 Frame Projections 真实训练与线性探测 | 当前 |
| 2 | 同任务 HI 对比。优先 UIHAE，再选 Contrastive HI 或 DTC-VAE。核验原文、代码及监督条件，完成可比模型的 DS03 训练和统一重评 | 待发布 |
| 3 | H-CDE 慢状态与 KGLD 交叉探测，视原文可得性加入 DCD-VAE。比较相同健康水平下的额外工况信息 | 待发布 |
| 4 | 固定 FiLM 比较双分支先验的四种组合，补工况不变对照、逐设备误差与关键模型多种子实验 | 待发布 |
| 5 | 核验电池代码来源、容量标定和 ID/OOD 划分后迁移核心方法。按证据决定 DS03 留一工况实验，汇总论文表图及限制 | 待发布 |

后续候选与依据：[UIHAE](https://doi.org/10.1016/j.measurement.2026.120571)、[Contrastive HI](https://doi.org/10.1109/TR.2024.3397394)、[H-CDE 源码](https://github.com/EPFL-IMOS/hcde/tree/b5cfa1e069bd824ad65fc0ad427dd0e828ebf936)、[DCD-VAE](https://doi.org/10.1016/j.ress.2024.110653)。H-CDE 原文采用 DS01 短航程，迁移 DS03 须报告改动。UIHAE 仅比较 HI 模块，缺少可靠细节时不凭摘要实现。当前 main 无电池入口，不据此推断服务器没有电池代码。

## Phase 1 执行范围

### A. 固定参照结果

1. 从 [清单](../config/comparison/main.yaml) 中逐一核对 config.yaml、best.pt、实际 epoch、训练与划分种子、输入模式及参考 HI。论文四行依次为 KGLD、Proposal-C（Hybrid AE）、Residual-A（AE）、Residual-B（Regression）。第五项 test-kgld 独立标作探索，不能替换 KGLD。缺失的探索项不阻塞。严禁按 test 分数反选运行。
2. 比较运行快照和当前默认值。默认 kgld.yaml 为 100 轮，README 的历史可视化提到 epoch 198。查实论文权重对应的训练预算、beta_c、lambda_spearman 及 decoder_use_W_summary。若启用，记录解码器实际拼接 8 维工况摘要与论文式 (12) 的差异。核实 models/inference.py 的完整 forward 与只取退化分支在计算依赖上的区别。本阶段不改旧模型、默认 YAML、损失、归一化、指标或选模。
3. 从 utils/preprocess.py、dataset.py 及实际缓存确认设备和 flight 键。论文预期 train 为 1/2/3/4/5/7/8，val 为 6/9，test 为 10–15。历史 fit/val/test 分别 516/147/438 条，逐项核实，禁止硬编码替代检查。记录 X 按设备统计是否使用测试机全轨迹、W 和长度统计来源。沿用现有离线协议，不据此声称严格在线。
4. 用已有权重重评，先 dry-run 再实跑。示例在仓库根执行，目录已存在就换新版本。缺权重时报告缺项，继续其余可执行工作，禁止补训旧模型或覆盖旧结果。

```bash
python -m experiments.comparison.run_comparison --config config/comparison/main.yaml --output-dir runs/comparison/revision_v1 --dry-run
python -m experiments.comparison.run_comparison --config config/comparison/main.yaml --output-dir runs/comparison/revision_v1 --device cuda
python -m experiments.probe.run_linear_probe_comparison --run-dirs runs/kgld runs/proposal_cnn_c --output-dir runs/probe/revision_v1 --device cuda
```

检查 summary.json 和 comparison_summary.json 每项状态，退出码不能替代检查。核对论文 Table II 的 test MAE/RMSE（KGLD 0.036/0.049，Hybrid AE 0.072/0.092，A 0.086/0.113，B 0.300/0.356）及 Table V 表征 R²（0.945/0.844）。按论文精度对照，差异追溯至配置、权重、数据、参考值或指标。无法归因时标明未解，禁止改分数或按目标调参。

### B. 交付一个真实新基线

[NeurIPS 2025 论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b05616c9f202380cd3075ddabb6bf86d-Abstract-Conference.html) · [官方实现固定版本](https://github.com/eth-siplab/Learning-with-FrameProjections/tree/4461e916a107e7a64003286e72c866c62c647ba3)

- 对照论文与上游实际训练入口，记录采用的变体、对应文件/函数、投影参数、损失、推理特征和 DS03 适配。核实授权，避免复制未获许可的代码。保留 Fourier/Gabor 多视图、跨域实例对比与表征映射机制。不能用普通 FFT 特征或其他对比损失冒充原方法。若来源无法核实，交付 A 和已验证部分，注明限制。
- 使用与 KGLD 同一批 DS03 flight 的传感器 X，处理有效 mask、截断和补齐。说明长度、通道、窗口和聚合策略，防止 padding 被作为有效信号。最终每个 (unit, cycle) 唯一一行。仅 train 预训练，按预定末轮或无标签 val 目标选模。不得用 HI、RUL、test 或下游探测分数选模型。
- 推荐一个 models/ 模型文件、一个 config/baselines/ 独立 YAML、一个 experiments/baselines/ 入口。复用 utils/experiment.py、utils/checkpoint.py 和现有数据接口。若依赖确实需要新增才改 requirements.txt。README 补可复制的训练、重载和探测命令。
- 仅进入冻结表征表。现有批量探测只支持部分模型，utils/linear_probe.py 默认还要求 hi 列。最小改动复用其设备划分、键校验、StandardScaler + OLS 和指标计算，允许仅拟合 representation，保持旧路径及输出兼容。严禁伪造 HI 列、改动无监督主表或将有标签回归输出作为原生 HI。仅 fit 设备拟合，报告特征维数、秩、test R²/MAE/RMSE。
- 先做合成数据短测。具备 DS03、参考 HI 和可用 GPU 后，当前阶段只安排新模型 seed 42 一次正式训练，提前固定预算并保存配置，不扫参。输出建议 runs/training/frame_projections/v1_seed42 和 runs/probe/frame_projections/v1。保留 checkpoint 和重载后的测试结果。缺真实环境时完成可执行的实现与测试并标记部分完成，不能把 smoke 当论文结果。

### C. 一次验收

- 运行 `python -m unittest discover -s tests -v`，报告实际通过、失败、跳过数。覆盖投影/损失数值对照、有效长度与掩码、有限梯度、重载后特征一致、冻结无更新、仅 fit 拟合及老模型回归。尽量扩展已有测试。至少核对一个固定小样本与上游实现或独立公式的误差。
- 提交本页简报和至多一份小型汇总 CSV（可选，放 docs/）。列明每个方法的来源、状态、相对运行路径、实际种子、epoch、checkpoint SHA-256、样本数、主表六指标或探测三指标。附各测试设备 n、绝对误差和、平方误差和，探测另附目标和及平方和，便于从 GitHub 复算总体 MAE、RMSE、R²。保留足够精度，明确误差对应的输出类型。全量预测及机器日志不入库。
- 记录起始 SHA、执行命令、环境、耗时、上游版本、适配差异、测试、异常和未验证事项。以 Git 提交历史定位交付 SHA。评审依据是可追溯性、无标签边界、数值正确和兼容性。真实训练缺失或论文来源不明时只作部分验收。

## 交付记录

**Phase 1 · 待验收。** 从 GitHub `main` 快进至 `974ee24768bfe3483e8b8a81934dd965da6dd292` 后执行。旧模型重评 5/5、旧表征探测 2/2，均无跳过或失败。Frame Projections 完成一次 seed 42 正式 GPU 训练、独立重载与冻结探测。验收材料包括本节和 [逐设备测试汇总](PHASE1_TEST_AGGREGATES.csv)。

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
