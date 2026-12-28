# KGLD 论文修订与实验交接

**2026-12-28 · Phase 1 已发布，待 Codex 执行。仅执行当前阶段。** 基线代码 [63d530e](https://github.com/weixiyue/kgld/tree/63d530ef6b9cb0f49db01e3174880eda34e024f8)，该版本的[历史重构记录](https://github.com/weixiyue/kgld/blob/63d530ef6b9cb0f49db01e3174880eda34e024f8/docs/PROJECT_STATUS.md)可追溯。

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

**Phase 1 · 待执行。** Codex 在此填写结果，完成后改为“待验收”或“部分完成”，同步更新页首。ChatGPT 验收后再更新阶段表及下一批执行范围。
