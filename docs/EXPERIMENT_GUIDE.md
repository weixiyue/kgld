# KGLD 实验管理指南

从项目根目录运行命令。先确定训练来源和版本，给新结果分配尚不存在的目录。下文示例相互独立，路径已占用时手动换版本。所有正式训练都需要对应的原始数据和依赖。完整命令与算法说明见 [README](../README.md)。

## 目录和版本

| 任务 | 入口 | 新结果示例 |
| --- | --- | --- |
| KGLD、VAE、cVAE 训练 | `train.py` | `runs/training/kgld/v1/` |
| 对比模型训练 | `experiments/baselines/` | `runs/training/proposal_cnn_c/v1_seed42/` |
| 超参数试验 | 对应模型的训练入口 | `runs/tuning/kgld/trial_01/` |
| 主实验表、批量重评 | `experiments/comparison/` | `runs/comparison/main_v1/` |
| 损失、结构和解码器消融 | `experiments/ablation/` | `runs/ablation/knowledge/v1/` |
| 冻结表征的有监督探测 | `experiments/probe/` | `runs/probe/comparison/v1/` |
| 潜变量和工况分析 | `experiments/analysis/` | `runs/analysis/latent/v1/` |
| 最终论文图片 | `experiments/plot/` | `runs/figures/latent/v1/` |

每次训练使用 `runs/training/<method>/<run_id>/`。按方法区分 `kgld`、`vae`、`cvae`、`ocald`、`proposal_cnn_c`、`residual_a` 和 `residual_b` 等。版本可以使用 `v1`、`v2`。只有实际训练种子为 42 时才使用 `v1_seed42`。KGLD CLI 读取 `experiment.seed`，也接受一致的 `training.seed`。未指定训练种子时保留未知状态。划分种子和采样种子单独记录。

通过训练的 `--run-dir`、其他实验的 `--output-dir` 或对比清单的 `output_dir` 指定目标。未传训练目录时仍沿用 `runs/<配置文件名去掉扩展名>`。输出版本由研究者明确选择，禁止覆盖既有产物。绘图前也要检查目标文件前缀是否已使用。

## 正式训练与调参

主模型使用 `config/kgld.yaml`。对比模型独立配置放在 `config/baselines/`。可先预处理，也可由训练入口按需准备缓存。

```bash
python -m utils.preprocess --config config/kgld.yaml
python train.py --config config/kgld.yaml --run-dir runs/training/kgld/v1
python -m experiments.baselines.train_proposal_cnn \
  --config config/baselines/proposal_cnn_c.yaml \
  --run-dir runs/training/proposal_cnn_c/v1_seed42 --device cuda
```

新增对比模型时，在 `models/` 实现模型，接入 `build_model()`、`get_method_name()` 和普通 flight 推理。按需增加表征接口和独立训练脚本，复用实验工具，补充合成数据测试。详见[模型接入指南](ADDING_BASELINE.md)。

调参时每个组合在 `config/tuning/` 使用完整独立 YAML，保存到独立试验目录。记录选择依据和实际种子，不用测试集指标选模。确定正式方案后，另存正式配置和运行目录。

```bash
python train.py --config config/tuning/kgld_tuning.yaml \
  --run-dir runs/tuning/kgld/trial_01
```

### 单次运行与追溯

| 文件 | 核对内容 |
| --- | --- |
| `config.yaml` | 生效配置、来源、训练与验证设备、缓存、随机种子及运行目录 |
| `history.csv` | 逐轮损失、学习率及各实验的审计字段 |
| `best.pt` | 权重、优化器状态、选中轮次和模型专属状态。按实际选模策略解释文件名 |
| `metrics.json` | 完整 dev/test 指标、缩放参数、参考标签、协议版本和 checkpoint 来源 |
| `scores.csv` | 按 split、unit、cycle 定位的原始分数、HI、参考 HI 和 RUL |
| `hi_curves_dev.png`、`hi_curves_test.png` | 标准评估曲线，W-summary 改为两组共同绘图 |

OCALD 两阶段训练另存 `representation.pt`。Residual 使用 checkpoint 内的 PCA 和方向状态。保留所有专属文件及阶段报告。

独立重评使用训练快照。未传 `--checkpoint` 时，评估器从快照的 `run_dir` 查找 `best.pt`，缺少该字段时按 `runs/<配置文件名去掉扩展名>/best.pt` 查找。对历史运行建议明确传入以下两条来源路径。

```bash
python evaluate.py --config runs/kgld/config.yaml --checkpoint runs/kgld/best.pt \
  --output-dir runs/comparison/kgld_check_v1 --device cpu
```

## 主实验与论文来源

在 [主实验清单](../config/comparison/main.yaml) 的 `runs` 中按论文顺序添加显示名称和已完成训练目录。例如完成上面的新训练后，可加入以下条目。

```yaml
- name: KGLD-v1
  path: runs/training/kgld/v1
```

名称和来源都要唯一。清单相对路径从项目根目录解析。清单含论文四组来源及探索项 `test-kgld`，用途见[任务计划](PROJECT_STATUS.md)。已有输出目录时使用新版本。先核对 dry-run 列表，再正式执行。

```bash
python -m experiments.comparison.run_comparison --config config/comparison/main.yaml \
  --output-dir runs/comparison/revision_v1 --dry-run
python -m experiments.comparison.run_comparison --config config/comparison/main.yaml \
  --output-dir runs/comparison/revision_v1 --device cpu
```

从 `main_results.csv` 的方法和运行名称查找 `manifest.yaml`、`summary.json` 中的来源和实际评估子目录。确认无失败或跳过。检查该目录的 `metrics.json` 中 `metadata.checkpoint` 的路径、epoch、SHA256 及 `metadata.protocol_version`，对照源目录快照、训练历史和 `best.pt`。例如用 `sha256sum runs/kgld/best.pt` 比较文件摘要。同名目录可能带编号，以摘要记录为准。递归盘点可用 `experiments.comparison.reevaluate_runs`，正式论文表使用显式清单。

## 消融与 Linear Probe

损失和知识消融从 `config/kgld.yaml` 动态生成变体。分别运行以下检查，正式训练去掉 `--dry-run`。损失消融查看 `loss_ablation.csv` 和 `checkpoint_reports.json`，知识消融查看 `comparison.csv`。知识结构 checkpoint 使用专属加载器。W-summary 入口使用历史成对配置，直接执行将训练两组，检查 `paired_audit` 和 `false_minus_true`。

```bash
python -m experiments.ablation.run_loss_ablation --output-dir runs/ablation/loss/v1 --seed 42 --dry-run
python -m experiments.ablation.run_knowledge_ablation --output-dir runs/ablation/knowledge/v1 --seed 42 --dry-run
python -m experiments.ablation.run_w_summary_ablation --output-dir runs/ablation/w_summary/v1 --device cpu
```

探测入口冻结已有模型，按训练设备拟合线性回归。报告独立于无监督主表。批量 dry-run 会读取 checkpoint 和已有缓存，执行前核实来源。

```bash
python -m experiments.probe.evaluate_linear_probe --config runs/kgld/config.yaml \
  --checkpoint runs/kgld/best.pt --output-dir runs/probe/kgld/v1 --device cpu
python -m experiments.probe.run_linear_probe_comparison \
  --run-dirs runs/kgld runs/proposal_cnn_c --output-dir runs/probe/comparison/v1 --dry-run
python -m experiments.probe.run_knowledge_ablation_linear_probe \
  --run-dirs runs/kgld runs/knowledge_ablation/no_prior runs/knowledge_ablation/no_film \
  runs/knowledge_ablation/no_prior_no_film --output-dir runs/probe/knowledge_ablation/v1 --dry-run
```

## 潜变量和图片

两条潜变量分析命令使用同一个已确认的 KGLD checkpoint。后续命令显式传入同版本上游目录。默认输入仍指向原有分析目录。

```bash
python -m experiments.analysis.visualize_kgld_latent --config runs/kgld/config.yaml \
  --checkpoint runs/kgld/best.pt --output-dir runs/analysis/latent/v1 --device cpu
python -m experiments.analysis.visualize_latent_flight_category --config runs/kgld/config.yaml \
  --checkpoint runs/kgld/best.pt --output-dir runs/analysis/flight_category/v1 --device cpu
python -m experiments.analysis.visualize_continuous_conditions \
  --latent-dir runs/analysis/flight_category/v1 --output-dir runs/analysis/continuous_conditions/v1
python -m experiments.plot.plot_latent_summary --health-dir runs/analysis/latent/v1 \
  --operating-dir runs/analysis/flight_category/v1 --output-dir runs/figures/latent/v1
```

三个分析入口可加 `--no-plot` 保留特征、投影、拟合参数、色条范围和来源信息，省去诊断图。已有导出可独立重绘，详见[论文图片指南](FIGURE_GUIDE.md)。

```bash
python -m experiments.plot.plot_latent_flight_category --input-dir runs/analysis/flight_category/v1 --output-dir runs/figures/latent/v1
python -m experiments.plot.plot_continuous_conditions --input-dir runs/analysis/continuous_conditions/v1 --output-dir runs/figures/latent/v1
```

每个图片前缀对应 PDF、PNG 与 `.meta.json` 来源记录。最终图片按用途分到 `runs/figures/{main,ablation,latent,supplementary}/<版本>/`。四模型 HI 绘图的 `--output` 是文件前缀，示例见 [README](../README.md#主实验-hi-对比图)。

## 历史路径与迁移

下表只说明新运行应放的位置。既有结果原位保留，不能从旧目录名推断训练种子、版本或最优性。

| 已有目录（相对 `runs/`） | 同用途的新输出 |
| --- | --- |
| `kgld/`、`proposal_cnn_c/` | `training/<method>/<run_id>/` |
| `residual_a_short_window/`、`residual_b_short_window/` | `training/residual_a/<run_id>/`、`training/residual_b/<run_id>/`，由快照确认输入模式 |
| `kgld_tuning/` | `tuning/kgld/<trial>/` |
| `main_results/`、`comparison/main_v1/` | `comparison/<新版本>/`，区分扫描重评与清单主表 |
| `loss_ablation/`、`knowledge_ablation/` | `ablation/loss/<版本>/`、`ablation/knowledge/<版本>/` |
| `linear_probe_comparison/`、`knowledge_ablation_linear_prob/` | `probe/comparison/<版本>/`、`probe/knowledge_ablation/<版本>/` |
| `kgld_latent_visualization/`、`kgld_latent_flight_category/`、`kgld_continuous_conditions/` | `analysis/{latent,flight_category,continuous_conditions}/<版本>/` |
| `kgld_latent_summary/` | `figures/latent/<版本>/` |

知识消融探测模块和测试文件已改用 `linear_probe`，现有报告文件名仍使用 `knowledge_ablation_linear_prob.csv` 和 `.md`。历史快照里的 loader 字符串仅作来源记录。当前代码显式导入专属加载函数，无需改写旧快照。

迁移前 `config/history/` 缺失。提交 `32a65f5` 删除了历史配置。本次从其父提交 `3cbafb0` 按原路径原样恢复仍有依赖的八份 YAML，包括 `ocald_original`、`ocald_joint`、`ocald_joint_decoder_w`、`residual_a`、`residual_b`、`exp_tuning_mono_weight`、`exp_tuning_mono_weight_w_summary_seed42` 和 `exp_tuning_mono_weight_no_w_summary_seed42`。未恢复无当前引用的其他历史文件。

## 文件迁移对照

左列仅用于识别旧记录。历史快照中的源配置路径保持原样。

| 旧文件 | 当前文件 |
| --- | --- |
| `experiments/train_ocald.py` | `experiments/baselines/train_ocald.py` |
| `experiments/train_proposal_cnn.py` | `experiments/baselines/train_proposal_cnn.py` |
| `experiments/train_residual.py` | `experiments/baselines/train_residual.py` |
| `experiments/reevaluate_runs.py` | `experiments/comparison/reevaluate_runs.py` |
| `experiments/run_comparison.py` | `experiments/comparison/run_comparison.py` |
| `experiments/run_loss_ablation.py` | `experiments/ablation/run_loss_ablation.py` |
| `experiments/run_knowledge_ablation.py` | `experiments/ablation/run_knowledge_ablation.py` |
| `experiments/run_w_summary_ablation.py` | `experiments/ablation/run_w_summary_ablation.py` |
| `experiments/evaluate_linear_probe.py` | `experiments/probe/evaluate_linear_probe.py` |
| `experiments/run_linear_probe_comparison.py` | `experiments/probe/run_linear_probe_comparison.py` |
| `experiments/run_knowledge_ablation_linear_prob.py` | `experiments/probe/run_knowledge_ablation_linear_probe.py` |
| `experiments/visualize_kgld_latent.py` | `experiments/analysis/visualize_kgld_latent.py` |
| `experiments/visualize_continuous_conditions.py` | `experiments/analysis/visualize_continuous_conditions.py` |
| `experiments/visualize_latent_flight_category.py` | `experiments/analysis/visualize_latent_flight_category.py` |
| `config/proposal_cnn_c.yaml` | `config/baselines/proposal_cnn_c.yaml` |
| `config/residual_a_short_window.yaml` | `config/baselines/residual_a_short_window.yaml` |
| `config/residual_b_short_window.yaml` | `config/baselines/residual_b_short_window.yaml` |
| `tests/test_knowledge_ablation_linear_prob.py` | `tests/test_knowledge_ablation_linear_probe.py` |

## 实验命令对照

下表列出命令前缀。保留原有参数，三份已迁移 YAML 的 `--config` 路径按上表更新。
`train.py`、`evaluate.py`、`utils.preprocess` 和两个 `experiments.plot` 入口保持原路径。

| 旧命令前缀（仅识别历史记录） | 当前命令前缀 |
| --- | --- |
| `python -m experiments.train_ocald` | `python -m experiments.baselines.train_ocald` |
| `python -m experiments.train_proposal_cnn` | `python -m experiments.baselines.train_proposal_cnn` |
| `python -m experiments.train_residual` | `python -m experiments.baselines.train_residual` |
| `python -m experiments.reevaluate_runs` | `python -m experiments.comparison.reevaluate_runs` |
| `python -m experiments.run_comparison` | `python -m experiments.comparison.run_comparison` |
| `python -m experiments.run_loss_ablation` | `python -m experiments.ablation.run_loss_ablation` |
| `python -m experiments.run_knowledge_ablation` | `python -m experiments.ablation.run_knowledge_ablation` |
| `python -m experiments.run_w_summary_ablation` | `python -m experiments.ablation.run_w_summary_ablation` |
| `python -m experiments.evaluate_linear_probe` | `python -m experiments.probe.evaluate_linear_probe` |
| `python -m experiments.run_linear_probe_comparison` | `python -m experiments.probe.run_linear_probe_comparison` |
| `python -m experiments.run_knowledge_ablation_linear_prob` | `python -m experiments.probe.run_knowledge_ablation_linear_probe` |
| `python -m experiments.visualize_kgld_latent` | `python -m experiments.analysis.visualize_kgld_latent` |
| `python -m experiments.visualize_continuous_conditions` | `python -m experiments.analysis.visualize_continuous_conditions` |
| `python -m experiments.visualize_latent_flight_category` | `python -m experiments.analysis.visualize_latent_flight_category` |

## 第五阶段项目目录树

仅列项目文件，省略 Git 内部文件、工具缓存、数据内容及运行目录内部产物。

```text
.
├── .gitignore
├── AGENTS.md
├── EXPERIMENT_LOG.md
├── README.md
├── config/
│   ├── baselines/
│   │   ├── proposal_cnn_c.yaml
│   │   ├── residual_a_short_window.yaml
│   │   └── residual_b_short_window.yaml
│   ├── comparison/
│   │   └── main.yaml
│   ├── history/
│   │   ├── exp_tuning_mono_weight.yaml
│   │   ├── exp_tuning_mono_weight_no_w_summary_seed42.yaml
│   │   ├── exp_tuning_mono_weight_w_summary_seed42.yaml
│   │   ├── ocald_joint.yaml
│   │   ├── ocald_joint_decoder_w.yaml
│   │   ├── ocald_original.yaml
│   │   ├── residual_a.yaml
│   │   └── residual_b.yaml
│   ├── kgld.yaml
│   └── tuning/
│       └── kgld_tuning.yaml
├── data/
│   ├── processed/
│   └── raw/  # 符号链接
├── dataset.py
├── docs/
│   ├── ADDING_BASELINE.md
│   ├── CODE_WALKTHROUGH.md
│   ├── DEV_REPORT.md
│   ├── EVALUATION_VERIFICATION.md
│   ├── EXPERIMENT_GUIDE.md
│   ├── HI_METRICS.md
│   ├── OC_iVAE_model_design.md
│   └── PROJECT_STATUS.md
├── evaluate.py
├── experiments/
│   ├── __init__.py
│   ├── ablation/
│   │   ├── __init__.py
│   │   ├── run_knowledge_ablation.py
│   │   ├── run_loss_ablation.py
│   │   └── run_w_summary_ablation.py
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── visualize_continuous_conditions.py
│   │   ├── visualize_kgld_latent.py
│   │   └── visualize_latent_flight_category.py
│   ├── baselines/
│   │   ├── __init__.py
│   │   ├── train_ocald.py
│   │   ├── train_proposal_cnn.py
│   │   └── train_residual.py
│   ├── comparison/
│   │   ├── __init__.py
│   │   ├── reevaluate_runs.py
│   │   └── run_comparison.py
│   ├── plot/
│   │   ├── __init__.py
│   │   ├── plot_hi_comparison.py
│   │   └── plot_latent_summary.py
│   └── probe/
│       ├── __init__.py
│       ├── evaluate_linear_probe.py
│       ├── run_knowledge_ablation_linear_probe.py
│       └── run_linear_probe_comparison.py
├── models/
│   ├── __init__.py
│   ├── inference.py
│   ├── kgld.py
│   ├── ocald.py
│   ├── proposal_cnn.py
│   ├── residual.py
│   ├── tcn.py
│   └── vae.py
├── requirements.txt
├── runs/
├── tests/
│   ├── test_ablation_utils.py
│   ├── test_checkpoint_compatibility.py
│   ├── test_comparison.py
│   ├── test_continuous_conditions.py
│   ├── test_experiment_smoke.py
│   ├── test_experiment_utils.py
│   ├── test_kgld_latent_visualization.py
│   ├── test_knowledge_ablation.py
│   ├── test_knowledge_ablation_linear_probe.py
│   ├── test_latent_flight_category.py
│   ├── test_latent_summary.py
│   ├── test_linear_probe.py
│   ├── test_linear_probe_comparison.py
│   ├── test_loss_ablation.py
│   ├── test_metrics.py
│   ├── test_migrated_models.py
│   ├── test_model_inference.py
│   ├── test_project_structure.py
│   ├── test_reevaluate_runs.py
│   ├── test_residual_windows.py
│   └── test_shared_evaluation.py
├── train.py
└── utils/
    ├── __init__.py
    ├── ablation.py
    ├── checkpoint.py
    ├── experiment.py
    ├── linear_probe.py
    ├── losses.py
    ├── metrics.py
    ├── optimizers.py
    └── preprocess.py
```
