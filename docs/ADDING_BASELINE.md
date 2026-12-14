# 新增对比模型

本文以普通整段 flight 输入为例。下文的 LSTM-AE 和 `lstm_ae` 仅为命名示例，仓库未实现该模型。可运行的参考是 [Proposal-C 训练脚本](../experiments/baselines/train_proposal_cnn.py) 和[独立配置](../config/baselines/proposal_cnn_c.yaml)。

## 先确定接入范围

| 文件 | 需要完成的工作 |
| --- | --- |
| `models/<模型>.py` | 实现网络、模型专用计算和必要组件 |
| `models/__init__.py` | 在 `build_model` 中构建模型，在 `get_method_name` 中返回默认名称 |
| `models/inference.py` | 增加原始 HI 分支及 `score_description`，按需增加表征分支 |
| `config/baselines/<实验>.yaml` | 独立记录模型、数据、训练和评估设置 |
| `experiments/baselines/train_<模型>.py` | 为需要独立训练流程的模型编写入口 |
| `tests/` 和 `README.md` | 增加数值、重载和烟雾测试，记录运行命令 |
| `config/comparison/main.yaml` | 已有训练产物且决定纳入论文主表时再添加 |

普通模型通常无需修改 `dataset.py`、`evaluate.py`、`utils/metrics.py`、`utils/linear_probe.py`、批量重评和主表脚本。Residual 有独立的残差、PCA、方向和窗口聚合过程，不能套用普通单批次 HI 接口。

## 模型、身份和配置

1. 在独立模块实现 `torch.nn.Module`。构造函数读取模型所需的参数，训练输出由模型自身决定。评估时必须能用同样的维度重建模型并严格加载参数。无需仿造 KGLD 的输出字典。
2. 在独立 YAML 顶层写明唯一的 `model_type`（例如 `lstm_ae`）。`get_model_type(config)` 已直接返回新类型，缺省和历史 `oc_ivae` 解析为 `kgld`。`experiment.baseline_type` 用于 KGLD 家族的 `vae` 和 `cvae`。
3. 显式导入模型类，在 `build_model(raw_config, model_config)` 的未知类型检查前按类型返回实例。在 `get_method_name(config)` 增加默认名称，例如 `LSTM-AE`。递归重评使用默认名称，主表清单可以单独命名。
4. 从参考 YAML 核对 `source`、`data`、`model`、`training`、`evaluation`，写出完整独立配置。记录真实来源和适配方式，按实验设置输入路径、划分、特征维度、随机种子和批大小。评估会把各配置节展开为一个字典传给构造函数，避免同名参数相互覆盖。

## 训练与 checkpoint

参考 `experiments/baselines/train_proposal_cnn.py`，用普通训练函数和命令行入口组织模型特有的采样、损失、优化和选模。无监督训练不使用参考 HI 或 RUL 做监督。可按下列顺序复用 `utils/experiment.py`。

1. 若实验采用末轮保存和固定划分，调用 `start_run(config_path, run_dir, model_type, device, smoke)` 取得配置、输出目录、训练集和验证集。它要求 `training.checkpoint_selection: last_epoch` 和 `training.split_seed: 42`，设置随机种子，记录实际设备、缓存、输入维度与设备划分。其他选模协议不能直接沿用这套末轮保存语义。
2. 补齐依赖数据的结构参数和实际生效的 smoke 限制，再用 `save_config(output, config)` 写入快照。用 `build_model(config, config['model'])` 构建模型，按实验训练，用 `append_history(output, row, first=first)` 记录实际损失、轮次和工作量。
3. 在最后一轮调用 `save_experiment_checkpoint(output / 'best.pt', model, optimizer, config, stage, epoch)`。传入真实阶段及已完成轮数。它保存模型和优化器状态、完整配置、模型类型、选择规则、随机种子、缓存路径和运行元数据。
4. 保持同目录 `config.yaml` 与 checkpoint 一致。`read_evaluation_checkpoint` 校验模型类型、结构和数据配置后采用保存的设置。`load_evaluation_model` 校验输入特征及缓存来源并严格加载权重。知识结构消融另有专用加载流程。

以下片段展示末轮保存入口的调用顺序。片段省略导入、模型专属配置和优化步骤。

```python
config, output, train, val = start_run(config_path, run_dir, model_type, device, smoke)
# 在此确定依赖数据的参数，例如固定输入长度。
save_config(output, config)
model = build_model(config, config['model']).to(device)
# 此处按模型协议创建 optimizer，确定 stage 并训练。
# 在循环内为每条记录调用 append_history，最后一轮完成后保存。
save_experiment_checkpoint(output / 'best.pt', model, optimizer, config, stage, epoch)
```

若选模或数据协议不同，按需组合 `utils/experiment.py` 中的 `load_training_config`、
`resolve_run_dir`、`create_run_dir`、`runtime_metadata(train, val, device)`、
`save_config` 和 `append_history`。目录只创建一次。记录来源 YAML 和实际种子，
从已有样本索引收集设备划分，避免为日志提前遍历 DataLoader。
在真实选模位置调用 `utils.checkpoint.save_training_checkpoint`，用关键字传入
`epoch`、`selection`、`seed` 和必要的模型专属字段。公共工具只负责保存。
实际训练种子未知时传 `None`。KGLD CLI 在模型初始化前读取 `experiment.seed`，
也支持一致的 `training.seed`，直接调用 `train_model` 时仍由调用方控制 RNG。

## 原始 HI 和可选表征

数据批次按顺序提供 `x, mask, u, W_seq, unit_id, cycle_id, label`。传感器和工况序列形状分别为 `[B,T,F]` 和 `[B,T,C]`，布尔 mask 为 `[B,T]`。调用方负责 `eval()` 与 `torch.no_grad()`。

- 在 `predict_health_score(model, x, mask, u, w, device)` 中显式判断模型类，将所需输入移到指定设备。返回形状 `[B]` 的确定性原始健康分数，方向为健康程度下降时分数下降。在 `score_description(model_type, window_mode)` 记录真实分数定义与符号。统一评估负责关联标签、用 dev 拟合缩放、应用到 test 和计算指标。
- 仅在表征定义明确时扩展 `extract_representation(model, x, mask, w, device)`。返回每个 flight 一行的 `[B,D]` 特征，保留维度顺序。不要在接口中额外做 PCA 或标准化。

| 模型 | 原始 HI | Linear Probe 表征 |
| --- | --- | --- |
| KGLD、VAE、cVAE 及知识消融 | 评估模式的 `hi_raw` | 退化分支均值 `mu_d` |
| OCALD | `health_score` 内部计算负的 HIHead 分数 | 有效步移至前缀后的 `mu_I` |
| Proposal-C | `encode(x)` 的标量 Z | Z 扩展为单列 |

支持表征提取不会自动加入论文实验。`experiments/probe/evaluate_linear_probe.py` 限制完整 flight 和可用模型类型，并记录表征描述。`experiments/probe/run_linear_probe_comparison.py` 另有变体、划分与 checkpoint 筛选。只有实验设计明确要求纳入新模型时，才相应调整这些规则和测试。

## 验证并加入主表

在临时目录生成小型合成数据，覆盖不同长度和 padding。参考 `tests/test_model_inference.py`，用同一实例在 CPU 评估模式下对照直接计算表达式，检查形状、dtype、设备和数值。参考 `tests/test_experiment_smoke.py`，执行少量训练步骤、保存并重载 checkpoint，检查完整 dev/test 键、分数一致性及标准产物。测试不要写入真实运行目录。

以下命令使用已有 Proposal-C 产物。执行时换成目标运行目录，并指定尚不存在的输出目录。

```bash
python evaluate.py --config runs/proposal_cnn_c/config.yaml \
  --checkpoint runs/proposal_cnn_c/best.pt \
  --output-dir runs/comparison/proposal_cnn_c_v1 --device cpu
```

确认 `metrics.json` 中的来源、分数描述和 test 指标后，在 `config/comparison/main.yaml` 的 `runs` 列表中按论文顺序添加一项。以下仅示例，路径应指向已有训练目录。

```yaml
- name: LSTM-AE
  path: runs/training/lstm_ae/v1
```

名称和来源路径各自唯一。相对路径从项目根目录解析。先检查清单，再用相同的新输出目录执行评估。

```bash
python -m experiments.comparison.run_comparison --dry-run --output-dir runs/comparison/main_v2
python -m experiments.comparison.run_comparison --device cpu --output-dir runs/comparison/main_v2
```

检查 `summary.json` 中的失败和跳过数量。只有成功运行会进入 CSV 和 Markdown 主表。
