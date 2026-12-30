# KGLD

在 N-CMAPSS 上学习无数值 HI/RUL 标签的健康指数。主模型为 [KGLD](models/kgld.py)，默认配置见 [config/kgld.yaml](config/kgld.yaml)。历史名称 OC-iVAE 的配置和权重仍可读取。

**论文修订与 Codex 交接统一使用 [任务计划与验收记录](docs/PROJECT_STATUS.md)。** 先读 [项目规范](AGENTS.md)，再按任务页当前阶段执行。旧实验日志只用于追溯。

| 目的 | 入口 |
| --- | --- |
| 理解数据、训练与推理 | [代码走读](docs/CODE_WALKTHROUGH.md) · [训练与评估](#训练与评估) |
| 接入新模型 | [接入指南](docs/ADDING_BASELINE.md) · [实验管理](docs/EXPERIMENT_GUIDE.md) |
| 比较无监督 HI | [主实验模型对比](#主实验模型对比) · [数据与评估协议](#数据与评估协议) |
| 比较冻结表征 | [批量线性探测](#批量线性探测对比) · [验证](#验证与文档) |

## 环境

历史验证环境为 Python 3.11.15、PyTorch 2.5.1+cu121，实际检查均使用 CPU。
[requirements.txt](requirements.txt) 固定已验证的运行依赖；Torch 固定发行版本 2.5.1，
CUDA wheel 的构建需与目标环境匹配。PyTables (`tables`) 用于 pandas 的 cycle-HI HDF 读取。

```bash
python -m pip install -r requirements.txt
```

依赖安装命令仅供环境准备；重构过程中没有安装或升级包，也未验证 GPU。
精确数值复现应保持同一依赖版本、数据、checkpoint、线程和随机状态。

## 目录

[实验管理指南](docs/EXPERIMENT_GUIDE.md) 说明配置选择、运行命名、历史来源和结果追溯。
从项目根目录用 `python -m experiments.<分类>.<模块>` 启动实验。

```text
train.py                       # 训练 CLI 和共享普通函数
evaluate.py                    # cycle 推理、标签关联、dev-only 缩放与导出
dataset.py                     # flight/window Dataset、unit/cycle 划分与 sampler
models/
    inference.py               # 批量 HI 和表征提取
    kgld.py                    # 模型装配、分支、FiLM、conditional prior、HI head
    tcn.py                     # causal encoder 与 non-causal decoder
    vae.py                     # 两个已有 baseline 的差异组件
    ocald.py                   # 原 8D I/C OCALD、padding 适配及模型专属损失
    proposal_cnn.py            # Proposal-C CNN 与 batch Pearson 约束
    residual.py                # Residual-A/B、磁盘残差、窗口 PCA/方向与 flight 聚合
    __init__.py                # 显式模型选择
utils/
    preprocess.py             # N-CMAPSS 数据处理
    losses.py                 # 重构、KL、HSIC、ranking、soft Spearman
    metrics.py                # 独立指标公式
    experiment.py             # 新实验共用的配置快照、history 与 checkpoint 保存
    checkpoint.py             # 训练状态和选模信息
    ablation.py               # 消融准备与结果表
    linear_probe.py           # 冻结表征与线性探测
    optimizers.py             # 迁移 CNN 共用的 Keras Adam 数值语义
config/
    kgld.yaml                 # 正式基准
    baselines/                # 对比模型
    comparison/               # 对比清单
    tuning/                   # 调参
    history/                  # 仍被使用的历史配置
experiments/
    baselines/                # 对比模型训练
    comparison/               # 清单比较与递归重评
    ablation/                 # 损失、知识和 W-summary 消融
    probe/                    # Linear Probe
    analysis/                 # 潜变量与工况分析
    plot/                     # 论文绘图
tests/                        # 模型数学、采样、重载与端到端合成 smoke
data/raw/                     # 原有符号链接
data/processed/               # 可复用的预处理 HDF5，Git 忽略
runs/                         # 新运行配置、checkpoint、history 和评估结果
docs/                         # 当前说明、设计和历史验证资料
```

`data/raw` 是原始数据符号链接。保留链接及其目标，不递归移动、删除或复制原始数据。
当前可用的是 DS03 主文件与 dev/test cycle-HI 文件；DS02 主文件缺失。

## 数据预处理

可在训练前预处理一次：

```bash
python -m utils.preprocess --config config/kgld.yaml
```

结果保存为 `data/processed/<原文件名>_<处理标识>.h5`，包含 dev/test 的
`x`、`mask`、`W_seq`、`u`、unit/cycle、周期 RUL、归一化统计量和 `L_max`。
HI 参考仍独立读取，不写入模型输入缓存。预处理不使用模型参数，也不消耗训练随机状态。

未手动预处理时，训练或评估首次启动会提示并自动生成；之后相同数据和处理参数直接复用。
Dataset 只加载所选 unit 的已处理张量到内存，取样时不再重复归一化或构造 `u`。
训练、评估、不同模型及配对实验共享处理文件，train/val 的 seed 和比例不影响缓存标识。
首次生成同时准备 dev/test，test 不参与训练目标、模型选择或 dev 统计量计算。

处理标识包含原文件实际路径、大小、纳秒修改时间、降采样因子、`n_fc` 和预处理版本。
数据或参数变化生成新的文件，不覆盖旧文件；缓存损坏或不匹配会报错，不自动重建。
文件信息检查不扫描原始文件内容，无法识别刻意保持路径、大小和修改时间的内容替换。
预处理算法变化时需更新 `utils/preprocess.py` 的 `PROCESSED_VERSION`。
可在 YAML 的 `data.processed_dir` 指定另一处理目录；默认目录及生成数据均不提交 Git。
运行快照记录实际 `processed_data` 路径，仍需保留原文件以核对来源信息。

## 训练与评估

从仓库根目录运行。每个新训练必须使用不存在的目录；默认名称来自配置文件名。
新训练显式指定 `--run-dir runs/training/<method>/<run_id>`，已有目录不覆盖。
版本用 `v1`、`v2` 等，只有实际训练种子固定为 42 时才用 `v1_seed42`。
调参、对比、消融、探测、分析和论文图片分别写入 `runs/` 下的 `tuning/`、
`comparison/`、`ablation/`、`probe/`、`analysis/`、`figures/`。历史运行继续原位读取。

```bash
python train.py --config config/kgld.yaml \
  --run-dir runs/training/kgld/v1
```

训练按 validation reconstruction 选择最佳 checkpoint，再自动评估全部 dev 和 test。
HI 标签不进入训练目标，test 不参与模型选择。

独立重评使用新的输出目录；配置快照可定位同一运行的 `best.pt`：

```bash
python evaluate.py --config runs/training/kgld/v1/config.yaml \
  --output-dir runs/comparison/kgld_v1 --device cpu --threads 2
```

旧 checkpoint 使用显式路径，无需修改或迁移权重：

```bash
python evaluate.py --config runs/kgld/config.yaml \
  --checkpoint runs/kgld/best.pt \
  --output-dir runs/comparison/kgld_legacy_v1 --device cpu --threads 2
```

查询参数不会启动训练或推理：

```bash
python train.py --help
python evaluate.py --help
python -m experiments.ablation.run_w_summary_ablation --help
```

## 模型、配置和后续实验

新增模型时请参阅[对比模型接入指南](docs/ADDING_BASELINE.md)，了解训练、推理、checkpoint 和主表接入步骤。

| 模型 | 先验 | z_c 分支 | decoder W summary |
| --- | --- | --- | --- |
| KGLD | u 条件 Gaussian | FiLM(u) | 由现有配置开关控制 |
| cVAE | 标准正态 | 保留 FiLM(u) | 保留同一配置控制 |
| VAE | 标准正态 | 无 FiLM | 保留同一配置控制 |

当前 VAE 仍是双 latent 分支，不能解释为完全移除了 W/u 所有路径的单分支模型。
模型由 `experiment.baseline_type` 的缺省值、`cvae` 或 `vae` 显式选择。
现有 YAML 全部保持数值与独立实验身份，包括各自的早停和 loss 权重差异；没有额外统一或调参。
历史 `postprocess.ewma_alpha` 不应用到当前评估，部分 logging 字段保留原记录用途。

后续新增模型放在 `models/`，新增实验放在独立 `config/baselines/*.yaml`；
共享训练/评估部分继续调用普通函数。模型特有目标和 HI 构造按实际差异扩展，
不要求新模型伪造 KGLD 的 12 个字段，不提前引入 registry 或通用 Trainer。
批量脚本只调度、审计和汇总，不复制训练循环与指标计算。

## OCALD 与 Proposal-C

两者均直接复用公共 Dataset/预处理缓存、seed=42 的 train/val 设备划分和完整 dev/test 评价，
不使用 HI/RUL 训练或选模；不是源仓库的数据协议或完整实验复现。

| 配置 | 训练方式与保留项 |
| --- | --- |
| [ocald_original](config/history/ocald_original.yaml) | 表示 100 轮后冻结，只训练 HIHead 100 轮；I/C 各 8 维 |
| [ocald_joint](config/history/ocald_joint.yaml) | 联合 100 轮；KL 各 1、排序 10、头部 L2=1e-4 |
| [ocald_joint_decoder_w](config/history/ocald_joint_decoder_w.yaml) | 同上，显式开启 decoder W 输入 |
| [proposal_cnn_c](config/baselines/proposal_cnn_c.yaml) | CNN + batch Pearson C；Adam 1e-4、batch 20、50 轮 |
| [residual_a](config/history/residual_a.yaml) | 旧 flight 配置，已有训练数值保留 |
| [residual_b](config/history/residual_b.yaml) | 旧 flight 配置，已有训练数值保留 |
| [residual_a_short_window](config/baselines/residual_a_short_window.yaml) | X/W 重构，长度50/stride1；健康段窗口 MAE、20轮 |
| [residual_b_short_window](config/baselines/residual_b_short_window.yaml) | 仅 W 预测 X；相同窗口、训练与 flight 评价协议 |

实际迁移来源固定为 [kgld 4f9e53cd3623b5cf0311d594fd7efcd4bec88206](https://github.com/weixiyue/kgld/tree/4f9e53cd3623b5cf0311d594fd7efcd4bec88206)
的 model.py、losses.py、train.py 与对应三份配置，以及
[UnsupervisedHI 157ebfae7baeee1e0cd52180f8e58ead3dcb448e](https://github.com/KBaja/UnsupervisedHI/tree/157ebfae7baeee1e0cd52180f8e58ead3dcb448e)
的 CMAPSS/03_train_evaluate_proposals.ipynb、CMAPSS/eval_utils.py；每份 YAML 记录完整 commit 和文件。

OCALD 仅把有效 X/W 按原序移到前端、右补零，再送入 packed GRU；训练和推理共用该适配。
高斯重构按 flight 求和、KL 按维求和后取 batch 均值，排序仍为鼓励 score 随周期增加的 softplus。
保留源 Adam 1e-3、裁剪 5（HI 阶段不裁剪）、原均匀设备/配对及联合 4x4 分组采样。
默认 decoder 不读取 W；conditional prior 仍读取 W。公共评价才取 `-score(mu_I)`，训练不改符号。

Proposal-C 保留通道 [128,64,32,16]、kernel 85、same/ReLU，按 Keras 时间优先顺序 Flatten 得到 Z，
重复 Z 拼接逐时刻 W，再用反向通道序列卷积及逐时刻 Dense 输出 14 维。
平均 MAE 包含公共补零位置；C 是整个 batch 的 Pearson(Z, cycle)，权重 1，最小化鼓励负相关。
先顺序组 batch 再 shuffle batch，最后不足一个 batch 也保留；零方差导致非有限 C 时明确报错。
使用 Glorot uniform/零偏置；Keras Adam 显式 beta=(0.9,0.999)、epsilon=1e-7（uncorrected sqrt(v) 后的 epsilon-hat）。
源 Notebook 未指定 seed，此适配显式用 42；PyTorch RNG/浮点实现不保证与 TensorFlow 逐位相同。
源 eval_utils.py 的函数签名缺逗号，只迁移已核对算法，不复制其训练/评价工具。

```bash
python -m experiments.baselines.train_ocald --config config/history/ocald_original.yaml \
  --run-dir runs/training/ocald/v1_seed42 --device cpu --threads 2
python -m experiments.baselines.train_ocald --config config/history/ocald_joint.yaml \
  --run-dir runs/training/ocald_joint/v1_seed42 --device cpu --threads 2
python -m experiments.baselines.train_ocald --config config/history/ocald_joint_decoder_w.yaml \
  --run-dir runs/training/ocald_joint_decoder_w/v1_seed42 --device cpu --threads 2
python -m experiments.baselines.train_proposal_cnn --config config/baselines/proposal_cnn_c.yaml \
  --run-dir runs/training/proposal_cnn_c/v1_seed42 --device cpu --threads 2
python evaluate.py --config runs/training/proposal_cnn_c/v1_seed42/config.yaml \
  --output-dir runs/comparison/proposal_cnn_c_v1 --device cpu --threads 2
```

新入口默认 CPU，可显式选择 cuda；每次必须使用新目录。加 `--smoke` 后每阶段 1 轮、最多 1 次更新，
OCALD 仅取各训练设备前 8 个 flight；公共 scaler 和七项指标始终使用完整 dev/test，不缩小评价集合。
新模型按最后轮保存 `best.pt`，元数据 selection=last_epoch；两阶段另存 `representation.pt`。
checkpoint 包含模型类型、阶段、完整实际配置、seed 和预处理出处。
重评使用运行快照，结构/数据不一致的外部配置会报错，其余设置优先使用 checkpoint 保存配置。
每轮 history 记录真实损失项、权重、优化步数、抽取样本数和耗时；CNN 不记录伪造的 KL/HSIC。

Residual-A/B 来自 UnsupervisedHI commit `157ebfae7baeee1e0cd52180f8e58ead3dcb448e` 的
`CMAPSS/01_data_preprocess.ipynb`、`pre_process_utils.py`、`02_train_evaluate.ipynb` 和 `eval_utils.py`。
A 为 concat(X,W)→4×Conv64/kernel11/tanh→逐时刻 Dense14；B 为 W→4×Conv64/kernel11/ReLU→Conv14/kernel11。
Glorot uniform/零偏置和 Keras Adam 数值约定与 Proposal-C 共用，网络与 MAE 未改动。

新增独立 `residual_a_short_window.yaml`、`residual_b_short_window.yaml`，显式 `data.input_mode: short_window`。
默认长度50、stride1是参考 Notebook 的短窗口候选，不声称适用于所有论文实验。
沿用 KGLD 原文件、变量顺序、设备划分、设备 X/dev 全局 W 标准化及每 flight 下采样。
变长缓存复用公共 flight 缓存的统计，存储 **L_max 截断及 padding 之前** 的真实序列；
Dataset 只保存 (flight, start) 索引并按需切片，不物化全部重叠窗口。缓存身份包含模式、窗口设置和处理规则。
窗口不跨 flight，数量为 `floor((L-window_length)/stride)+1`；过短 flight 报错并列出键。
公共 flight 缓存和新变长缓存均保留在 data/processed/，可用以下命令提前准备：

```bash
python -m utils.preprocess --config config/baselines/residual_a_short_window.yaml
```

网络仅更新 train 设备 cycle<=20 的窗口，不使用 hs/HI/RUL；样本级 shuffle 后组 batch。
新短窗口配置保持 batch512、lr1e-4、20轮、seed42、最后轮，无调度/早停或其他损失。
旧 `residual_a.yaml`/`residual_b.yaml` 保留 flight 输入和已有数值（当前200轮），旧 checkpoint/结果可继续重评。

窗口绝对残差按时间优先展平，用全部 dev **窗口** 拟合普通单分量 PCA；
按各 dev 设备 cycle/窗口起点排序后的前10与后10 **窗口** 均值差确定全局方向，负差时翻转。
test 复用 PCA 和方向；随后同 unit/cycle 的窗口分数取均值，才交给公共 dev 全局 Min–Max 和七项指标。
不跨周期平滑、不逐设备缩放、不裁剪。RUL/HI 仅在聚合后按 flight 关联，不按窗口重复计权。
残差分批写入临时磁盘矩阵，普通 PCA 使用 auto solver，不替换为 IncrementalPCA；临时矩阵在上下文退出时删除。
checkpoint 保存数值 PCA 参数、方向、完整 dev flight 键、窗口键摘要/数量、窗口设置及预处理来源，重评不重拟合。
这是采用 KGLD 归一化的短窗口适配版，**不是原论文完整数据协议复现**。

```bash
python -m experiments.baselines.train_residual --config config/baselines/residual_a_short_window.yaml \
  --run-dir runs/training/residual_a/v1_seed42 --device cuda --threads 2
python -m experiments.baselines.train_residual --config config/baselines/residual_b_short_window.yaml \
  --run-dir runs/training/residual_b/v1_seed42 --device cuda --threads 2
python evaluate.py --config runs/training/residual_a/v1_seed42/config.yaml \
  --output-dir runs/comparison/residual_a_v1 --device cuda --threads 2
```

入口默认 CPU；加 `--device cpu --smoke` 只做1轮、最多1个健康段 batch，PCA/评价仍用完整 dev/test。
history 记录健康 flight 数、候选窗口数、更新步数/累计步数、实际抽样数、MAE 及耗时。
每次使用新目录，拒绝覆盖既有结果；旧 flight 模式按每设备前后10个 flight 定向，保持历史语义。

以下示例读取既有 KGLD、Proposal-C 以及上文训练完成的 OCALD。独立线性探测入口（使用参考 HI 标签的表征评价，**不属于公共 HI 七项指标**）：

```bash
python -m experiments.probe.evaluate_linear_probe --config runs/kgld/config.yaml \
  --output-dir runs/probe/kgld/v1 --device cuda --threads 2
python -m experiments.probe.evaluate_linear_probe --config runs/training/ocald/v1_seed42/config.yaml \
  --output-dir runs/probe/ocald/v1 --device cuda --threads 2
python -m experiments.probe.evaluate_linear_probe --config runs/proposal_cnn_c/config.yaml \
  --output-dir runs/probe/proposal_cnn_c/v1 --device cuda --threads 2
```

默认读取运行快照对应的 best.pt，可用 `--checkpoint` 指定其他已确认权重；输出目录必须尚不存在。
可用 `--device cpu`；`--batch-size` 只改变推理批量，不改变拟合/评价样本。
支持 KGLD（及相同健康分支的现有 VAE/cVAE）、OCALD、Proposal-C、Frame Projections、Contrastive HI 和 H-CDE。
KGLD 提取 HIHead 实际使用的完整 mu_d；OCALD 复用有效前缀适配后取完整 mu_I；Proposal-C 取1维Z。
全部 eval/no_grad 并冻结参数，不采样、不做 PCA、不微调。当前均每flight一次输出，重复键直接报错。
H-CDE 按设备顺序积分，默认输出每个 flight 结束后的慢状态。

`representation` 与公共最终标量 `hi` 分别拟合独立的 sklearn `StandardScaler → LinearRegression(fit_intercept=True)`。
只在表征训练设备拟合新增 scaler/回归器；验证设备只作诊断，测试指标按全部cycle等权合并计算。
沿用已定的 X/W/截断/padding 和公共最终HI的全dev Min–Max；后者不是新增探测器的 scaler。
参考HI复用 `(unit,cycle)` 标签关联；缺cycle时沿用已验证行序推定，输出记录其无法独立验证语义顺序的限制。
训练划分优先核对 checkpoint 的 train/val units，或依据已记录 split_seed 和训练 val_split 重建；
信息缺失时必须提供 `--split-config` YAML，且文件仅含整数列表 `fit_units`、`val_units`，不得与已记录划分冲突。
不能按测试结果选择划分或checkpoint。当前DS03既有三个运行均核对为：fit=[1,2,3,4,5,7,8]，
val=[6,9]，test=[10,11,12,13,14,15]，分别516/147/438个cycle；该集合不是未知旧checkpoint的默认值。

输出 `probe_metrics.json`、`probe_predictions.csv`、`probe_features.csv`、`probe_parameters.json`、`config.yaml`。
分别报告探测后representation/hi的 pooled R²、MAE、RMSE及逐设备诊断，并单列未探测hi的相同指标；
记录特征维数、回归秩/秩亏/欠定、数值scaler/系数和fit键。常数目标或不足2个样本的R²为null并注明原因。
预测不做Sigmoid、输出Min–Max或裁剪。Proposal-C的Z与最终HI仅有仿射差别，两类探测可重复，不去重或夸大差别。
原 metrics.json/checkpoint 不改写。

方法参考 H-CDE commit `b5cfa1e069bd824ad65fc0ad427dd0e828ebf936`：
`src/train/task.py::get_latent_space` 的线性回归使用完整末端慢状态，PCA仅用于分析；
`src/model/hcde.py` 返回 d_all，`src/train/train.py::MappingTrainer.compute_loss` 将其记录为latent。
冻结探测沿用训练设备拟合、测试设备评价的做法，目标为 DS03 参考 HI。H-CDE 的 DS03 训练见下节。

## Frame Projections

NeurIPS 2025 完整三视图 IsoAlign 的 DS03 适配。模型对同一 flight 的 time、
Fourier 和 Gabor 视图做跨域实例对比，再冻结编码器训练两个映射器。
输入使用公共缓存的 14 通道 X，按 mask 提取有效步后线性重采样到 128 点。
保留缓存的 tail 截断，不切子窗。重载时仅运行 time 编码器和两个映射器，
按 mapped Fourier、time、mapped Gabor 的顺序拼成每 flight 一条 384 维特征。

独立配置固定 seed 42、50 轮预训练和 25 轮映射训练。两阶段仅使用 train 设备，
各取末轮权重。以下第二条命令在独立进程严格重载权重，按同一 train 设备拟合
StandardScaler 和 OLS，输出表示的 test R²、MAE、RMSE 及回归秩。

```bash
python -m experiments.baselines.train_frame_projections --config config/baselines/frame_projections.yaml \
  --run-dir runs/training/frame_projections/v1_seed42 --device cuda --threads 2
python -m experiments.probe.evaluate_linear_probe \
  --config runs/training/frame_projections/v1_seed42/config.yaml \
  --checkpoint runs/training/frame_projections/v1_seed42/best.pt \
  --output-dir runs/probe/frame_projections/v1 --device cuda --threads 2
```

两个输出目录均需尚不存在。合成数据短测可使用临时配置、`--device cpu --smoke`，
每阶段只进行一次更新。Frame Projections 仅用于冻结表征比较。上游实现、适配差异和
正式运行结果见 [Phase 1 交付记录](docs/PROJECT_STATUS.md#交付记录)。

## Contrastive HI 与 Phase 2 重评

Contrastive HI 的 DS03 适配使用 train flight 的有效传感器步和 cycle 键。时间邻域构造
半难三元组，每台 train 设备的前五个 cycle 拟合线性 OC-SVM。输出到决策面的有符号距离，
正侧对应健康参考。重评用全 dev 拟合一次 Min–Max，再用同一尺度变换 test。

```bash
python -m experiments.baselines.train_contrastive_hi --config config/baselines/contrastive_hi.yaml \
  --run-dir runs/training/contrastive_hi/v1_seed42 --device cuda --threads 2
python -m experiments.comparison.run_comparison --config config/comparison/phase2.yaml --dry-run
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  python -m experiments.comparison.run_comparison --config config/comparison/phase2.yaml --device cpu
```

训练及重评输出目录须为新目录。复跑时可用新的 `--run-dir`，并更新独立清单中的运行路径和
`--output-dir`。合成数据短测使用临时配置及 `--device cpu --smoke`，只做一次全批更新。
冻结表征探测入口 `experiments.probe.evaluate_linear_probe` 的可选 `--ridge` 保留 OLS，
同时输出验证集选择 alpha 的表征 Ridge 结果及参数。完整命令、来源与适配细节见
[Phase 2 交付记录](docs/PROJECT_STATUS.md#phase-2-交付记录)。

## Phase 3 H-CDE、UIHAE 与交叉探测

H-CDE 用设备内累积慢 CDE 和 flight 内快 CDE 预测传感器，输出完整慢／快状态。
UIHAE 在未截断的 50 步窗口上训练，仅实现论文的 HI 模块。两个新模型使用 seed 42
和公共训练设备，取末轮。独立运行目录必须尚不存在。合成短测可使用临时配置、
`--device cpu --smoke`。选择空闲 GPU 后执行以下命令。

```bash
python -m experiments.baselines.train_hcde --config config/baselines/hcde.yaml \
  --run-dir runs/training/hcde/v1_seed42 --device cuda --threads 2
python -m experiments.baselines.train_uihae --config config/baselines/uihae.yaml \
  --run-dir runs/training/uihae/v1_seed42 --device cuda --threads 2
python evaluate.py --config runs/training/uihae/v1_seed42/config.yaml \
  --output-dir runs/comparison/revision_v3_uihae --device cuda --threads 2

phase3_probe () {
  local name="$1" source_run="$2"
  shift 2
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.probe.evaluate_linear_probe \
    --config "$source_run/config.yaml" --checkpoint "$source_run/best.pt" \
    --output-dir "runs/probe/revision_v3/$name" --device cpu --threads 2 --ridge "$@"
}
phase3_probe hcde_slow runs/training/hcde/v1_seed42
phase3_probe hcde_fast runs/training/hcde/v1_seed42 --branch fast
phase3_probe kgld_mu_d runs/kgld
phase3_probe kgld_mu_c runs/kgld --branch condition
phase3_probe proposal_c runs/proposal_cnn_c
phase3_probe contrastive_hi runs/training/contrastive_hi/v1_seed42

OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m experiments.probe.evaluate_cross_probes \
  --probe-dir runs/probe/revision_v3 --uihae-dir runs/comparison/revision_v3_uihae \
  --phase2-evaluations runs/comparison/revision_v2/evaluations \
  --output-dir runs/analysis/revision_v3_cross
```

最后一步核对 Phase 2 五项与 UIHAE 的参考键和值，保存工况预测、拟合参数和逐设备统计。
工况目标为标准化后有效步的 flight 均值。用同一 fit-only OLS 比较参考 HI 单独预测与
参考 HI 加冻结表征的预测。协议、局限和结果见 [Phase 3 交付记录](docs/PROJECT_STATUS.md#phase-3-交付记录)。

## W-summary 配对消融

`experiments.ablation.run_w_summary_ablation` 检验解码器接收 W-summary 对 HI 的影响。
两组仅切换 `decoder_use_W_summary`，共享 seed 42 初始化的参数和初始化后的训练 RNG 状态。
脚本核对初始权重摘要，再对两组共同完成的每一轮比较实际采样的 `batch_sha256`、
训练前后与验证后的 RNG 摘要以及学习率。任一项不一致或指标非有限都会终止配对。

从项目根目录运行以下命令。

```bash
python -m experiments.ablation.run_w_summary_ablation \
  --output-dir runs/ablation/w_summary/v1 --device cpu --threads 2
```

该命令会执行两次真实训练。运行前需备齐 `config/history/` 中的
`exp_tuning_mono_weight.yaml`、`exp_tuning_mono_weight_w_summary_seed42.yaml`
和 `exp_tuning_mono_weight_no_w_summary_seed42.yaml`。这三份文件按原始 Git 内容恢复。自动测试使用临时合成配置验证配对行为。

每次配对实验保存 13 个文件：

```text
runs/ablation/w_summary/v1/
    comparison.csv
    comparison_curves_dev.png
    comparison_curves_test.png
    true/
        config.yaml
        best.pt
        history.csv
        metrics.json
        scores.csv
    false/
        config.yaml
        best.pt
        history.csv
        metrics.json
        scores.csv
```

`comparison.csv` 包含两组 dev/test 七项指标和 false 减 true 的差值；
两张图按发动机展示两组 HI 与参考 HI。每组不再单独生成曲线。
共同完成 epochs 的配对审计结果保存在各组 `config.yaml` 的 `run_metadata.paired_audit` 中。

## 批量线性探测对比

新增入口显式接收运行目录，支持完整 KGLD、三个条件先验/FiLM 消融、
三个 HSIC/pairwise/Spearman 损失消融及 Proposal-C；OCALD、Residual-A/B 记录为跳过。
不训练或微调网络，不改写 checkpoint 和原运行结果。

```bash
python -m experiments.probe.run_linear_probe_comparison \
  --run-dirs runs/kgld \
    runs/knowledge_ablation/no_prior \
    runs/knowledge_ablation/no_film \
    runs/knowledge_ablation/no_prior_no_film \
    runs/loss_ablation/no_hsic \
    runs/loss_ablation/no_pairwise \
    runs/loss_ablation/no_spearman \
    runs/proposal_cnn_c \
  --output-dir runs/probe/comparison/v1 --device cuda --dry-run
```

正式批量探测去掉 `--dry-run`，只列出实际存在、已训练完成的运行目录；输出根目录必须不存在。
dry-run 只读取配置、checkpoint 及已有预处理缓存的设备键，不构建模型、不推理、不拟合回归器，
也不创建缓存或结果。划分调用现有 `resolve_probe_split()` 校验；缺少可靠划分或缓存出处时记录失败，
不根据运行名称、配置 seed 或测试结果猜测。单个运行失败后继续，最终输出成功/跳过/失败清单。

正常运行复用 `evaluate_linear_probe.run()`；结构消融局部绑定专用 checkpoint 加载器，
保留原探测流程，不修改现有模块全局函数。KGLD 所有变体使用完整 mu_d，Proposal-C 使用标量 Z。
沿用训练设备专属回归拟合、验证诊断、test cycle 等权合并、标签关联和公共 dev 全局 HI 缩放；
不对探测预测额外缩放、平滑或裁剪。Proposal-C 的 representation/HI 可能仅有仿射差别，两组结果都保留，
不视为独立收益。

每组输出到 `probes/<序号>_<运行目录名>/`，同名源目录也不会冲突；
保存 `config.yaml`、`probe_metrics.json`、`probe_predictions.csv`、`probe_features.csv`、
`probe_parameters.json`，补充来源、变体、实际 seed、维数和 fit/val/test 设备。
实际 seed 未记录时保留 null，不用 configured seed 替代。
根目录生成 `linear_probe_comparison.csv`、`linear_probe_comparison.md` 和 `comparison_summary.json`；
每个成功运行独立一行，不合并种子或配置，缺失指标不填零。原公共 HI 指标不变。

合成 checkpoint 的轻量检查（不训练网络）：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p test_linear_probe_comparison.py -v
```

## Knowledge ablation 独立线性探测

独立入口为 `experiments/probe/run_knowledge_ablation_linear_probe.py`，
仅比较完整 KGLD 和三个知识机制消融，复用已有严格加载及单次线性探测流程，不训练网络。

```bash
python -m experiments.probe.run_knowledge_ablation_linear_probe \
  --run-dirs runs/kgld \
    runs/knowledge_ablation/no_prior \
    runs/knowledge_ablation/no_film \
    runs/knowledge_ablation/no_prior_no_film \
  --output-dir runs/probe/knowledge_ablation/v1 --device cuda --dry-run
```

正式运行去掉 `--dry-run`；输出目录必须不存在。dry-run 只核对 checkpoint 元数据、已有缓存设备键、
参考 HI 键和值，不运行推理、不创建结果或缓存。
各组仍提取完整 mu_d，并仅在各自训练设备上拟合两类探测器；每组五类探测产物保存到独立 `probes/` 子目录。
根目录单独生成 **`knowledge_ablation_linear_prob.md`** 和 **`knowledge_ablation_linear_prob.csv`**，
两者共用汇总行；CSV 保留完整数值精度，未知 seed 和缺失指标留空。行名为 `KGLD (full)`、
`w/o conditional prior`、`w/o FiLM`、`w/o conditional prior and FiLM`。
报告含运行来源、实际 seed、特征维数、两类探测的 test R²/MAE/RMSE、checkpoint SHA256、
fit/val/test 设备，以及参考 HI 的路径/键值摘要和行序推定限制。
设备划分或参考 HI 不同会明确标记，不强制改为相同划分，不合并配置或种子。
实际 seed 未记录时保持未知，不将配置 seed 当作已验证的实际 seed。
本入口不会改写原批量探测脚本及其报告。

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p test_knowledge_ablation_linear_probe.py -v
```

## 消融实验的公共流程

三个入口都调用 `train.train_model()`，按验证集重构损失选取权重。
损失消融和 W-summary 通过 `evaluate.run_evaluation()` 加载标准 checkpoint。
知识消融先用专属加载器恢复结构变体并逐个核对 dev/test 数据缓存。
三者随后复用 `evaluate.evaluate_splits()`，按 unit/cycle 关联预测、参考 HI 和 RUL，
仅在完整 dev 拟合缩放参数，再将同一变换用于 test。指标沿用 `evaluate_all()` 和
MI 随机种子 42。`write_evaluation_results()` 导出逐周期 `scores.csv`、含来源与缩放参数的
`metrics.json` 及可选曲线。W-summary 指定 `save_plots=False`，只绘制合并对照图。

损失和知识消融通过 `utils/ablation.py` 复用基准读取、数据路径解析、输入维度记录、
DataLoader 构建和结果表导出。表格只取 test 总体指标，CSV 保留原精度，
Markdown 保留六位小数。值为 null 时 CSV 留空，Markdown 显示 `—`。
知识消融要求六个指标键齐全，损失消融允许缺键。

## KGLD 知识机制消融

独立入口只读取启动时的 `config/kgld.yaml`，依次运行 `no_prior`、`no_film`、
`no_prior_no_film`，不重跑完整 KGLD，也不读取历史 VAE/cVAE 或完整模型运行配置。

```bash
python -m experiments.ablation.run_knowledge_ablation \
  --output-dir runs/ablation/knowledge/v1 --seed 42 --device cuda --dry-run
python -m experiments.ablation.run_knowledge_ablation \
  --output-dir runs/ablation/knowledge/v1 --seed 42 --device cuda
```

`--dry-run` 列出三组变体、配置差异和目录，不加载数据或模型、不创建结果。
正式运行时根目录必须不存在；每组重置模型随机种子，设备划分和分层采样仍用基准的 seed 42。
数据、模型维度、W 解码路径、训练预算/早停/阶段安排及全部损失参数保持当前 YAML 设置，
使用 `train_model()` 的原训练流程和最小验证重构损失选模规则。

`no_prior` 仅替换为两块标准正态先验，保留 FiLM 和原 KL 权重；`no_film` 仅替换工况后验分支，
复制原 TCN/head 权重并完全忽略 u，保留条件先验；第三组同时替换两者。
各组先正常初始化 KGLD，再替换模块，保留共同参数及初始化后的随机状态。

每个子目录保存实际完整 `config.yaml`、`best.pt`、`history.csv`、`scores.csv`、
`metrics.json` 和 dev/test 曲线；根目录保存六列 test 指标的 `comparison.csv`、`comparison.md`。
checkpoint 记录 `kgld_knowledge_ablation` 类型及变体，通过该入口的
`load_ablation_checkpoint()` 重建，训练后由 `evaluate_ablation()` 调用公共预测、标签关联、
dev Min–Max 和指标函数评价。公共 `evaluate.py` 和批量重评入口会拒绝将这些权重当完整 KGLD 加载。

轻量检查命令（合成输入，训练接口使用替身，仅保存初始化权重，无优化器更新）：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p test_knowledge_ablation.py -v
```

## KGLD 损失消融

独立入口读取当前 `config/kgld.yaml`，首先严格核对基准损失：`beta_d=0.1`、`beta_c=0.25`、
`lambda_hsic=1.0`、`lambda_mono=10`、`lambda_spearman=0.5`、`ranking_margin=0.01`、
`ranking_delta_t=3`、`spearman_tau=0.1`；不符则报错，不自动覆盖。

```bash
python -m experiments.ablation.run_loss_ablation \
  --output-dir runs/ablation/loss/v1 --seed 42 --device cuda --dry-run
python -m experiments.ablation.run_loss_ablation \
  --output-dir runs/ablation/loss/v1 --seed 42 --device cuda
```

根目录必须不存在。依次从头训练 `no_hsic`、`no_pairwise`、`no_spearman`，
每组仅将对应的 `lambda_hsic`、`lambda_mono`、`lambda_spearman` 设为 0。
其他参数、阶段和选模保持基准不变，不重跑 full。三组使用相同初始化 seed；
设备划分和分层采样保持现有 seed 42。`--dry-run` 只显示损失/运行信息差异，不创建结果目录。

每个子目录保存实际配置、带变体/seed/完整配置的 `best.pt`、`history.csv` 和公共评估产物。
根目录生成 `loss_ablation.csv`、`loss_ablation.md`，按每组 test 总体值列出
`Variant | MAE↓ | RMSE↓ | Mon↑ | Tren↑ | FC↑ | MI↑`；缺失指标保持为空，不填零。
full 的已有结果由后续自行合并。

各组 `checkpoint_report.json` 及根目录 `checkpoint_reports.json` 记录最佳 checkpoint 的阶段、
已训练轮数、是否曾进入时间约束阶段，以及最佳 checkpoint 是否处于该阶段。
损失函数使用零起始 epoch，checkpoint 保存已完成轮数；默认阶段边界 10/25 下，
最佳 checkpoint 的 `epoch >= 26` 才属于时间约束阶段。该报告不改变最小验证重构损失选模。

DS03 的 Phase 7 配对实验使用 `--paired` 读取 `config/ablation/kgld_prior.yaml`，保存逐轮采样、
随机流和验证重构审计。正式运行的两批命令见 [Phase 7 交付记录](docs/PROJECT_STATUS.md#phase-7-交付记录)。
已有 Phase 4、5、7 的公开逐机 CSV 即可重建 Table IV 和配对诊断。

```bash
python -m experiments.ablation.run_loss_ablation --paired --seed 42 --device cuda \
  --output-dir runs/training/kgld/phase7_v1_seed42 --dry-run
python -m experiments.comparison.report_phase7 --tables --output-dir runs/comparison/phase7_tables_rebuild
```

Phase 8 在同一预算下配对训练 Full 与去 Spearman 变体。训练、独立重评和复算命令见
[Phase 8 交付记录](docs/PROJECT_STATUS.md#phase-8-交付记录)。可用 Phase 4、5、7、8 的公开逐机 CSV
重建新五对、旧五对和合并十对的表格。

```bash
python -m experiments.ablation.run_loss_ablation --paired --variants full no_spearman \
  --seed 47 --device cuda --output-dir runs/training/kgld/phase8_v1_seed47 --dry-run
python -m experiments.comparison.report_phase8 --tables --output-dir runs/comparison/phase8_tables_rebuild
```

轻量验证命令如下；其中实际 CPU 训练仅使用临时合成数据，每组两轮，维度/预算缩小仅作用于测试配置，
不修改正式 YAML，不据此报告正式性能：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p test_loss_ablation.py -v
```

### 新增消融变体

- **损失消融** 在 `experiments/ablation/run_loss_ablation.py` 的 `VARIANTS` 中把变体名映射到已有损失权重。
  检查 `variant_configs()` 和 `check_variant_parameters()` 仍能保证只有目标权重归零。
  补充目标项与梯度测试，并核对选中轮次所在的调度阶段。
- **知识消融** 在 `experiments/ablation/run_knowledge_ablation.py` 的 `VARIANTS` 中登记名称，
  在 `models/vae.py` 的 `build_knowledge_ablation()` 中定义模块替换。验证共享权重初始化、
  条件输入、KL 项和专属 checkpoint 重载。
- 新增变体后先执行对应的 `--dry-run`。若还要加入 Linear Probe 对比，
  独立检查 `experiments/probe/run_linear_probe_comparison.py` 的变体筛选与权重校验规则。

### DS03 Phase 6 配对 FiLM 消融

`--prior` 使用 200 轮、patience 100 的 DS03 配置。下列两个变体均停用工况后验的
FiLM 调制。第二组同时使用固定标准正态先验，两项 KL 均保留。

```bash
python -m experiments.ablation.run_knowledge_ablation --prior \
  --prior-variants no_film no_prior_no_film --seed 42 --device cuda \
  --output-dir runs/training/kgld/phase6_reproduction_seed42 --dry-run
python -m experiments.comparison.report_phase6 --tables --output-dir runs/comparison/phase6_tables_rebuild
```

移除 `--dry-run` 可运行训练。上面的报表命令从仓库内三阶段逐机 CSV 重建原生指标、
每 seed 配对差、冻结探测和航程分类表，只需项目依赖。完整重评、诊断与绘图命令以及
各 seed 的 GPU 执行方式见 [Phase 6 交付记录](docs/PROJECT_STATUS.md#phase-6-交付记录)。

## 二维退化潜在空间与 HI 投影

先确认论文对应的运行及 checkpoint；`runs/kgld` 和 `runs/kgld_tuning` 是不同运行，
不能根据测试表现或目录时间选择。本次已由用户确认使用 `runs/kgld/best.pt`（epoch 198）：

```bash
python -m experiments.analysis.visualize_kgld_latent \
  --config runs/kgld/config.yaml --checkpoint runs/kgld/best.pt \
  --output-dir runs/analysis/latent/v1 --device cpu --batch-size 32 --threads 2
```

输出目录必须不存在。入口复用公共缓存、确定性表征提取、原始分数推理及参考 HI 键关联，
仅支持二维退化后验均值，不训练、不采样、不做 PCA 或监督线性探测。
提取全部 test flight，Fc 从各样本 `u` 末三位 one-hot 恢复；未核实航程语义前标为 Fc 1/2/3。
两幅图使用相同原始坐标及范围，分别按参考 HI 和 Fc 着色。箭头使用训练所得
`model.hi_head.linear.weight`，指向 HI 增大方向，不表示退化时间方向。

保存 `latent_points.csv`、`projection.json`、300 dpi PNG、矢量 PDF 和简短 `README.md`。
元数据包括实际配置、checkpoint SHA256、数据/参考标签来源、投影误差及同 checkpoint
历史分数对照；不会覆盖原结果。类别重叠本身不能证明完全解耦。

上述命令已在真实 DS03 上执行：438 个 test flight、发动机 10–15，Fc 1/2/3 分别为
169/67/202 个；`mu_d @ a` 与公共原始分数最大误差 `5.94e-8`。
与同 checkpoint 的既有 CPU 重评 `runs/main_results/evaluations/kgld/scores.csv` 完全一致。
原 CUDA 分数的最大差为 `1.67e-4`，超出严格对照容差，已在输出元数据中显式记录；
当前环境无 CUDA，未进一步隔离差异原因，不声称跨设备逐位复现。
PNG 已打开检查：参考 HI 沿点云呈明显梯度，Fc 类别存在重叠；不据此宣称完全解耦。

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p test_kgld_latent_visualization.py -v
```

## 退化与工况表示的 Flight category 对照

沿用上述已确认的论文 checkpoint，左图直接使用二维 `mu_d`，右图仅对八维 `mu_c`
做 PCA。PCA 在全部 dev flight 的原始后验均值上拟合，固定 `svd_solver="full"`，
不逐维标准化、不使用类别标签，test 仅 transform。两图均保留全部测试样本，使用相同
Fc 配色及各自等比例坐标轴；不添加 HI 箭头，不强制共享数值范围。

```bash
python -m experiments.analysis.visualize_latent_flight_category \
  --config runs/kgld/config.yaml --checkpoint runs/kgld/best.pt \
  --output-dir runs/analysis/flight_category/v1 --device cpu --batch-size 32 --threads 2
```

输出目录必须不存在。保存 `latent_features.csv`（完整 dev/test 均值与键）、
`test_projection.csv`、`pca_parameters.json`（含 dev 拟合键和数值参数）、`metadata.json`、
300 dpi PNG、矢量 PDF 及简短说明；旧可视化结果原地保留。
Fc 从 `u` 的 one-hot 恢复并按 split/unit/cycle 关联，语义未核实前仍使用 Fc 1/2/3。
入口按 checkpoint SHA256 查找上次潜在空间结果，核对测试键和 `mu_d`；没有匹配产物时明确记录。

工况分支已通过 FiLM 接收包含 Fc 的条件输入，因此类别结构可支持其编码了航程类别信息，
不能单独证明完全解耦或工况识别的泛化能力。二维 PCA 未保留的信息也须纳入解释。

真实 DS03 运行使用 663 个 dev flight 拟合 PCA、438 个 test flight 绘图，测试 Fc 1/2/3
分别为 169/67/202 个。PC1 解释 35.62%、PC2 解释 31.83%，累计 67.44%；
新 `mu_d` 与上次同 checkpoint 产物完全一致。PNG 已打开检查：退化表示类别广泛重叠，
工况 PCA 中类别位置差异更明显，但仍有重叠，不能描述为完全分离的三团。

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p test_latent_flight_category.py -v
```

## 论文绘图快速使用

三个 `experiments.analysis.visualize_*` 命令可加 `--no-plot` 仅导出分析数据。
已有结果可直接重绘，不需要模型权重或原始数据。完整命令、输入表和样式设置见[论文图片指南](docs/FIGURE_GUIDE.md)。

```bash
python -m experiments.plot.plot_hi_curves --input-dir runs/kgld --split test --units 12 --output-dir runs/figures/main/v1
python -m experiments.plot.plot_main_comparison --input-dir runs/comparison/main_v1 --output-dir runs/figures/main/v1
python -m experiments.plot.plot_ablation --input-file runs/loss_ablation/loss_ablation.csv --name loss_ablation --output-dir runs/figures/ablation/v1
python -m experiments.plot.plot_kgld_latent --input-dir runs/kgld_latent_visualization --output-dir runs/figures/latent/v1
```

各独立入口默认生成 PDF、300 DPI PNG 和同名前缀的 `.meta.json`，记录来源摘要与绘图参数。
不同图可共享目录，同名输出默认受保护。草稿重绘可加 `--overwrite`，正式图片请使用新版本目录。

## 论文双分支潜在空间组合图

将已有实验合并为一张左右图：左侧原始二维 `mu_d` 按参考 HI 着色，保留训练所得 HI 头的
HI 增大方向；右侧复用 dev 拟合的 `mu_c` PCA，按 Fc 1/2/3 着色并标注解释方差。
按测试 flight 键核对两侧完全一致，同时比对导出记录中的 checkpoint SHA256、缓存来源、退化坐标、
HI 投影和 PCA 拟合键；不重新推理或拟合。

```bash
python -m experiments.plot.plot_latent_summary \
  --health-dir runs/analysis/latent/v1 \
  --operating-dir runs/analysis/flight_category/v1 \
  --output-dir runs/figures/latent/v1
```

保存 `latent_summary.png`、矢量 PDF 和 `latent_summary.meta.json`，保留已有的绘图数据和分析元数据。
只生成这一张组合图。图展示两个分支各自编码的信息，不能单独证明完全解耦；
工况分支的条件输入本身包含 Fc，右图的类别结构也不能单独证明类别识别的泛化能力。

## 按马赫数和高度着色的连续工况对照

直接复用上一实验导出的完整后验均值、测试坐标和 dev 拟合 PCA，不重新推理或拟合：

```bash
python -m experiments.analysis.visualize_continuous_conditions \
  --latent-dir runs/analysis/flight_category/v1 \
  --output-dir runs/analysis/continuous_conditions/v1
```

输出目录必须不存在；缺少上一步导出时，先执行上一节命令，不以模拟表示替代。
新增一张 2×2 图：第一行原始二维 `mu_d`，第二行相同测试 flight 的 `mu_c` PCA，
两列分别按飞行平均马赫数和平均高度着色。同列共用 viridis 色条及完整测试范围，
同一行共享坐标，不裁剪、不筛样、不添加 HI 箭头。

通道映射读取原始 HDF 的 `W_var`，当前为 `[alt, Mach, TRA, T2]`。
工况均值读取缓存 `u` 前四维，来自每条 flight 下采样后、截断与补零前的完整有效序列。
马赫数使用缓存 dev 全局统计量反标准化；高度物理单位未获现有文件证实，
因此明确绘制 **dev 标准化均值**，色条标注 `Mean altitude (dev z-score)`，不猜测米或英尺。

保存 `plot_data.csv`、来源/计算公式/单位/PCA 与色条范围的 `metadata.json`、
300 dpi PNG、矢量 PDF 和简短说明。颜色梯度仅说明关联，不能单独证明完全解耦。

真实绘图包含 438 个测试 flight，复用的 PCA 解释方差仍为 35.62%/31.83%（累计 67.44%）。
全部原始 flight 的工况均值与缓存 `u` 精确一致，包括 63 条长度超过固定 `L_max` 的 flight；
马赫数反标准化相对直接原始均值的最大差约 `2.85e-7`。图片已打开并修正标签布局。
两类表示均出现区域性颜色变化及局部混合，不据此断言哪一种梯度普遍更清晰。

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p test_continuous_conditions.py -v
```

## 主实验模型对比

论文主表使用 `experiments.comparison.run_comparison`，只评估清单列出的已有运行，按清单顺序输出。
需要递归盘点或重评整个目录时，使用下一节的 `experiments.comparison.reevaluate_runs`。

以 [config/comparison/main.yaml](config/comparison/main.yaml) 为准。现有四个论文来源另加探索项 `test-kgld`。运行目录不等于论文身份，需核对权重与配置快照。

增加已支持的模型时，在 `runs` 中按论文顺序插入一项，填写显示名称 `name` 和
已有训练目录 `path`。名称和解析后的目录各自不可重复。各运行使用自己的
`config.yaml` 和 `best.pt`，训练配置可以不同。清单路径、来源路径和输出路径
均支持绝对路径，相对路径以项目根目录为准。

在项目根目录先检查文件是否齐全。此命令不加载权重、不推理、不创建实验文件。
`pending` 表示两个文件均存在，`skipped` 会列出缺失文件。

```bash
python -m experiments.comparison.run_comparison --config config/comparison/main.yaml --output-dir runs/comparison/revision_v1 --dry-run
```

正式评估默认使用 CPU。使用 GPU 时执行以下命令。

```bash
python -m experiments.comparison.run_comparison --config config/comparison/main.yaml --output-dir runs/comparison/revision_v1 --device cuda
```

示例写入 `revision_v1`，如已存在请换新版本。目标目录必须尚不存在，且与来源目录互不嵌套。

- `manifest.yaml` 保存实际生效的输出目录、方法顺序和来源绝对路径。
- `evaluations/<运行目录名>/` 保存各自的 `metrics.json`、`scores.csv` 和 dev/test 曲线。同名目录自动加编号。
- `main_results.csv` 和 `main_results.md` 仅收录成功运行的 test 总体指标，运行名称列保留来源路径。CSV 保留原数值精度，Markdown 显示六位小数。
- `summary.json` 记录清单来源、设备、各运行状态、checkpoint、可用的哈希与轮次、协议版本、失败原因和 traceback。单项失败后继续，出现失败或跳过时主表不完整。

生成新版时可更新清单中的 `experiment_name` 和 `output_dir`。仅更换输出目录也可直接执行以下命令。

```bash
python -m experiments.comparison.run_comparison --output-dir runs/comparison/main_v3 --device cuda
```

## 主实验 HI 对比图

从已有 `main_v1` 的四份逐周期结果绘制同一测试设备。若换用新清单，请核对
`summary.json` 中各评估目录。此入口的 `--output` 是文件前缀，同名前缀默认拒绝覆盖。

```bash
python -m experiments.plot.plot_hi_comparison --unit 12 --split test \
  --kgld runs/comparison/main_v1/evaluations/kgld/scores.csv \
  --proposal-c runs/comparison/main_v1/evaluations/proposal_cnn_c/scores.csv \
  --residual-a runs/comparison/main_v1/evaluations/residual_a_short_window/scores.csv \
  --residual-b runs/comparison/main_v1/evaluations/residual_b_short_window/scores.csv \
  --output runs/figures/main/v1/hi_unit12
```

## 批量重评与论文主结果表

先列出待评估运行（不加载 checkpoint、不推理、不创建输出目录）：

```bash
python -m experiments.comparison.reevaluate_runs --runs-dir runs \
  --output-dir runs/comparison/reevaluation_v1 --device cuda --dry-run
```

确认列表后，去掉 `--dry-run` 正式重评；CPU 可改用 `--device cpu`：

```bash
python -m experiments.comparison.reevaluate_runs --runs-dir runs \
  --output-dir runs/comparison/reevaluation_v1 --device cuda
```

输出目录必须不存在。递归扫描时排除所有 `history/` 子树，不跟随目录符号链接。
含 `config.yaml`、`best.pt`、`history.csv`、`metrics.json` 或 `scores.csv` 的目录，
以及非根空叶目录作为候选；缺少 `config.yaml` 或 `best.pt` 记为跳过，
无运行产物的中间分组目录不计为运行。每个完整运行调用公共 `evaluate.py`，
沿用 checkpoint 实际配置及校验，在新目录的 `evaluations/<原相对运行路径>/` 保存
`metrics.json`、`scores.csv` 和 dev/test 曲线；不会改写原运行产物。

根目录生成 `main_results.csv`、`main_results.md` 和 `summary.json`。
主表每个成功运行一行，列为方法、运行名称、MAE↓、RMSE↓、Mon↑、Tren↑、FC↑、MI↑；
方法按公共评估器返回的实际配置区分，运行名称保留变体，不合并均值或标准差。
仅提取 test 总体指标，RMSE 直接采用公共评估中按全部 cycle 合并的结果，不平均逐设备 RMSE。
缺失指标在 CSV 留空、Markdown 显示 `—`；MAPE、dev、逐设备指标及完整配置仍在各运行详细结果中。
单个运行失败后继续，汇总记录成功、跳过、失败及原因/错误 traceback。

## 数据与评估协议

输入为 N-CMAPSS HDF5 的 `A/W/X_s/Y`，按 unit/cycle 分组并覆盖完整生命周期。
保持逐 cycle 下采样、P90 长度、逐 unit 传感器标准化、dead-sensor 置零、
头部 padding 和保留 tail 的截断。W 全局归一化后分别构造完整 cycle 的 u 和模型 W_seq；
不改变先验、FiLM 或 decoder 的条件路径。未见 test unit 的传感器统计按现有实现单独计算。

协议 `unsupervisedhi-ncmapss-v1` 按真实 flight 键关联分数：KGLD 保持 posterior mean 的线性 raw HI，
OCALD 使用 -score(mu_I)，Proposal-C 使用 Z。
仅在全部 dev 分数上拟合全局 MinMaxScaler，再 transform dev/test；
不逐机缩放、不 EWMA、不裁剪。test HI 可以超出 `[0, 1]`。
七项指标为 MAE、RMSE、MAPE、Monotonicity、Trendability、FC、MI；MI random_state=42。
指标含义、计算公式与汇总规则见 [健康指数评价指标](docs/HI_METRICS.md)，另列独立线性探测指标。
无 HI 参考时 MAE/RMSE/MAPE 为 null，RUL 仍用于 MI；FC 与旧 Prognosability 不能直接混用。
参考 HI 若无 cycle 列，按现有严格行序检查关联，其语义行序的独立核实限制保留。

## 运行产物与复现范围

训练并自动评估后保存 `config.yaml`、`best.pt`、`history.csv`、`metrics.json` 和 `scores.csv`。
普通训练和独立评估仍生成 dev/test 曲线；独立评估只保存评估结果及曲线。
归一化参数保存在 `metrics.json` 的 `metadata.scaling`，完整评估出处和配置保存在 `metadata`，
不再额外生成 `scaler.json` 或 `evaluation_config.yaml`。已有运行文件保持原样。
### 公共训练工具与随机种子

`utils/experiment.py` 负责读取训练 YAML、检查和创建新目录、收集运行环境与设备划分、
保存实际配置及追加历史记录。各训练入口自行控制采样、优化、阶段切换、早停与选模。
新增训练入口可参考[对比模型接入指南](docs/ADDING_BASELINE.md)。

KGLD、VAE 和 cVAE 的 `train.py` 入口可在独立 YAML 中显式指定初始化和训练种子。
例如在现有 `experiment` 节加入以下字段，保留已有的 `baseline_type` 等设置。

```yaml
experiment:
  seed: 17
```

- `seed` 控制 Python、NumPy 和 PyTorch 的随机初始化。CLI 在构建模型前调用
  `seed_run`。优先读取 `experiment.seed`，未指定时可用 `training.seed`，
  两个非空值不一致会报错。支持 0 到 4294967295 的整数。两者均未指定时不重置 RNG，
  实际训练种子记录为 `null`。直接调用 `train_model` 的消融脚本自行设种并记录。
- `split_seed` 控制 train/val 设备划分。KGLD 沿用数据集默认值 42，迁移模型要求 42。
- `sampler_seed` 记录采样的起始种子。KGLD 分层采样器从 42 开始，
  OCALD、Proposal-C 和 Residual 继续使用各自的 `training.seed` 初始化采样。
  改变 KGLD 的训练种子不会改变上述划分和采样种子。

`run_metadata` 记录已知的种子、缓存路径、训练和验证设备编号、软件版本与线程数。
KGLD 还记录初始化权重和训练起点 RNG 摘要，便于核对配对实验。

### Checkpoint 字段和选择策略

`utils/checkpoint.py` 保存调用方选中的状态。新标准文件包含 `model_type`、
`model_state_dict`、`optimizer_state_dict`、`model_config`、`config`、`epoch`、
`selection`、`seed`、`run_metadata` 和 `processed_data`。完整配置对应保存时刻，
训练结束后追加的配对审计信息见运行目录中的 `config.yaml`。

| 模型 | selection | 保存时机和专属信息 |
| --- | --- | --- |
| KGLD、VAE、cVAE | `minimum_validation_reconstruction` | 验证重构损失严格下降时更新，保留 `best_val_recon` 和 `decoder_use_W_summary` |
| KGLD 消融 | `minimum_validation_reconstruction` | 沿用主训练选模，按实验附加变体、阶段报告或专用类型 |
| OCALD | `last_epoch` | 联合训练取末轮，两阶段另存 `representation.pt`，最终 HI 评估使用 HI 阶段的 `best.pt` |
| Proposal-C | `last_epoch` | 保存最后一轮及阶段名称 |
| Residual-A/B | `last_epoch` | 保存末轮权重和 dev 拟合的 `residual_state`，含 PCA 与方向信息 |

历史 KGLD 权重可沿用原配置和显式 checkpoint 路径，缺省模型类型和 `oc_ivae`
均按 KGLD 家族识别，无需转换文件。新文件请配合对应运行的 `config.yaml` 评估，
模型结构和数据设置须与保存值一致。训练加载函数不完整恢复 scheduler、sampler 和 RNG，
没有精确续训 CLI。decoder 仍固定输出 14 个传感器，不支持任意 S。

## 验证与文档

运行完整测试。真实数据、历史权重和 GPU 结果需另行核验。

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

Residual 短窗口真实数据 smoke 示例，使用尚不存在的输出目录。

```bash
OPENBLAS_NUM_THREADS=8 python -m experiments.baselines.train_residual --config config/baselines/residual_a_short_window.yaml \
  --run-dir /tmp/residual_window_source/real_a --device cpu --threads 8 --smoke
OPENBLAS_NUM_THREADS=8 python -m experiments.baselines.train_residual --config config/baselines/residual_b_short_window.yaml \
  --run-dir /tmp/residual_window_source/real_b --device cpu --threads 8 --smoke
```

CUDA 配对实验须在启动 Python 前配置确定性计算环境。

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m experiments.ablation.run_w_summary_ablation \
  --output-dir runs/ablation/w_summary/v2 --device cuda --threads 2
```

[原始迁移验证记录](https://github.com/weixiyue/kgld/blob/63d530ef6b9cb0f49db01e3174880eda34e024f8/README.md#验证与文档)仅适用于对应提交。新实验以任务页、运行快照和测试记录为准。

## Phase 4 双分支先验与对照重复

KGLD 使用 [论文预算快照](config/ablation/kgld_prior.yaml)。每个 seed 的五组训练共享初始化、采样顺序和随机起点。审计字段在各自的 `config.yaml` 和 `history.csv`。训练入口使用无标签验证重构损失选模。

```bash
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
for seed in 42 43 44; do
  python -m experiments.ablation.run_knowledge_ablation --prior --seed "$seed" --device cuda \
    --output-dir "runs/ablation/prior/revision_v1/seed$seed"
done
python -m experiments.baselines.train_uihae --config config/baselines/uihae_fit_minmax.yaml \
  --device cuda --run-dir runs/training/uihae/phase4_fit_minmax_seed42
```

重复对照从各自实际快照派生。固定预算组只改训练 seed。H-CDE 的 300 步对照使用原 seed 42，改变轮数。

```bash
mkdir -p runs/analysis/phase4_inputs
python - <<'PY'
from pathlib import Path
import yaml

out = Path('runs/analysis/phase4_inputs')
sources = dict(proposal_cnn_c='runs/proposal_cnn_c',
               uihae='runs/training/uihae/v1_seed42', hcde='runs/training/hcde/v1_seed42')
for method, source in sources.items():
    jobs = [('repeat', 43), ('repeat', 44)]
    if method == 'hcde':
        jobs.append(('steps300', 42))
    for variant, seed in jobs:
        config = yaml.safe_load((Path(source) / 'config.yaml').read_text())
        config.pop('run_dir')
        config.pop('run_metadata')
        config['training']['seed'] = seed
        if variant == 'steps300':
            config['training']['epochs'] = 300
        with (out / f'{method}_{variant}_seed{seed}.yaml').open('x') as file:
            yaml.safe_dump(config, file, sort_keys=False)
PY
for method in proposal_cnn_c uihae hcde; do
  entry=${method%_c}
  for seed in 43 44; do
    python -m "experiments.baselines.train_$entry" --device cuda \
      --config "runs/analysis/phase4_inputs/${method}_repeat_seed$seed.yaml" \
      --run-dir "runs/training/$method/phase4_repeat_seed$seed"
  done
done
python -m experiments.baselines.train_hcde --device cuda \
  --config runs/analysis/phase4_inputs/hcde_steps300_seed42.yaml \
  --run-dir runs/training/hcde/phase4_steps300_seed42
```

评估复用公共 HI、冻结 OLS/Ridge 和交叉探测，完整预测留在新目录。可用 `--evaluate kgld_full_42` 单独评估指定运行。汇总时读取同一本地输出目录，要求完整的六台 test 设备及逐 flight 参考键。

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -m experiments.comparison.report_phase4 \
  --evaluate all --device cpu
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python -m experiments.comparison.report_phase4 \
  --aggregate runs/comparison/phase4_v1/test_aggregates.csv
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```

逐机复算字段、输出来源和实验预算见 [Phase 4 交付记录](docs/PROJECT_STATUS.md#phase-4-交付记录)。

## Phase 5 DS03 稳定性与成对比较

固定 seed 42–46，沿用 Phase 4 已验收的权重，新增 seed 45/46 的五个
KGLD 变体和 Hybrid AE，以及两套各自独立的 UIHAE 重复。请为重新运行选择
全新的输出目录。以下目录是本批正式产物的来源。

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m experiments.comparison.report_phase5 --diagnose
python -m experiments.comparison.report_phase5 --evaluate all --device cpu --threads 3
python -m experiments.comparison.report_phase5 --aggregate docs/PHASE5_TEST_AGGREGATES.csv
python -m experiments.comparison.report_phase5 --tables docs/PHASE5_TEST_AGGREGATES.csv
python -m unittest discover -s tests -v
```

`--diagnose` 读取 Phase 4 的 keyed 预测、冻网表征及训练历史。每个对照的标签
OLS 仅用 fit 设备，图中使用原生 HI。新增评估可通过
`--evaluate kgld_full_45 uihae_fit_minmax_43` 分批执行。数据和权重均由之前的
运行提供。论文表从 Phase 4 和 Phase 5 逐机统计复算，输出逐 seed、逐设备、
成对差和 3/5 seed 两组统计。

新训练沿用 Phase 4 命令与预算。KGLD 的正式运行在 GPU 上通过 PyTorch
`save_on_cpu` 暂存反传张量。具有足够显存时，可直接使用 Phase 4 的
`--prior` 命令并用评估的 `--prior-root` 参数指定其新目录。

```bash
for seed in 45 46; do
  CUDA_VISIBLE_DEVICES=0 python - "$seed" <<'PY'
import sys
from pathlib import Path

import torch
from experiments.ablation.run_knowledge_ablation import run_prior

seed = int(sys.argv[1])
torch.set_num_threads(2)
with torch.autograd.graph.save_on_cpu(pin_memory=True):
    run_prior(Path(f'runs/ablation/prior/phase5_v1_offload/seed{seed}'), seed, 'cuda')
PY
done
```

基线输入 YAML 分别由 `runs/proposal_cnn_c`、`runs/training/uihae/v1_seed42`
和 `runs/training/uihae/phase4_fit_minmax_seed42` 的实际快照派生。沿用上一节
删除 `run_dir` 和 `run_metadata`，只改 `training.seed` 的方式。每个任务
用 `train_proposal_cnn` 或 `train_uihae` 的原入口执行。例如未来可在
`runs/analysis/phase5_v1` 保留的派生 YAML 上重跑同 seed，指定新输出目录。

```bash
CUDA_VISIBLE_DEVICES=1 python -m experiments.baselines.train_uihae \
  --config runs/analysis/phase5_v1/uihae_fit_minmax_seed43.yaml --device cuda \
  --run-dir runs/training/uihae/phase5_fit_minmax_seed43
```

完整预定清单及本批证据见 [Phase 5 交付记录](docs/PROJECT_STATUS.md#phase-5-交付记录)。
