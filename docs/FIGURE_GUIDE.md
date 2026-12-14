# 论文图片生成指南

在项目根目录运行命令。首次分析由 `experiments/analysis/` 读取模型或数据、关联 flight、提取潜变量和工况信息，保存可复查的数值。后续只需把导出的表格和说明文件交给 `experiments/plot/`。独立绘图不读取 checkpoint、HDF5，不运行网络、评估、PCA 拟合或 HI 缩放。无显示器时可设置 `export MPLBACKEND=Agg`。

## 只做分析

三个入口默认仍生成原诊断图。加上 `--no-plot` 会保留完整分析数据，包括 HI 箭头几何、PCA 参数和连续工况的色条范围。选择尚未使用的分析目录，前两条命令使用同一份已确认的模型。已有导出时可直接跳到重绘。

```bash
python -m experiments.analysis.visualize_kgld_latent --config runs/kgld/config.yaml --checkpoint runs/kgld/best.pt --output-dir runs/analysis/latent/v1 --no-plot
python -m experiments.analysis.visualize_latent_flight_category --config runs/kgld/config.yaml --checkpoint runs/kgld/best.pt --output-dir runs/analysis/flight_category/v1 --no-plot
python -m experiments.analysis.visualize_continuous_conditions --latent-dir runs/analysis/flight_category/v1 --output-dir runs/analysis/continuous_conditions/v1 --no-plot
```

## 输入与输出

下表中的模块均位于 `experiments.plot`。每个文件前缀对应 `.pdf`、`.png` 和 `.meta.json`。

| 模块 | 输入文件 | 前缀 |
|---|---|---|
| plot_kgld_latent | latent_points.csv、projection.json | latent_space |
| plot_latent_flight_category | latent_features.csv、test_projection.csv、pca_parameters.json、metadata.json | latent_flight_category |
| plot_continuous_conditions | plot_data.csv、metadata.json | continuous_condition_latent |
| plot_latent_summary | 上述退化空间和 flight 类别两组文件 | latent_summary |
| plot_hi_curves | scores.csv，可附 metrics.json | hi_curves_test 或 hi_curves_dev |
| plot_hi_comparison | 四份 scores.csv | --output 指定的前缀 |
| plot_main_comparison | main_results.csv，可附 manifest.yaml 和 summary.json | main_comparison |
| plot_ablation | loss_ablation.csv 或 comparison.csv | --name 指定的前缀 |

## 从历史结果重绘

```bash
out=runs/figures/latent/v1
python -m experiments.plot.plot_kgld_latent --input-dir runs/kgld_latent_visualization --output-dir "$out"
python -m experiments.plot.plot_latent_flight_category --input-dir runs/kgld_latent_flight_category --output-dir "$out"
python -m experiments.plot.plot_continuous_conditions --input-dir runs/kgld_continuous_conditions --output-dir "$out"
python -m experiments.plot.plot_latent_summary --health-dir runs/kgld_latent_visualization --operating-dir runs/kgld_latent_flight_category --output-dir "$out"
```

新分析可将输入目录替换为上一节的输出。箭头指向训练所得 HI 增大方向。Fc 保留原始类别编号。工况图复用完整 dev 拟合的 PCA 和 test 坐标，Mach 无量纲，高度为 dev 标准分。组合图交叉检查两份导出记录的 checkpoint SHA256、配置和缓存路径、样本键、潜变量、HI 关系与 PCA 投影。原文件真实性由分析时的检查保障，重绘无法证明原始权重或缓存后来是否变动。

组合图在首次生成时还会写入兼容文件 `plot_data.csv` 和 `metadata.json`。已有任一文件时两者均保留，当前图片来源以 `latent_summary.meta.json` 为准。更换上游数据时请使用新版本目录。

## HI 与主实验

```bash
out=runs/figures/main/v1
python -m experiments.plot.plot_hi_curves --input-dir runs/kgld --output-dir "$out" --split test --units 10 12 --dpi 600
python -m experiments.plot.plot_main_comparison --input-dir runs/comparison/main_v1 --output-dir "$out" --metrics mae rmse mon tren fc mi
evaldir=runs/comparison/main_v1/evaluations
python -m experiments.plot.plot_hi_comparison --unit 12 --split test --kgld "$evaldir/kgld/scores.csv" --proposal-c "$evaldir/proposal_cnn_c/scores.csv" --residual-a "$evaldir/residual_a_short_window/scores.csv" --residual-b "$evaldir/residual_b_short_window/scores.csv" --output "$out/hi_unit12"
```

单模型默认显示 test 全部 unit，每台发动机单独按 cycle 排序。没有参考 HI 时发出警告并仅画预测，部分缺失时报错。预测超出 [0,1] 的部分完整保留。四模型图要求相同的 cycle 和参考值。

主实验按清单顺序展示 CSV 中已有的方法，无清单时沿用表格顺序。若提示结果不完整，请先核对 summary.json 中失败或跳过的记录。点代表表中一次实验的值，缺失标为 N/A。每项指标独立刻度，↑ 越大越好，↓ 越小越好。省略 `--metrics` 可显示表内全部支持指标。

## 消融

```bash
out=runs/figures/ablation/v1
python -m experiments.plot.plot_ablation --input-file runs/loss_ablation/loss_ablation.csv --output-dir "$out" --name loss_ablation
python -m experiments.plot.plot_ablation --input-file runs/knowledge_ablation/comparison.csv --output-dir "$out" --name knowledge_ablation
python -m experiments.plot.plot_ablation --input-file runs/ablation/w_summary/v1/comparison.csv --output-dir "$out" --name w_summary
```

最后一条需已有 W-summary 配对表。损失与知识消融保留 test 变体顺序。配对图分开显示 dev/test，true 为使用 W-summary，false 为关闭。Δ 直接读取 false_minus_true，其正负需结合指标方向解读。可按需传入 `--metrics mae rmse`。

## 修改样式和追溯来源

- 修改 `experiments/plot/style.py` 的 SERIF、CHINESE 和 paper_style 中的字号、线宽、网格及间距。默认依次选择已安装的 Times New Roman、STIXGeneral、Liberation Serif、DejaVu Serif。中文标签需本机有支持相应字形的字体。数学使用 STIX，无需 LaTeX。
- 在 METHOD_COLORS 指定模型颜色，未列出的方法按名称摘要稳定选色。COLORS 按 Fc 1/2/3 排列，CONTINUOUS 控制连续色图。改图时保留类别含义与色条范围。
- 单栏和双栏宽度常量 SINGLE、DOUBLE 分别为 3.5 和 7.2 英寸。用 `figsize=(DOUBLE, 4.8)` 等指定版面，专门设计的多面板潜变量图保留独立尺寸。PDF 保留矢量文字和线条，PNG 默认 300 DPI，传入 `--dpi 600` 可提升分辨率。
- `.meta.json` 记录源文件路径及 SHA256、已知 checkpoint 摘要、选择的样本或方法、绘图参数、字体、画布尺寸与输出文件。查论文结果时先核对输入摘要，再沿清单和 summary.json 定位训练目录与权重。
- 正式图片分别存放在 `runs/figures/{main,ablation,latent,supplementary}/<版本>/`。不同前缀可共用目录，前缀用英文字母或数字开头，可含下划线和短横线。任一同名输出存在时默认拒绝写入。仅对自己生成的草稿使用 `--overwrite`，只替换该前缀的图和来源记录。正式版本请另建 v2 等目录。
- 新增图片先确认必要信息已从分析导出，再在 plot 下添加有 main 入口的模块。校验键、来源和有限值，在 paper_style 上下文中绘制，调用 save_figure 并传入 sources 与选择参数。在临时目录用合成数据检查坐标、标注、来源和覆盖保护，最后核对实际版面并补充命令。
