"""Assemble DS03 manuscript tables and point to their six-unit curve evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.comparison import report_phase4 as phase4, report_phase5 as phase5
from experiments.comparison import report_phase6 as phase6, report_phase7 as phase7, report_phase8 as phase8
from experiments.plot.style import REFERENCE, method_color, paper_style, save_figure
from experiments.probe import evaluate_hcde_pc1 as pc1

PAPER = Path('runs/comparison/phase9_v1/paper')
FIGURES = Path('runs/figures/phase9_v1')
METRICS = phase7.METRICS
UNITS = tuple(phase4.TEST_COUNTS)
COMMON = 'DS03 offline per-engine X standardization'
FIT_MINMAX = 'DS03 fit-only Min-Max inputs'


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def checked_groups(frame, keys):
    groups = frame.groupby(keys, dropna=False, sort=False)
    for _, group in groups:
        if len(group) != 6 or group.set_index('unit').n.to_dict() != phase4.TEST_COUNTS:
            raise ValueError('manuscript table requires the six original DS03 test units')
    return groups


def pool_hi(frame, keys, *, include_mape=True):
    groups = checked_groups(frame, keys)
    return groups[list(frame.columns.difference(keys))].apply(phase5.pool_hi, include_mape=include_mape).reset_index()


def summarize(frame, keys, metrics):
    grouped = frame.groupby(keys, sort=False)
    result = grouped[metrics].agg(['mean', 'std'])
    result.columns = [f'{metric}_{statistic}' for metric, statistic in result.columns]
    result.insert(0, 'seed_count', grouped.seed.nunique())
    return result.reset_index()


def direct_hi_tables(output):
    recent = read(phase6.OUTPUT/'native_by_seed.csv')
    rows = []
    for method, variant, name, preprocessing, epochs in [
        ('kgld', 'full', 'KGLD Full', COMMON, 200),
        ('proposal_cnn_c', 'repeat', 'Hybrid AE', COMMON, 50),
        ('uihae', 'repeat', 'UIHAE', COMMON, 20),
        ('uihae', 'fit_minmax', 'UIHAE', FIT_MINMAX, 20),
    ]:
        group = recent.query('method == @method and variant == @variant').copy()
        if len(group) != 5 or set(group.seed) != set(phase5.SEEDS):
            raise ValueError(f'{method}/{variant}: missing the original five seeds')
        rows.append(group.assign(label=name, preprocessing=preprocessing, epochs=epochs,
                                 label_use='HI/RUL for evaluation only'))
    main = summarize(pd.concat(rows), ['label', 'preprocessing', 'epochs', 'label_use'], METRICS)
    for name, protocol in [('standardized', COMMON), ('fit_minmax', FIT_MINMAX)]:
        main[main.preprocessing.eq(protocol)].to_csv(output/f'table_ii_native_5_{name}.csv', index=False)

    old = read('docs/PHASE2_TEST_AGGREGATES.csv').query('output_type == "scaled_hi"')
    historical = pool_hi(old, ['method'], include_mape=False)
    sources = {
        'KGLD': ('unknown', 200, 'historical Full'), 'Proposal-C': ('42', 50, 'flight encoder'),
        'Residual-A': ('42', 20, 'short windows'), 'Residual-B': ('42', 50, 'short windows'),
        'Contrastive HI (DS03)': ('42', 500, 'flight encoder with early-cycle OC-SVM'),
    }
    historical[['seed', 'epochs', 'input_path']] = pd.DataFrame(
        [sources[name] for name in historical.method], index=historical.index)
    historical['preprocessing'] = COMMON
    historical['label_use'] = 'HI/RUL for evaluation only'
    historical['seed_count'] = 1
    columns = ['method', 'seed', 'seed_count', 'epochs', 'input_path', 'preprocessing', 'label_use', *METRICS]
    recent_hi = historical.method.eq('Contrastive HI (DS03)')
    historical.loc[recent_hi, columns].to_csv(output/'table_ii_native_recent_single.csv', index=False)
    historical.loc[~recent_hi, columns].to_csv(output/'table_ii_native_archival_single.csv', index=False)


def ablation_tables(output):
    panels = [
        ('iii_factorial', phase6.OUTPUT, dict(full='Full', fixed_both='Fixed both priors',
            no_film='No FiLM', no_prior_no_film='Fixed both priors and no FiLM')),
        ('iv_losses', phase7.OUTPUT, dict(full='Full', no_hsic='No HSIC',
            no_pairwise='No pairwise ranking', no_spearman='No Spearman')),
    ]
    for table, source, variants in panels:
        native = read(source/'native_by_seed.csv')
        native = native[native.method.eq('kgld') & native.variant.isin(variants)]
        native = native.assign(label=native.variant.map(variants), preprocessing=COMMON, epochs=200,
                               label_use='HI/RUL for evaluation only')
        summarize(native, ['label', 'preprocessing', 'epochs', 'label_use'], METRICS).to_csv(
            output/f'table_{table}.csv', index=False)


def frozen_tables(output):
    phase2 = read('docs/PHASE2_TEST_AGGREGATES.csv')
    frame = phase2[phase2.method.eq('Frame Projections')].assign(
        output_type=lambda df: df.output_type.map({'frozen_representation_ols': 'representation',
                                                   'frozen_representation_ridge': 'representation_ridge'}))
    phase3 = read('docs/PHASE3_TEST_AGGREGATES.csv').query('target == "HI"')
    frozen = pd.concat([phase3[phase3.output_type.isin(('representation', 'representation_ridge'))], frame])
    keys = ['method', 'output_type']
    checked_groups(frozen, keys)
    rows = phase5.probe_table(frozen, probe_keys=keys)
    metadata = {
        'kgld_mu_d': ('KGLD mu_d', 'unknown', '200 epochs'), 'kgld_mu_c': ('KGLD mu_c', 'unknown', '200 epochs'),
        'proposal_c': ('Hybrid AE', '42', '50 epochs'), 'hcde_slow': ('H-CDE slow', '42', '60 updates'),
        'hcde_fast': ('H-CDE fast', '42', '60 updates'), 'contrastive_hi': ('Contrastive HI encoder', '42', '500 updates'),
        'Frame Projections': ('Frame Projections', '42', '50 + 25 epochs'),
    }
    rows[['label', 'seed', 'budget']] = pd.DataFrame([metadata[name] for name in rows.method], index=rows.index)
    rows['seed_count'] = 1
    rows['preprocessing'] = COMMON
    rows['label_use'] = rows.output_type.map({'representation': 'HI-labelled fit-only OLS',
                                              'representation_ridge': 'HI-labelled fit; validation selects ridge alpha'})
    rows.drop(columns='method').to_csv(output/'table_v_frozen_single.csv', index=False)

    old = read(phase5.PHASE4_CSV)
    slow = old.query('method == "hcde" and branch == "slow" and target == "HI"')
    keys = ['variant', 'seed', 'output_type']
    checked_groups(slow, keys)
    repeated = phase5.probe_table(slow, probe_keys=keys)
    repeated['updates'] = repeated.variant.map({'repeat': 60, 'steps300': 300})
    repeated['preprocessing'] = COMMON
    repeated['label_use'] = repeated.output_type.map({'representation': 'HI-labelled fit-only OLS',
                                                       'representation_ridge': 'HI-labelled fit; validation selects ridge alpha'})
    summarize(repeated, ['updates', 'preprocessing', 'output_type', 'label_use'], ['mae', 'rmse', 'r2']).to_csv(
        output/'table_v_hcde_slow_by_budget.csv', index=False)


def pc1_tables(output, evaluation, csv):
    stats = read(csv)
    by_seed = pool_hi(stats, ['variant', 'seed'])
    projections = json.loads((evaluation/'projection_index.json').read_text())
    usable = {row['case']: row for row in projections if 'unavailable' not in row}
    details = [usable[phase4.case_id('hcde', row.variant, row.seed)] for row in by_seed.itertuples()]
    by_seed = by_seed.assign(updates=[m['training_steps'] for m in details], preprocessing=COMMON,
                            label_use='HI/RUL for evaluation only',
                            pc1_variance_ratio=[m['explained_variance_ratio'] for m in details],
                            fit_spearman=[m['fit_mean_spearman'] for m in details],
                            direction=[m['direction_rule'] for m in details],
                            dev_score_min=[m['scaling']['data_min_'][0] for m in details],
                            dev_score_max=[m['scaling']['data_max_'][0] for m in details])
    columns = ['seed', 'updates', 'preprocessing', 'label_use', 'pc1_variance_ratio', 'fit_spearman',
               'direction', 'dev_score_min', 'dev_score_max', *METRICS]
    by_seed[columns].to_csv(output/'table_ii_hcde_pc1_by_seed.csv', index=False)
    summarize(by_seed, ['updates', 'preprocessing', 'label_use'], METRICS).to_csv(
        output/'table_ii_hcde_pc1_by_budget.csv', index=False)
    unit = stats.assign(mae=stats.abs_error_sum/stats.n, rmse=np.sqrt(stats.squared_error_sum/stats.n),
                        category=stats.unit.map(phase6.CATEGORY))
    unit[['variant', 'seed', 'unit', 'category', 'n', 'mae', 'rmse', 'monotonicity', 'signed_trendability', 'mi']
         ].to_csv(output/'table_ii_hcde_pc1_by_unit.csv', index=False)


def draw_curves(files, seeds, figures, name, label):
    import matplotlib.pyplot as plt

    labels = phase5.reference_labels().query('split == "test"').reset_index(drop=True)
    frames = []
    for file in files:
        frame = read(file).query('split == "test"').sort_values(['unit', 'cycle']).reset_index(drop=True)
        pd.testing.assert_frame_equal(frame[['split', 'unit', 'cycle', 'hi_gt', 'rul']], labels)
        frames.append(frame)
    with paper_style():
        fig, axes = plt.subplots(2, 3, figsize=(9, 5.2), sharey=True, layout='constrained')
        for axis, unit in zip(axes.flat, UNITS, strict=True):
            reference = labels[labels.unit.eq(unit)]
            cycle = reference.cycle.to_numpy()
            values = np.stack([frame.loc[frame.unit.eq(unit), 'hi'] for frame in frames])
            color = method_color(label)
            axis.plot(cycle, reference.hi_gt, '--', color=REFERENCE, label='Reference HI')
            if len(seeds) > 1:
                axis.fill_between(cycle, values.min(axis=0), values.max(axis=0), color=color, alpha=.17,
                                  label='Pointwise seed range')
                for trajectory in values:
                    axis.plot(cycle, trajectory, color=color, alpha=.3, linewidth=.7)
            axis.plot(cycle, values.mean(axis=0), color=color, label=label)
            axis.set(title=f'U{unit} ({phase6.CATEGORY[unit]})', xlabel='Flight cycle')
            axis.grid(axis='y')
        for axis in axes[:, 0]:
            axis.set_ylabel('Health indicator')
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncol=3)
        save_figure(fig, figures, name, sources=files, units=UNITS, split='test', seeds=seeds,
                    band='pointwise min–max' if len(seeds) > 1 else None)


def curve_index(evaluation, figures):
    archive = Path('runs/figures/phase6_v1')
    rows = [dict(group='native HI', figure=str(archive/name), seeds='42–46', protocol=protocol)
            for name, protocol in [('kgld_full.pdf', COMMON), ('proposal_cnn_c_repeat.pdf', COMMON),
                                   ('uihae_repeat.pdf', COMMON), ('uihae_fit_minmax.pdf', FIT_MINMAX)]]
    for budget in (60, 300):
        variant = f'pc1_{budget}'
        seeds = [seed for seed in ((42, 43, 44) if budget == 60 else (42,))
                 if (evaluation/phase4.case_id('hcde', variant, seed)/'scores.csv').is_file()]
        if seeds:
            files = [evaluation/phase4.case_id('hcde', variant, seed)/'scores.csv' for seed in seeds]
            name = f'hcde_{variant}'
            draw_curves(files, seeds, figures, name, f'H-CDE + PC1 ({budget} updates)')
            rows.append(dict(group='unlabelled adaptation', figure=str(figures/f'{name}.pdf'),
                             seeds=', '.join(map(str, seeds)), protocol=COMMON))
    for variant, label in [('full', 'KGLD Full'), ('no_spearman', 'KGLD without Spearman')]:
        seeds = (*phase5.SEEDS, *phase8.SEEDS)
        files = []
        for seed in seeds:
            if seed >= 47:
                root = phase8.OUTPUT
            elif variant == 'no_spearman':
                root = phase7.OUTPUT
            else:
                root = phase4.OUTPUT if seed < 45 else phase5.OUTPUT
            files.append(root/phase4.case_id('kgld', variant, seed)/'hi'/'scores.csv')
        name = f'spearman_sensitivity_{variant}'
        draw_curves(files, seeds, figures, name, label)
        rows.append(dict(group='ten-pair sensitivity', figure=str(figures/f'{name}.pdf'), seeds='42–51', protocol=COMMON))
    return pd.DataFrame(rows).assign(units='10, 11, 12, 13, 14, 15')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=PAPER)
    parser.add_argument('--figures-dir', type=Path, default=FIGURES)
    parser.add_argument('--evaluation-dir', type=Path, default=pc1.OUTPUT)
    parser.add_argument('--csv', type=Path, default=pc1.CSV)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    direct_hi_tables(output)
    ablation_tables(output)
    frozen_tables(output)
    if args.csv.is_file():
        pc1_tables(output, args.evaluation_dir, args.csv)
    index = curve_index(args.evaluation_dir, args.figures_dir)
    index.to_csv(output/'six_unit_curve_index.csv', index=False)
    # Existing manuscript-ready panels are indexed in place to keep one source copy.
    tables = {
        'Table III: paired FiLM and prior': [phase6.OUTPUT/name for name in
            ('native_5_seeds.csv', 'film_contrasts_by_seed.csv', 'film_contrasts_5_seeds.csv', 'labelled_probe_5_seeds.csv')],
        'Table IV: paired losses': [phase7.OUTPUT/name for name in
            ('native_5_seeds.csv', 'paired_by_seed.csv', 'paired_5_seeds.csv', 'labelled_probe_5_seeds.csv')],
        'Supplement: Spearman sensitivity': [phase8.OUTPUT/cohort/name for cohort in ('new_5', 'old_5', 'combined_10')
            for name in ('native_summary.csv', 'paired_by_seed.csv', 'mae_stability.csv', 'health_probe_summary.csv')],
    }
    with (output/'reused_table_index.csv').open('x') as file:
        pd.DataFrame([dict(panel=panel, path=str(path), sha256=pc1.sha256(path))
                      for panel, paths in tables.items() for path in paths]).to_csv(file, index=False)


if __name__ == '__main__':
    main()
