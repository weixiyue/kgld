"""Rebuild the DS03 FiLM factorial tables and flight-category comparisons."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.ablation.run_knowledge_ablation import FILM_VARIANTS
from experiments.comparison import report_phase4 as phase4, report_phase5 as phase5
from experiments.plot.style import REFERENCE, paper_style, save_figure

OUTPUT = Path('runs/comparison/phase6_v1')
PHASE5_CSV = Path('docs/PHASE5_TEST_AGGREGATES.csv')
PHASE6_CSV = Path('docs/PHASE6_TEST_AGGREGATES.csv')
FACTORIAL = ('full', 'fixed_both', *FILM_VARIANTS)
COHORT = {
    'kgld': (*phase4.PRIOR_VARIANTS, *FILM_VARIANTS),
    'proposal_cnn_c': ('repeat',),
    'uihae': ('repeat', 'fit_minmax'),
}
CATEGORY = {10: 'long', 11: 'long', 12: 'short', 13: 'long', 14: 'short', 15: 'medium'}
MODEL = ['method', 'variant']
METRICS = ['mae', 'rmse', 'macro_mae', 'macro_rmse', 'mon', 'tren', 'prog', 'mi']
KEYS = phase5.MODEL_KEYS


def new_cases():
    for seed in phase5.SEEDS:
        for variant in FILM_VARIANTS:
            yield 'kgld', variant, seed, Path(f'runs/training/kgld/phase6_v1_seed{seed}/{variant}')


def evaluate_new(output, device, seeds):
    for case in new_cases():
        if case[2] in seeds:
            phase4.evaluate_case(*case, output, device)


def extend_diagnostics(output, labels):
    diagnostic = output / 'diagnostics'
    diagnostic.mkdir(parents=True)
    prior_root = Path('runs/ablation/prior/phase5_v1_offload')
    rows = []
    for method, variant, seed, run in phase5.new_cases(prior_root):
        if method == 'kgld' and variant in phase5.DIAGNOSTIC_VARIANTS:
            directory = phase5.OUTPUT / phase4.case_id(method, variant, seed)
            rows.extend(phase5.audit_scores(directory, run, diagnostic, variant, seed, labels))
    pd.DataFrame(rows).to_csv(diagnostic / 'scalar_test_aggregates.csv', index=False)


def native_tables(output, phases):
    aggregates = pd.concat([pd.read_csv(path) for path in phases], ignore_index=True)
    cohort = {(method, variant) for method, variants in COHORT.items() for variant in variants}
    active = aggregates[pd.MultiIndex.from_frame(aggregates[MODEL]).isin(cohort)]
    native = active[active.output_type.eq('scaled_hi')].copy()
    expected = {(*case, seed) for case in cohort for seed in phase5.SEEDS}
    groups = native.groupby(KEYS)
    if set(groups.groups) != expected:
        raise ValueError('native leaderboard requires the prespecified cohort and five seeds')
    for _, group in groups:
        if len(group) != len(CATEGORY) or group.set_index('unit').n.to_dict() != phase4.TEST_COUNTS:
            raise ValueError('each seed and method must cover the same six test devices')
    pooled = groups[list(native.columns.difference(KEYS))].apply(phase5.pool_hi).reset_index()
    pooled.to_csv(output / 'native_by_seed.csv', index=False, mode='x')
    pooled.groupby(MODEL)[METRICS].agg(['mean', 'std']).to_csv(output / 'native_5_seeds.csv', mode='x')
    factorial = pooled.loc[pooled.method.eq('kgld') & pooled.variant.isin(FACTORIAL)]
    factorial = factorial.set_index(['variant', 'seed'])[METRICS]
    conditional = factorial.loc['no_film'] - factorial.loc['full']
    fixed = factorial.loc['no_prior_no_film'] - factorial.loc['fixed_both']
    deltas = pd.concat({
        'no_film_minus_full': conditional,
        'no_prior_no_film_minus_fixed_both': fixed,
        'interaction_conditional_minus_fixed': conditional - fixed,
    }, names=['comparison'])
    deltas.to_csv(output / 'film_contrasts_by_seed.csv', mode='x')
    deltas.groupby(level='comparison').agg(['mean', 'std']).to_csv(output / 'film_contrasts_5_seeds.csv', mode='x')

    probes = phase5.probe_table(active[active.method.eq('kgld') & active.variant.isin(FACTORIAL)
                                      & active.output_type.eq('representation')])
    probes.to_csv(output / 'labelled_probe_by_seed.csv', index=False, mode='x')
    probes.groupby(['variant', 'branch', 'target'])[['r2', 'mae', 'rmse']].agg(['mean', 'std']).to_csv(
        output / 'labelled_probe_5_seeds.csv', mode='x')
    return native, pooled


def native_category_tables(output, native, pooled):
    """Compute flight-weighted and equal-device errors in each fixed unit cohort."""
    native = native.assign(category=native.unit.map(CATEGORY),
                           mae=native.abs_error_sum / native.n,
                           rmse=np.sqrt(native.squared_error_sum / native.n))
    native.to_csv(output / 'native_by_unit.csv', index=False, mode='x')
    keys = [*KEYS, 'category']
    groups = native.groupby(keys)
    category = groups.agg(units=('unit', 'size'), n=('n', 'sum'), abs_error_sum=('abs_error_sum', 'sum'),
                          squared_error_sum=('squared_error_sum', 'sum'),
                          macro_mae=('mae', 'mean'), macro_rmse=('rmse', 'mean'))
    category['mae'] = category.abs_error_sum / category.n
    category['rmse'] = np.sqrt(category.squared_error_sum / category.n)
    category.to_csv(output / 'native_by_category_and_seed.csv', mode='x')
    errors = METRICS[:4]
    category.groupby([*MODEL, 'category'])[errors].agg(['mean', 'std']).to_csv(
        output / 'native_by_category_5_seeds.csv', mode='x')

    pooled = pooled.set_index(KEYS).sort_index()
    overall = category.groupby(level=KEYS).sum()
    reconstructed = pd.DataFrame({
        'n': overall.n,
        'mae': overall.abs_error_sum / overall.n,
        'rmse': np.sqrt(overall.squared_error_sum / overall.n),
        'macro_mae': (category.macro_mae * category.units).groupby(level=KEYS).sum() / overall.units,
        'macro_rmse': (category.macro_rmse * category.units).groupby(level=KEYS).sum() / overall.units,
    })
    pd.testing.assert_frame_equal(reconstructed, pooled[['n', *errors]], rtol=2e-14, atol=2e-14, check_dtype=False)


def plot_native_curves(output, figures, labels, native):
    import matplotlib.pyplot as plt

    for method, variants in COHORT.items():
        for variant in variants:
            files, frames = [], []
            for seed in phase5.SEEDS:
                archived = phase4.archived_hi(method, variant, seed)
                root = output if variant in FILM_VARIANTS else (
                    phase4.OUTPUT if seed < 45 and not (variant == 'fit_minmax' and seed > 42) else phase5.OUTPUT)
                directory = archived or root / phase4.case_id(method, variant, seed) / 'hi'
                rows, scores = phase4.hi_statistics(directory, labels)
                expected = native.loc[native.method.eq(method) & native.variant.eq(variant) &
                                      native.seed.eq(seed)].set_index('unit').sort_index()
                actual = pd.DataFrame(rows).set_index('unit').sort_index()
                pd.testing.assert_frame_equal(
                    actual[['n', 'abs_error_sum', 'squared_error_sum', 'checkpoint_sha256']],
                    expected[['n', 'abs_error_sum', 'squared_error_sum', 'checkpoint_sha256']],
                    rtol=2e-14, atol=2e-14)
                files.append(directory / 'scores.csv')
                frames.append(scores.loc[scores.split.eq('test'), ['unit', 'cycle', 'hi', 'hi_gt']])

            with paper_style():
                fig, axes = plt.subplots(2, 3, figsize=(9, 5.2), sharey=True, layout='constrained')
                for axis, (unit, category) in zip(axes.flat, CATEGORY.items()):
                    reference = frames[0].loc[frames[0].unit.eq(unit)]
                    cycle = reference.cycle.to_numpy()
                    predictions = np.stack([frame.loc[frame.unit.eq(unit), 'hi'] for frame in frames])
                    axis.plot(cycle, reference.hi_gt, '--', color=REFERENCE, label='Reference')
                    axis.fill_between(cycle, predictions.min(axis=0), predictions.max(axis=0),
                                      color='tab:blue', alpha=.15, label='Five-seed range')
                    for index, seed in enumerate(phase5.SEEDS):
                        axis.plot(cycle, predictions[index], color='tab:blue', alpha=.35, lw=.65,
                                  label='Individual seeds' if index == 0 else None)
                    axis.plot(cycle, predictions.mean(axis=0), color='tab:blue', label='Five-seed mean')
                    axis.set(title=f'U{unit} ({category})', xlabel='Flight cycle')
                    axis.grid(axis='y')
                for axis in axes[:, 0]:
                    axis.set_ylabel('Health indicator')
                fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncol=4)
                save_figure(fig, figures, f'{method}_{variant}', sources=files, split='test',
                            units=list(CATEGORY), seeds=list(phase5.SEEDS), band='pointwise min–max')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--figures-dir', type=Path, default=Path('runs/figures/phase6_v1'))
    parser.add_argument('--csv', type=Path, default=PHASE6_CSV)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--evaluate', type=int, choices=phase5.SEEDS, nargs='+')
    action.add_argument('--diagnose', action='store_true')
    action.add_argument('--aggregate', action='store_true')
    action.add_argument('--tables', action='store_true')
    action.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    output = args.output_dir
    if args.evaluate:
        evaluate_new(output, args.device, args.evaluate)
    elif args.diagnose:
        extend_diagnostics(output, phase5.reference_labels())
    elif args.aggregate:
        phase5.summarize(output, args.csv, new_cases(), phase5.reference_labels())
    elif args.tables:
        output.mkdir(parents=True, exist_ok=True)
        native, pooled = native_tables(output, (phase5.PHASE4_CSV, PHASE5_CSV, args.csv))
        native_category_tables(output, native, pooled)
    else:
        native = pd.read_csv(output / 'native_by_unit.csv', float_precision='round_trip')
        plot_native_curves(output, args.figures_dir, phase5.reference_labels(), native)


if __name__ == '__main__':
    main()
