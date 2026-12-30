"""Evaluate the fixed DS03 repeat schedule and audit the Phase 4 score anomaly."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

from experiments.comparison import report_phase4 as phase4
from experiments.plot.plot_hi_comparison import read_engine
from experiments.plot.style import REFERENCE as REFERENCE_COLOR, paper_style, save_figure
from experiments.probe.evaluate_cross_probes import (
    KEYS, PARTITION, condition_targets, read_probe, sufficient_statistics,
)
from utils.linear_probe import fit_linear_probes

SEEDS = (42, 43, 44, 45, 46)
DIAGNOSTIC_VARIANTS = ('full', 'fixed_d', 'fixed_both')
OUTPUT = Path('runs/comparison/phase5_v1')
PHASE4_CSV = Path('docs/PHASE4_TEST_AGGREGATES.csv')
MODEL_KEYS = ['method', 'variant', 'seed']
MAIN_VARIANTS = {
    'kgld': phase4.PRIOR_VARIANTS,
    'proposal_cnn_c': ('repeat',),
    'uihae': ('repeat', 'fit_minmax'),
}


def new_cases(prior_root):
    for seed in SEEDS[3:]:
        for variant in phase4.PRIOR_VARIANTS:
            yield 'kgld', variant, seed, prior_root / f'seed{seed}' / variant
        for method in ('proposal_cnn_c', 'uihae'):
            yield method, 'repeat', seed, Path(f'runs/training/{method}/phase5_repeat_seed{seed}')
    for seed in SEEDS[1:]:
        yield 'uihae', 'fit_minmax', seed, Path(f'runs/training/uihae/phase5_fit_minmax_seed{seed}')


def reference_labels():
    reference = pd.read_csv(phase4.REFERENCE / 'scores.csv', float_precision='round_trip')
    return reference[[*KEYS, 'hi_gt', 'rul']].sort_values(KEYS).reset_index(drop=True)


def audit_scores(directory, run, output, variant, seed, labels):
    """Compare native scale and the two label-assisted readouts on identical flights."""
    hi_rows, scores = phase4.hi_statistics(directory / 'hi', labels)
    predictions, metadata, _ = read_probe(directory / 'mu_d')
    predictions = predictions.sort_values(KEYS).reset_index(drop=True)
    if (not predictions[[*KEYS, 'hi_gt', 'score', 'hi']].equals(
            scores[[*KEYS, 'hi_gt', 'score', 'hi']].reset_index(drop=True))
            or metadata['metadata']['checkpoint']['sha256'] != hi_rows[0]['checkpoint_sha256']):
        raise ValueError('native evaluation and health probe do not share scores and checkpoint')

    keys = predictions[[*KEYS, 'probe_split', 'hi_gt']]
    features = pd.read_csv(directory / 'mu_d/probe_features.csv', float_precision='round_trip')
    features = features.sort_values(KEYS).reset_index(drop=True)
    if not features[[*KEYS, 'probe_split']].equals(keys[[*KEYS, 'probe_split']]):
        raise ValueError('mu_d features and raw HI keys differ')
    design = pd.concat([keys, features.filter(regex='^representation_')], axis=1)
    design['hi'] = predictions['score']
    split = {key: metadata['metadata'][key] for key in PARTITION}
    fitted, reports, params = fit_linear_probes(
        design[design.split.eq('dev')], design[design.split.eq('test')], split)
    fitted = fitted.rename(columns={'hi': 'raw_score'})
    fitted['native_hi'] = predictions.set_index(KEYS).hi.reindex(pd.MultiIndex.from_frame(fitted[KEYS])).to_numpy()
    if not np.allclose(fitted.predicted_hi_representation, predictions.set_index(KEYS)
                       .predicted_hi_representation.reindex(pd.MultiIndex.from_frame(fitted[KEYS])),
                       rtol=0, atol=2e-13):
        raise ValueError('two-dimensional probe differs from Phase 4')
    reports.pop('unprobed_hi')  # The input column for the scalar probe holds raw scores.
    results = output / phase4.case_id('kgld', variant, seed)
    results.mkdir()
    fitted.to_csv(results / 'labelled_probe_predictions.csv', index=False)
    (results / 'labelled_probe.json').write_text(json.dumps(
        dict(partition=split, metrics=reports, parameters=params), indent=2, allow_nan=False))

    dev = fitted[fitted.split.eq('dev')]
    minimum, maximum = dev.raw_score.min(), dev.raw_score.max()
    scaling = json.loads((directory / 'hi/metrics.json').read_text())['metadata']['scaling']
    np.testing.assert_allclose([minimum, maximum], scaling['data_min_'] + scaling['data_max_'], rtol=0, atol=0)
    bounds = fitted.loc[fitted.split.eq('dev') & fitted.raw_score.isin((minimum, maximum)),
                        [*KEYS, 'probe_split', 'raw_score']]
    bounds.to_csv(results / 'dev_endpoints.csv', index=False)
    diagnostics = []
    for partition, frame in fitted.groupby('probe_split'):
        score = frame.raw_score
        q = score.quantile([0, .01, .05, .25, .5, .75, .95, .99, 1])
        below, above = score.lt(minimum), score.gt(maximum)
        diagnostics.append(dict(
            partition=partition, n=len(frame), **{f'q_{p:g}': value for p, value in q.items()},
            distinct=score.nunique(), raw_std=score.std(ddof=0), dev_range=maximum-minimum,
            below_dev=int(below.sum()), above_dev=int(above.sum()), outside_dev_fraction=(below | above).mean(),
        ))
    pd.DataFrame(diagnostics).to_csv(results / 'raw_score_distribution.csv', index=False)

    units = []
    for (partition, unit), frame in fitted.groupby(['probe_split', 'unit']):
        frame = frame.sort_values('cycle')
        error = frame.native_hi - frame.hi_gt
        thirds = np.array_split(error.to_numpy(), 3)
        units.append(dict(
            partition=partition, unit=unit, n=len(frame), bias=error.mean(), mae=error.abs().mean(),
            rmse=np.sqrt(np.mean(error**2)), first_hi=frame.native_hi.iloc[0], last_hi=frame.native_hi.iloc[-1],
            first_reference=frame.hi_gt.iloc[0], last_reference=frame.hi_gt.iloc[-1],
            spearman_cycle=spearmanr(frame.native_hi, frame.cycle).statistic,
            spearman_reference=spearmanr(frame.native_hi, frame.hi_gt).statistic,
            pearson_reference=frame.native_hi.corr(frame.hi_gt),
            **{f'{part}_{kind}': func(values) for part, values in zip(('early', 'middle', 'late'), thirds)
               for kind, func in [('bias', np.mean), ('mae', lambda values: np.abs(values).mean())]},
        ))
    pd.DataFrame(units).to_csv(results / 'unit_diagnostics.csv', index=False)

    history = pd.read_csv(run / 'history.csv')
    stages = history[history.epoch.isin([1, 10, 11, 25, 26, history.epoch.iloc[-1],
                                        history.loc[history.val_recon.idxmin(), 'epoch']])]
    stages.to_csv(results / 'loss_snapshots.csv', index=False)
    test = fitted[fitted.probe_split.eq('test')]
    rows = sufficient_statistics(test, 'predicted_hi_hi', 'hi_gt')
    return [dict(method='kgld', variant=variant, seed=seed, protocol='ds03_offline_common',
                 output_type='raw_score_ols', branch='hi_head', target='HI',
                 checkpoint_sha256=hi_rows[0]['checkpoint_sha256'], dimension=1,
                 rank=params['hi']['rank'], **row) for row in rows]


def plot_seed_curves(output, variant):
    import matplotlib.pyplot as plt

    files = [phase4.OUTPUT / phase4.case_id('kgld', variant, seed) / 'hi/scores.csv' for seed in SEEDS[:3]]
    units = [10, 12, 15]
    with paper_style():
        fig, axes = plt.subplots(1, len(units), figsize=(8.1, 2.8), sharey=True, layout='constrained')
        for axis, unit in zip(axes, units):
            reference = read_engine(files[0], unit, 'test')
            axis.plot(reference.cycle, reference.hi_gt, '--', color=REFERENCE_COLOR, label='Reference')
            for seed, file in zip(SEEDS[:3], files):
                result = read_engine(file, unit, 'test')
                np.testing.assert_array_equal(result[['cycle', 'hi_gt']], reference[['cycle', 'hi_gt']])
                axis.plot(result.cycle, result.hi, label=f'Seed {seed}')
            axis.set(title=f'Unit {unit}', xlabel='Flight cycle')
            axis.grid(axis='y')
        axes[0].set_ylabel('Health indicator')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncol=4)
        save_figure(fig, output, f'{variant}_seed_curves', sources=files, split='test', units=units)


def diagnostic(output, labels):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for variant in DIAGNOSTIC_VARIANTS:
        for seed in SEEDS[:3]:
            directory = phase4.OUTPUT / phase4.case_id('kgld', variant, seed)
            rows.extend(audit_scores(directory, phase4.ACTIVE / f'seed{seed}' / variant,
                                     output, variant, seed, labels))
        plot_seed_curves(output, variant)
    pd.DataFrame(rows).to_csv(output / 'scalar_test_aggregates.csv', index=False)


def summarize(output, csv, jobs, labels):
    if csv.exists():
        raise FileExistsError(csv)
    targets = condition_targets(Path('runs/kgld/config.yaml'))
    rows = pd.read_csv(output / 'diagnostics/scalar_test_aggregates.csv').to_dict('records')
    for method, variant, seed, _ in jobs:
        rows.extend(case_statistics(output, method, variant, seed, labels, targets))
    write_test_aggregates(csv, rows)


def case_statistics(output, method, variant, seed, labels, targets):
    directory = output / phase4.case_id(method, variant, seed)
    rows, _ = phase4.hi_statistics(directory / 'hi', labels)
    if method == 'kgld':
        rows.extend(phase4.kgld_probe_statistics(
            directory, labels, targets, rows[0]['checkpoint_sha256']))
    protocol = 'fit_minmax' if variant == 'fit_minmax' else 'ds03_offline_common'
    return [dict(method=method, variant=variant, seed=seed, protocol=protocol, **row) for row in rows]


def write_test_aggregates(csv, rows):
    stats = pd.DataFrame(rows)
    for _, group in stats.groupby(['method', 'variant', 'seed', 'output_type', 'branch', 'target'], dropna=False):
        if len(group) != 6 or group.set_index('unit').n.to_dict() != phase4.TEST_COUNTS:
            raise ValueError('incomplete test group')
    columns = list(pd.read_csv(PHASE4_CSV, nrows=0)) + ['protocol']
    for column in ('seed', 'dimension', 'rank', 'mape_n'):
        stats[column] = stats[column].astype('Int64')
    stats[columns].to_csv(csv, index=False, mode='x')


def pool_hi(group, *, include_mape=True):
    """Reconstruct flight-weighted errors and equal-unit trajectory metrics."""
    count = group.n.sum()
    valid = group.mape_n.sum() if include_mape else None
    drops = group.first_hi - group.last_hi
    end_std = group.last_hi.std(ddof=0)
    return pd.Series(dict(
        n=count, mape_n=valid, mae=group.abs_error_sum.sum() / count,
        rmse=np.sqrt(group.squared_error_sum.sum() / count),
        macro_mae=(group.abs_error_sum / group.n).mean(),
        macro_rmse=np.sqrt(group.squared_error_sum / group.n).mean(),
        mape=100 * group.relative_error_sum.sum() / valid if include_mape else None,
        mon=group.monotonicity.mean(), tren=abs(group.signed_trendability.mean()),
        prog=np.exp(-end_std / drops.abs().mean()), fc=np.exp(-end_std / drops.mean()), mi=group.mi.mean(),
    ))


def tables(output, csv):
    old = pd.read_csv(PHASE4_CSV)
    old['protocol'] = np.where(old.variant.eq('fit_minmax'), 'fit_minmax', 'ds03_offline_common')
    combined = pd.concat([old, pd.read_csv(csv)], ignore_index=True)
    cohort = [(method, variant) for method, variants in MAIN_VARIANTS.items() for variant in variants]
    model = pd.MultiIndex.from_frame(combined[['method', 'variant']])
    native = combined.loc[model.isin(cohort) & combined.output_type.eq('scaled_hi')].copy()
    keys = [*MODEL_KEYS, 'protocol']
    for _, group in native.groupby(keys):
        if len(group) != 6 or group.set_index('unit').n.to_dict() != phase4.TEST_COUNTS:
            raise ValueError('native table requires exactly one record for each test unit and seed')
    pooled = native.groupby(keys)[list(native.columns.difference(keys))].apply(pool_hi).reset_index()
    expected = {(method, variant, seed) for method, variant in cohort for seed in SEEDS}
    if set(pooled[MODEL_KEYS].itertuples(index=False, name=None)) != expected:
        raise ValueError('native table requires all predeclared methods and seeds')
    metrics = ['mae', 'rmse', 'macro_mae', 'macro_rmse', 'mape', 'mon', 'tren', 'prog', 'fc', 'mi']
    native['mae'] = native.abs_error_sum / native.n
    native['rmse'] = np.sqrt(native.squared_error_sum / native.n)
    native['mape'] = 100 * native.relative_error_sum / native.mape_n
    index = ['seed', 'unit']
    unit = native.set_index(['method', 'variant', *index]).sort_index()
    by_seed = pooled.set_index(MODEL_KEYS).sort_index()
    pairs = [(('kgld', variant), ('kgld', 'full')) for variant in phase4.PRIOR_VARIANTS if variant != 'full']
    pairs += [(('kgld', 'full'), ('proposal_cnn_c', 'repeat')), (('uihae', 'fit_minmax'), ('uihae', 'repeat'))]
    paired, paired_units = [], []
    for left, right in pairs:
        name = f'{"_".join(left)} minus {"_".join(right)}'
        paired.append((by_seed.loc[left, metrics] - by_seed.loc[right, metrics]).assign(comparison=name))
        error = ['mae', 'rmse']
        paired_units.append((unit.loc[left, error] - unit.loc[right, error]).assign(comparison=name))
    paired = pd.concat(paired).reset_index()
    paired_units = pd.concat(paired_units).reset_index()
    for name, frame in [('native_by_seed', pooled), ('native_by_unit', native),
                        ('paired_by_seed', paired), ('paired_by_unit', paired_units)]:
        frame.to_csv(output / f'{name}.csv', index=False, mode='x')
    for count in (3, 5):
        for name, frame, groups in [('native', pooled, ['method', 'variant', 'protocol']),
                                    ('paired', paired, ['comparison'])]:
            table = frame[frame.seed.isin(SEEDS[:count])].groupby(groups)[metrics].agg(['mean', 'std'])
            table.to_csv(output / f'{name}_{count}_seeds.csv', mode='x')

    learned = combined[combined.method.eq('kgld') & combined.variant.isin(phase4.PRIOR_VARIANTS)]
    probe_table(learned).to_csv(output / 'labelled_probe_by_seed.csv', index=False, mode='x')


def probe_table(aggregates, *, probe_keys=None):
    """Pool the frozen probe metrics from per-device sufficient statistics."""
    learned = aggregates[aggregates.output_type.ne('scaled_hi')]
    if probe_keys is None:
        probe_keys = [*MODEL_KEYS, 'branch', 'target', 'output_type']
    terms = ['n', 'abs_error_sum', 'squared_error_sum', 'target_sum', 'target_squared_sum']
    probes = learned.groupby(probe_keys)[terms].sum().reset_index()
    probes['mae'] = probes.abs_error_sum / probes.n
    probes['rmse'] = np.sqrt(probes.squared_error_sum / probes.n)
    probes['r2'] = 1 - probes.squared_error_sum / (probes.target_squared_sum - probes.target_sum**2 / probes.n)
    return probes[[*probe_keys, 'n', 'mae', 'rmse', 'r2']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--prior-root', type=Path, default=Path('runs/ablation/prior/phase5_v1_offload'))
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--diagnose', action='store_true')
    action.add_argument('--evaluate', nargs='+', help='case IDs, or all')
    action.add_argument('--aggregate', type=Path, help='new per-unit test CSV')
    action.add_argument('--tables', type=Path, help='build paper tables using this Phase 5 CSV')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    jobs = list(new_cases(args.prior_root))
    if args.diagnose:
        diagnostic(args.output_dir / 'diagnostics', reference_labels())
    elif args.aggregate:
        summarize(args.output_dir, args.aggregate, jobs, reference_labels())
    elif args.tables:
        tables(args.output_dir, args.tables)
    else:
        available = {phase4.case_id(*case[:3]): case for case in jobs}
        for name in available if args.evaluate == ['all'] else args.evaluate:
            phase4.evaluate_case(*available[name], args.output_dir, args.device)


if __name__ == '__main__':
    main()
