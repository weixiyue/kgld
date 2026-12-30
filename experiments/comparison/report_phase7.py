"""Evaluate the paired DS03 loss ablations and rebuild the Table IV evidence."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from experiments.ablation.run_loss_ablation import PRIOR_CONFIG, VARIANTS
from experiments.comparison import report_phase4 as phase4, report_phase5 as phase5
from experiments.comparison import report_phase6 as phase6
from experiments.probe.evaluate_cross_probes import CONDITIONS, condition_targets

OUTPUT = Path('runs/comparison/phase7_v1')
PHASE7_CSV = Path('docs/PHASE7_TEST_AGGREGATES.csv')
METRICS = ['mae', 'rmse', 'macro_mae', 'mon', 'tren', 'prog', 'mi']
TARGETS = ('HI', *CONDITIONS)
OUTPUT_TYPES = ('scaled_hi', 'representation')


def new_cases():
    for seed in phase5.SEEDS:
        for variant in VARIANTS:
            yield 'kgld', variant, seed, Path(f'runs/training/kgld/phase7_v1_seed{seed}/{variant}')


def aggregate(output, csv):
    if csv.exists():
        raise FileExistsError(csv)
    labels = phase5.reference_labels()
    targets = condition_targets(PRIOR_CONFIG)
    rows = []
    for method, variant, seed, _ in new_cases():
        rows.extend(row for row in phase5.case_statistics(output, method, variant, seed, labels, targets)
                    if row['output_type'] in OUTPUT_TYPES)
    phase5.write_test_aggregates(csv, rows)


def tables(output, csv):
    frames = [pd.read_csv(path, float_precision='round_trip')
              for path in (phase5.PHASE4_CSV, phase6.PHASE5_CSV, csv)]
    old = pd.concat(frames[:2], ignore_index=True)
    active = pd.concat([old[old.method.eq('kgld') & old.variant.eq('full') &
                             old.output_type.isin(OUTPUT_TYPES)], frames[2]], ignore_index=True)
    keys = [*phase5.MODEL_KEYS, 'output_type', 'branch', 'target']
    groups = active.groupby(keys, dropna=False)
    readouts = [('scaled_hi', '', 'HI')]
    readouts.extend(('representation', branch, target)
                    for branch in ('mu_d', 'mu_c') for target in TARGETS)
    expected = {('kgld', variant, seed, kind, branch, target)
                for variant in ('full', *VARIANTS) for seed in phase5.SEEDS
                for kind, branch, target in readouts}
    actual = set(active[keys].fillna('').itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError('Table IV requires the five paired seeds and both branches for all targets')
    for _, group in groups:
        if len(group) != 6 or group.set_index('unit').n.to_dict() != phase4.TEST_COUNTS:
            raise ValueError('each Table IV group must cover all six DS03 test devices')

    output.mkdir(parents=True, exist_ok=True)
    native = active[active.output_type.eq('scaled_hi')]
    model_keys = phase5.MODEL_KEYS
    metrics = list(native.columns.difference(model_keys))
    pooled = native.groupby(model_keys)[metrics].apply(phase5.pool_hi).reset_index()
    pooled.to_csv(output / 'native_by_seed.csv', index=False, mode='x')
    pooled.groupby('variant')[METRICS].agg(['mean', 'std']).to_csv(output / 'native_5_seeds.csv', mode='x')

    by_seed = pooled.set_index(['variant', 'seed'])[METRICS]
    paired = pd.concat({variant: by_seed.loc[variant] - by_seed.loc['full'] for variant in VARIANTS},
                       names=['variant'])
    paired.to_csv(output / 'paired_by_seed.csv', mode='x')
    paired.groupby(level='variant').agg(['mean', 'std']).to_csv(output / 'paired_5_seeds.csv', mode='x')

    phase6.native_category_tables(output, native, pooled)
    for grouping, filename in [('unit', 'native_by_unit'), ('category', 'native_by_category_and_seed')]:
        errors = pd.read_csv(output / f'{filename}.csv', float_precision='round_trip')
        errors = errors.set_index(['variant', 'seed', grouping])['mae']
        differences = pd.concat({variant: errors.loc[variant] - errors.loc['full'] for variant in VARIANTS},
                                names=['variant'])
        differences.rename('mae_delta').to_csv(output / f'paired_by_{grouping}.csv', mode='x')

    probes = phase5.probe_table(active)
    probes.to_csv(output / 'labelled_probe_by_seed.csv', index=False, mode='x')
    probes.groupby(['variant', 'branch', 'target']).r2.agg(['mean', 'std']).to_csv(
        output / 'labelled_probe_5_seeds.csv', mode='x')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--csv', type=Path, default=PHASE7_CSV)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--evaluate', type=int, choices=phase5.SEEDS, nargs='+')
    action.add_argument('--aggregate', action='store_true')
    action.add_argument('--tables', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.evaluate:
        for case in new_cases():
            if case[2] in args.evaluate:
                phase4.evaluate_case(*case, args.output_dir, args.device)
    elif args.aggregate:
        aggregate(args.output_dir, args.csv)
    else:
        tables(args.output_dir, args.csv)


if __name__ == '__main__':
    main()
