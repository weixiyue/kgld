"""Evaluate the DS03 Spearman replication and report separate seed cohorts."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from experiments.comparison import report_phase4 as phase4, report_phase5 as phase5
from experiments.comparison import report_phase6 as phase6, report_phase7 as phase7

SEEDS = (47, 48, 49, 50, 51)
VARIANTS = ('full', 'no_spearman')
OUTPUT = Path('runs/comparison/phase8_v1')
PHASE8_CSV = Path('docs/PHASE8_TEST_AGGREGATES.csv')
METRICS = phase7.METRICS
KEYS = phase5.MODEL_KEYS


def new_cases():
    for seed in SEEDS:
        for variant in VARIANTS:
            yield 'kgld', variant, seed, Path(f'runs/training/kgld/phase8_v1_seed{seed}/{variant}')


def aggregate(output, csv):
    if csv.exists():
        raise FileExistsError(csv)
    labels = phase5.reference_labels()
    rows = []
    for method, variant, seed, _ in new_cases():
        directory = output / phase4.case_id(method, variant, seed)
        native, _ = phase4.hi_statistics(directory / 'hi', labels)
        probes, _, metadata, _ = phase4.probe_statistics(directory / 'mu_d', 'mu_d', labels)
        if metadata['checkpoint']['sha256'] != native[0]['checkpoint_sha256']:
            raise ValueError(f'{directory}: native HI and health probe used different checkpoints')
        rows.extend(dict(method=method, variant=variant, seed=seed, protocol='ds03_offline_common', **row)
                    for row in [*native, *probes] if row['output_type'] in phase7.OUTPUT_TYPES)
    phase5.write_test_aggregates(csv, rows)


def check_cohort(frame, seeds):
    keys = [*KEYS, 'output_type', 'branch', 'target']
    groups = frame.groupby(keys, dropna=False)
    expected = {('kgld', variant, seed, kind, branch, 'HI') for variant in VARIANTS for seed in seeds
                for kind, branch in [('scaled_hi', ''), ('representation', 'mu_d')]}
    if set(frame[keys].fillna('').itertuples(index=False, name=None)) != expected:
        raise ValueError('Spearman reports require one native HI and one mu_d health group per variant and seed')
    for _, group in groups:
        if len(group) != 6 or group.set_index('unit').n.to_dict() != phase4.TEST_COUNTS:
            raise ValueError('each Spearman group must cover all six DS03 test devices')


def write_cohort(output, frame):
    output.mkdir(parents=True, exist_ok=False)
    frame = frame.astype({'seed': 'int64'})
    native = frame[frame.output_type.eq('scaled_hi')]
    pooled = native.groupby(KEYS)[list(native.columns.difference(KEYS))].apply(phase5.pool_hi).reset_index()
    pooled.to_csv(output / 'native_by_seed.csv', index=False, mode='x')
    pooled.groupby('variant')[METRICS].agg(['mean', 'std']).to_csv(output / 'native_summary.csv', mode='x')

    by_seed = pooled.set_index(['variant', 'seed'])[METRICS]
    paired = by_seed.loc['no_spearman'] - by_seed.loc['full']
    paired.to_csv(output / 'paired_by_seed.csv', mode='x')
    paired.agg(['mean', 'std', 'median']).to_csv(output / 'paired_summary.csv', mode='x')
    mae = paired.mae
    omitted = ((mae.sum() - mae) / (len(mae) - 1)).rename('mean_mae_delta')
    omitted.rename_axis('omitted_seed').to_csv(output / 'leave_one_seed_out.csv', mode='x')
    stability = dict(pairs=len(mae), mean=mae.mean(), sample_std=mae.std(), median=mae.median(),
                     improved=int(mae.lt(0).sum()), leave_one_min=omitted.min(), leave_one_max=omitted.max(),
                     stable_improvement=bool(mae.mean() < 0 and mae.median() < 0 and omitted.max() < 0))
    pd.DataFrame([stability]).to_csv(output / 'mae_stability.csv', index=False, mode='x')

    phase6.native_category_tables(output, native, pooled)
    for grouping, filename in [('unit', 'native_by_unit'), ('category', 'native_by_category_and_seed')]:
        errors = pd.read_csv(output / f'{filename}.csv', float_precision='round_trip')
        indexed = errors.set_index(['variant', 'seed', grouping])[['mae', 'rmse']]
        (indexed.loc['no_spearman'] - indexed.loc['full']).to_csv(output / f'paired_by_{grouping}.csv', mode='x')
    probes = phase5.probe_table(frame)
    probes.to_csv(output / 'health_probe_by_seed.csv', index=False, mode='x')
    probes.groupby('variant').r2.agg(['mean', 'std']).to_csv(output / 'health_probe_summary.csv', mode='x')


def tables(output, csv):
    sources = (phase5.PHASE4_CSV, phase6.PHASE5_CSV, phase7.PHASE7_CSV)
    old = pd.concat([pd.read_csv(path, float_precision='round_trip') for path in sources], ignore_index=True)
    old = old[old.method.eq('kgld') & old.variant.isin(VARIANTS) & old.target.eq('HI') &
              (old.output_type.eq('scaled_hi') | (old.output_type.eq('representation') & old.branch.eq('mu_d')))]
    new = pd.read_csv(csv, float_precision='round_trip')
    check_cohort(new, SEEDS)
    check_cohort(old, phase5.SEEDS)
    for name, frame in [('new_5', new), ('old_5', old), ('combined_10', pd.concat([old, new], ignore_index=True))]:
        write_cohort(output / name, frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--csv', type=Path, default=PHASE8_CSV)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--evaluate', type=int, choices=SEEDS, nargs='+')
    action.add_argument('--aggregate', action='store_true')
    action.add_argument('--tables', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.evaluate:
        for case in new_cases():
            if case[2] in args.evaluate:
                phase4.evaluate_case(*case, args.output_dir, args.device, probe_condition=False)
    elif args.aggregate:
        aggregate(args.output_dir, args.csv)
    else:
        tables(args.output_dir, args.csv)


if __name__ == '__main__':
    main()
