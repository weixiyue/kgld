"""Evaluate Phase 4 runs and export keyed, independently recomputable test statistics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import h5py
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import torch
import yaml

import evaluate
from experiments.ablation.run_knowledge_ablation import PRIOR_VARIANTS
from experiments.probe import evaluate_linear_probe as probe
from experiments.probe.evaluate_cross_probes import (
    KEYS, PARTITION, condition_targets, fit_condition_probes, read_probe, sufficient_statistics,
)
from utils.metrics import evaluate_all

ACTIVE = Path('runs/ablation/prior/revision_v1')
OUTPUT = Path('runs/comparison/phase4_v1')
REFERENCE = Path('runs/comparison/revision_v1/evaluations/kgld')
TEST_COUNTS = {10: 66, 11: 59, 12: 93, 13: 77, 14: 76, 15: 67}


def cases():
    for seed in (42, 43, 44):
        for variant in PRIOR_VARIANTS:
            yield 'kgld', variant, seed, ACTIVE / f'seed{seed}' / variant
    yield 'kgld', 'historical', None, Path('runs/kgld')
    for method in ('proposal_cnn_c', 'uihae', 'hcde'):
        legacy = Path('runs/proposal_cnn_c') if method == 'proposal_cnn_c' else Path(
            f'runs/training/{method}/v1_seed42')
        yield method, 'repeat', 42, legacy
        for seed in (43, 44):
            yield method, 'repeat', seed, Path(f'runs/training/{method}/phase4_repeat_seed{seed}')
    yield 'uihae', 'fit_minmax', 42, Path('runs/training/uihae/phase4_fit_minmax_seed42')
    yield 'hcde', 'steps300', 42, Path('runs/training/hcde/phase4_steps300_seed42')


def case_id(method, variant, seed):
    return f'{method}_{variant}_{seed if seed is not None else "unknown"}'


def archived_hi(method, variant, seed):
    if variant == 'historical':
        return REFERENCE
    if variant == 'repeat' and seed == 42:
        if method == 'proposal_cnn_c':
            return REFERENCE.with_name('proposal_cnn_c')
        if method == 'uihae':
            return Path('runs/comparison/revision_v3_uihae')
    return None


def evaluate_case(method, variant, seed, run, output, device, *, probe_condition=True):
    start = time.perf_counter()
    config, checkpoint = (str(run / name) for name in ('config.yaml', 'best.pt'))
    destination = output / case_id(method, variant, seed)
    destination.mkdir(parents=True, exist_ok=False)
    if method != 'hcde' and archived_hi(method, variant, seed) is None:
        evaluate.run_evaluation(config, checkpoint, str(destination / 'hi'), device, save_plots=False)
    if method == 'hcde':
        probe.run(config, checkpoint, str(destination / 'slow'), device, ridge=True)
    if method == 'kgld' and variant != 'historical':
        probe.run(config, checkpoint, str(destination / 'mu_d'), device)
        if probe_condition:
            probe.run(config, checkpoint, str(destination / 'mu_c'), device, branch='condition')
    (destination / 'seconds.json').write_text(json.dumps(time.perf_counter() - start))


def flight_sample_counts(path: str) -> pd.DataFrame:
    """Count untruncated original observations for each flight."""
    frames = []
    with h5py.File(path, 'r') as source:
        for split in ('dev', 'test'):
            key = source[f'A_{split}'][:, :2].astype(int)
            unique, counts = np.unique(key, axis=0, return_counts=True)
            frames.append(pd.DataFrame(unique, columns=['unit', 'cycle']).assign(split=split, count=counts))
    return pd.concat(frames, ignore_index=True).sort_values(KEYS).reset_index(drop=True)


def time_proxies(labels: pd.DataFrame, raw_path: str, output: Path):
    counts = flight_sample_counts(raw_path)
    if not counts[KEYS].equals(labels[KEYS]):
        raise ValueError('raw duration and reference keys differ')
    cumulative = counts.groupby(['split', 'unit'])['count'].cumsum()
    for variant, score in [('negative_cycle', -labels.cycle), ('negative_runtime', -cumulative)]:
        frame = labels.assign(score=score)
        dev, test, scaler = evaluate.scale_dev_test(frame[frame.split.eq('dev')], frame[frame.split.eq('test')])
        destination = output / case_id('heuristic', variant, None) / 'hi'
        destination.mkdir(parents=True, exist_ok=False)
        metrics = {split: evaluate_all(data) for split, data in [('dev', dev), ('test', test)]}
        metadata = dict(
            model_type='heuristic', variant=variant, checkpoint=dict(sha256=None), scaling=scaler,
            score='negative current cycle' if variant == 'negative_cycle'
            else 'negative cumulative untruncated nominal acquired seconds at 1 Hz, through current flight',
        )
        evaluate.write_evaluation_results(destination, dev, test, metadata, metrics, save_plots=False)
        yield variant, destination


def hi_statistics(directory, labels):
    scores = pd.read_csv(directory / 'scores.csv', float_precision='round_trip').sort_values(KEYS)
    if not scores[[*KEYS, 'hi_gt', 'rul']].reset_index(drop=True).equals(labels):
        raise ValueError(f'{directory}: evaluation keys or reference values differ')
    report = json.loads((directory / 'metrics.json').read_text())
    test = scores[scores.split.eq('test')]
    rows = sufficient_statistics(test, 'hi', 'hi_gt')
    for row in rows:
        subset = test[test.unit.eq(row['unit'])]
        metrics = report['test']['per_unit'][str(row['unit'])]
        eligible = subset[subset.hi_gt.ne(0)]
        row.update(
            output_type='scaled_hi', target='HI', checkpoint_sha256=report['metadata']['checkpoint']['sha256'],
            first_hi=subset.hi.iloc[0], last_hi=subset.hi.iloc[-1],
            monotonicity=metrics['monotonicity'], signed_trendability=metrics['trendability'], mi=metrics['mi'],
            mape_n=len(eligible), relative_error_sum=(abs(1 - eligible.hi / eligible.hi_gt)).sum(),
        )
    return rows, scores


def probe_statistics(directory, branch, labels):
    frame, report, params = read_probe(directory)
    frame = frame.sort_values(KEYS).reset_index(drop=True)
    if not frame[[*KEYS, 'hi_gt']].equals(labels[[*KEYS, 'hi_gt']]):
        raise ValueError(f'{directory}: probe keys or reference labels differ')
    metadata = report['metadata']
    test = frame[frame.probe_split.eq('test')]
    rows = []
    for kind in ('representation', 'representation_ridge'):
        if kind in params:
            rows.extend(dict(output_type=kind, target='HI', branch=branch,
                             checkpoint_sha256=metadata['checkpoint']['sha256'], alpha=params[kind].get('alpha'),
                             dimension=params[kind]['n_features'], rank=params[kind]['rank'],
                             **row) for row in sufficient_statistics(test, f'predicted_hi_{kind}', 'hi_gt'))
    vectors = pd.read_csv(directory / 'probe_features.csv', float_precision='round_trip')
    vectors = vectors.sort_values(KEYS).reset_index(drop=True)
    if not vectors[[*KEYS, 'probe_split']].equals(frame[[*KEYS, 'probe_split']]):
        raise ValueError(f'{directory}: representation keys differ from probe labels')
    return rows, frame[[*KEYS, 'probe_split', 'hi_gt']], metadata, vectors.filter(regex='^representation_')


def kgld_probe_statistics(directory, labels, targets, checkpoint_sha256):
    case_rows, features, split, keys = [], {}, None, None
    for branch in ('mu_d', 'mu_c'):
        stats, branch_keys, metadata, vectors = probe_statistics(directory / branch, branch, labels)
        case_rows.extend(stats)
        branch_split = {key: metadata[key] for key in PARTITION}
        if split is not None and (split != branch_split or not keys.equals(branch_keys)):
            raise ValueError('KGLD probe branches use different partitions')
        split, keys = branch_split, branch_keys
        digest = metadata['checkpoint']['sha256']
        if digest != checkpoint_sha256:
            raise ValueError('KGLD HI and probe evaluations used different checkpoints')
        features[branch] = vectors, digest
    predicted, reports, params, condition_rows = fit_condition_probes(keys, targets, split, features)
    predicted.to_csv(directory / 'condition_predictions.csv', index=False, mode='x')
    for name, payload in [('metrics', reports), ('parameters', params)]:
        with (directory / f'condition_{name}.json').open('x') as file:
            json.dump(payload, file, indent=2, allow_nan=False)
    for row in condition_rows:
        row['branch'] = row.pop('method')
        key = f"{row['target']}.{row['branch']}.{row['output_type']}"
        row['dimension'] = params[key]['n_features']
        row['rank'] = params[key]['rank']
    case_rows.extend(condition_rows)
    return case_rows


def summarize(output: Path, csv: Path):
    """Track the paper run separately and preserve every test unit and score source."""
    if csv.exists():
        raise FileExistsError(csv)
    reference = pd.read_csv(REFERENCE / 'scores.csv', float_precision='round_trip')
    labels = reference[[*KEYS, 'hi_gt', 'rul']].sort_values(KEYS).reset_index(drop=True)
    targets = condition_targets(Path('runs/kgld/config.yaml'))
    rows, trends = [], []
    for method, variant, seed, _ in cases():
        directory = output / case_id(method, variant, seed)
        case_rows = []
        if method != 'hcde':
            metrics, scores = hi_statistics(archived_hi(method, variant, seed) or directory / 'hi', labels)
            case_rows.extend(metrics)
            if method == 'uihae':
                for (split, unit), group in scores.groupby(['split', 'unit']):
                    z = group.score.to_numpy()
                    trends.append(dict(
                        variant=variant, seed=seed, split=split, unit=unit, n=len(group),
                        pearson=pearsonr(z, group.cycle).statistic, spearman=spearmanr(z, group.cycle).statistic,
                        first_z=z[0], last_z=z[-1], raw_mean=z.mean(),
                        mae=abs(group.hi - group.hi_gt).mean(), rmse=np.sqrt(((group.hi - group.hi_gt)**2).mean()),
                    ))
        if method == 'hcde':
            case_rows.extend(probe_statistics(directory / 'slow', 'slow', labels)[0])
        if method == 'kgld' and variant != 'historical':
            case_rows.extend(kgld_probe_statistics(directory, labels, targets,
                                                   case_rows[0]['checkpoint_sha256']))
        rows.extend(dict(method=method, variant=variant, seed=seed, **row) for row in case_rows)
    config = yaml.safe_load(Path('runs/kgld/config.yaml').read_text())
    raw_path = evaluate._resolve_main_h5_path(config['data'])
    for variant, directory in time_proxies(labels, raw_path, output):
        metrics, _ = hi_statistics(directory, labels)
        rows.extend(dict(method='heuristic', variant=variant, seed=None, **row) for row in metrics)
    stats = pd.DataFrame(rows)
    groups = ['method', 'variant', 'seed', 'output_type', 'branch', 'target']
    for _, group in stats.groupby(groups, dropna=False):
        if len(group) != 6 or group.set_index('unit').n.to_dict() != TEST_COUNTS:
            raise ValueError('test aggregate is missing a unit, flight or prediction group')
    columns = ['method', 'variant', 'seed', 'output_type', 'branch', 'target', 'checkpoint_sha256',
               'alpha', 'dimension', 'rank', 'unit', 'n', 'abs_error_sum', 'squared_error_sum',
               'target_sum', 'target_squared_sum', 'first_hi', 'last_hi', 'monotonicity',
               'signed_trendability', 'mi', 'mape_n', 'relative_error_sum']
    for column in ('seed', 'dimension', 'rank', 'mape_n'):
        stats[column] = stats[column].astype('Int64')
    stats[columns].to_csv(csv, index=False, mode='x')
    pd.DataFrame(trends).to_csv(output / 'uihae_unit_trends.csv', index=False, mode='x')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--evaluate', nargs='+', help='case IDs, or all')
    action.add_argument('--aggregate', type=Path, help='new per-unit test CSV')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    if args.aggregate:
        summarize(args.output_dir, args.aggregate)
        return
    available = {case_id(*case[:3]): case for case in cases()}
    selected = list(available) if args.evaluate == ['all'] else args.evaluate
    for name in selected:
        evaluate_case(*available[name], args.output_dir, args.device)


if __name__ == '__main__':
    main()
