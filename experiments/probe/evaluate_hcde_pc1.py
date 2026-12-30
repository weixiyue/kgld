"""Evaluate an unlabelled PC1 readout from the locked DS03 H-CDE slow states."""
from __future__ import annotations

import argparse
import hashlib
import json
from math import fsum
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import yaml

from dataset import NCMAPSSDataset
import evaluate
from experiments.comparison import report_phase4 as phase4, report_phase5 as phase5
from experiments.probe.evaluate_cross_probes import KEYS
from utils.linear_probe import extract_representations, resolve_probe_split
from utils.metrics import evaluate_all

PLAN = Path('runs/analysis/phase9_v1/plan.yaml')
OUTPUT = Path('runs/comparison/phase9_v1/pc1')
CSV = Path('docs/PHASE9_TEST_AGGREGATES.csv')
FIT_UNITS = [1, 2, 3, 4, 5, 7, 8]
FEATURES = [f'representation_{index}' for index in range(5)]
PROTOCOL = 'ds03_offline_hcde_pc1'


def sha256(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def lock_sources(path):
    old = pd.read_csv(phase5.PHASE4_CSV).query('method == "hcde"')
    plan = dict(start_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                dataset='N-CMAPSS DS03', training=False, fits=FIT_UNITS, split_counts=[516, 147, 438], sources=[])
    for method, variant, seed, run in phase4.cases():
        if method != 'hcde':
            continue
        budget = 300 if variant == 'steps300' else 60
        cached = phase4.OUTPUT / phase4.case_id(method, variant, seed) / 'slow'
        expected, = old.query('variant == @variant and seed == @seed').checkpoint_sha256.unique()
        entry = dict(seed=seed, budget=budget, run=str(run), feature_dir=str(cached), checkpoint_sha256=expected)
        for key, file in [('checkpoint_sha256', run/'best.pt'), ('config_sha256', run/'config.yaml'),
                          ('features_sha256', cached/'probe_features.csv'),
                          ('feature_metadata_sha256', cached/'probe_metrics.json')]:
            if file.is_file():
                digest = sha256(file)
                if key == 'checkpoint_sha256' and digest != expected:
                    raise ValueError(f'{file}: checkpoint differs from Phase 4 provenance')
                entry[key] = digest
            elif key in ('checkpoint_sha256', 'config_sha256'):
                entry.setdefault('unavailable', []).append(str(file))
        plan['sources'].append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as file:
        yaml.safe_dump(plan, file, sort_keys=False)


def orient_pc1(centered_fit, loading, fit_keys):
    """Resolve the arbitrary PC1 sign with equal weight per fit unit."""
    projected = fit_keys.assign(pc1=centered_fit @ loading)
    correlations = {}
    for unit, group in projected.groupby('unit'):
        rho = 0.0 if np.ptp(group.pc1) == 0 or np.ptp(group.cycle) == 0 else float(
            spearmanr(group.pc1, group.cycle).statistic)
        correlations[int(unit)] = rho
    average = fsum(correlations.values()) / len(correlations)
    if average == 0:
        direction = 1 if loading[np.argmax(np.abs(loading))] >= 0 else -1
        rule = 'zero_mean_maximum_absolute_loading_positive'
    else:
        direction = 1 if average > 0 else -1
        rule = 'positive_mean_fit_unit_spearman'
    return loading * direction, dict(
        direction_multiplier=direction, direction_rule=rule, direction_unclear=average == 0,
        fit_unit_spearman={unit: rho * direction for unit, rho in correlations.items()},
        fit_mean_spearman=abs(average),
    )


def pc1_scores(features):
    """Fit PCA and direction on fit, fit scaling on dev, then transform test."""
    dev = features[features.split.eq('dev')]
    test = features[features.split.eq('test')]
    fit = dev[dev.unit.isin(FIT_UNITS)]
    values = fit[FEATURES].to_numpy(dtype=np.float64)
    if not np.ptp(values, axis=0).any():
        return None, None, dict(unavailable='zero fit variance')
    center = values.mean(axis=0)
    centered = values - center
    _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
    loading, direction = orient_pc1(centered, vectors[0], fit[['unit', 'cycle']])
    metadata = dict(center=center.tolist(), loading=loading.tolist(),
                    explained_variance_ratio=float(singular[0]**2 / (singular @ singular)),
                    fit_count=len(fit), **direction)
    raw = dev[['unit', 'cycle']].assign(score=-(dev[FEATURES].to_numpy(dtype=float) - center) @ loading)
    if np.ptp(raw.score) == 0:
        return None, None, dict(metadata, unavailable='zero dev PC1 range')
    held_out = test[['unit', 'cycle']].assign(score=-(test[FEATURES].to_numpy(dtype=float) - center) @ loading)
    dev_out, test_out, metadata['scaling'] = evaluate.scale_dev_test(raw, held_out)
    return dev_out, test_out, metadata


def read_slow_states(entry, device):
    run, cached = Path(entry['run']), Path(entry['feature_dir'])
    config_path, checkpoint_path = run/'config.yaml', run/'best.pt'
    for path, key in [(config_path, 'config_sha256'), (checkpoint_path, 'checkpoint_sha256')]:
        if sha256(path) != entry[key]:
            raise ValueError(f'{path}: differs from locked source')
    if {'features_sha256', 'feature_metadata_sha256'} <= entry.keys():
        features, metadata = cached/'probe_features.csv', cached/'probe_metrics.json'
        if sha256(features) != entry['features_sha256'] or sha256(metadata) != entry['feature_metadata_sha256']:
            raise ValueError(f'{cached}: differs from locked feature cache')
        meta = json.loads(metadata.read_text())['metadata']
        if (meta['checkpoint']['sha256'], meta['checkpoint']['epoch'], meta['fit_units'], meta['representation']) != (
            entry['checkpoint_sha256'], entry['budget'], FIT_UNITS, 'slow state after the current flight summary'
        ):
            raise ValueError(f'{cached}: inconsistent slow-state provenance or split')
        return pd.read_csv(features, float_precision='round_trip'), {'feature_cache': str(features)}

    config, flat, checkpoint, _, device = evaluate.read_evaluation_checkpoint(str(config_path), str(checkpoint_path), device)
    if config['model_type'] != 'hcde' or checkpoint['epoch'] != entry['budget']:
        raise ValueError(f'{run}: unexpected model or budget')
    h5 = evaluate._resolve_main_h5_path(config['data'])
    dev = NCMAPSSDataset(h5, None, flat, val_fraction=0)
    test = NCMAPSSDataset(h5, None, flat, split='test')
    split = resolve_probe_split(config, checkpoint, sorted({u for u, _ in dev.samples}), sorted({u for u, _ in test.samples}))
    if split['fit_units'] != FIT_UNITS:
        raise ValueError(f'{run}: unexpected fit units')
    model = evaluate.load_evaluation_model(config, flat, checkpoint, dev)
    frames = [extract_representations(model, dataset, device, 64).assign(split=name)
              for name, dataset in [('dev', dev), ('test', test)]]
    return pd.concat(frames, ignore_index=True), {'inference_device': device}


def run(plan_path, output, csv, device):
    if output.exists() or csv.exists():
        raise FileExistsError(output if output.exists() else csv)
    plan = yaml.safe_load(plan_path.read_text())
    labels = phase5.reference_labels()
    output.mkdir(parents=True)
    rows, reports = [], []
    for entry in plan['sources']:
        seed, budget = entry['seed'], entry['budget']
        variant = f'pc1_{budget}'
        case = phase4.case_id('hcde', variant, seed)
        if entry.get('unavailable'):
            reports.append(dict(case=case, unavailable=entry['unavailable']))
            continue
        features, source = read_slow_states(entry, device)
        features = features.sort_values(KEYS).reset_index(drop=True)
        fit = features.split.eq('dev') & features.unit.isin(FIT_UNITS)
        if not features[KEYS].equals(labels[KEYS]) or fit.sum() != 516 or not np.isfinite(features[FEATURES]).all().all():
            raise ValueError(f'{case}: inconsistent DS03 keys, fit size or slow states')
        if 'probe_split' in features and not features.probe_split.eq(
            np.where(fit, 'fit', np.where(features.split.eq('dev'), 'val', 'test'))
        ).all():
            raise ValueError(f'{case}: cached flight partition differs from locked fit units')
        dev, test, mapping = pc1_scores(features)
        metadata = dict(case=case, label='H-CDE + PC1 (DS03 unlabelled adaptation)',
                        source=source, seed=seed, training_steps=budget, fit_units=FIT_UNITS,
                        checkpoint=dict(sha256=entry['checkpoint_sha256'], epoch=budget), **mapping)
        reports.append(metadata)
        if 'unavailable' in mapping:
            continue
        labelled = [frame.merge(labels, on=KEYS, validate='one_to_one') for frame in (dev, test)]
        metrics = {name: evaluate_all(frame) for name, frame in zip(('dev', 'test'), labelled, strict=True)}
        destination = output / case
        destination.mkdir()
        evaluate.write_evaluation_results(destination, *labelled, metadata, metrics, save_plots=False)
        stats, _ = phase4.hi_statistics(destination, labels)
        rows.extend(dict(row, method='hcde', variant=variant, seed=seed, branch='slow_pc1',
                         output_type='unlabelled_pc1', dimension=1, rank=None, alpha=None,
                         protocol=PROTOCOL) for row in stats)
    (output/'projection_index.json').write_text(json.dumps(reports, indent=2, allow_nan=False)+'\n')
    if rows:
        phase5.write_test_aggregates(csv, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=PLAN)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--csv', type=Path, default=CSV)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--lock', action='store_true', help='record checkpoint and feature provenance before scoring')
    args = parser.parse_args()
    if args.lock:
        lock_sources(args.plan)
    else:
        torch.set_num_threads(2)
        run(args.plan, args.output_dir, args.csv, args.device)


if __name__ == '__main__':
    main()
