"""Compare condition probes with and without frozen features at fixed reference HI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

from dataset import NCMAPSSDataset
from evaluate import _resolve_main_h5_path, validate_keys
from utils.linear_probe import fit_linear_probes

KEYS = ['split', 'unit', 'cycle']
PARTITION = ['fit_units', 'val_units', 'test_units']
CONDITIONS = ('alt', 'Mach', 'TRA', 'T2')
CROSS = ('kgld_mu_d', 'kgld_mu_c', 'hcde_slow', 'hcde_fast')
HEALTH = (*CROSS, 'proposal_c', 'contrastive_hi')


def sufficient_statistics(test: pd.DataFrame, prediction: str, target: str) -> list[dict]:
    rows = []
    for unit, group in test.groupby('unit', sort=True):
        y = group[target].to_numpy(dtype=np.float64)
        error = group[prediction].to_numpy(dtype=np.float64) - y
        rows.append(dict(unit=unit, n=len(y), abs_error_sum=np.abs(error).sum(),
                         squared_error_sum=error @ error, target_sum=y.sum(), target_squared_sum=y @ y))
    return rows


def read_probe(directory: Path) -> tuple[pd.DataFrame, dict, dict]:
    metrics = json.loads((directory / 'probe_metrics.json').read_text())
    params = json.loads((directory / 'probe_parameters.json').read_text())
    frame = pd.read_csv(directory / 'probe_predictions.csv', float_precision='round_trip')
    validate_keys(frame, str(directory))
    return frame, metrics, params


def condition_targets(config_path: Path) -> pd.DataFrame:
    """Masked W_seq means in the original dev-global standardized coordinates."""
    config = yaml.safe_load(config_path.read_text())
    data = config['data']
    source = _resolve_main_h5_path(data)
    with h5py.File(source, 'r') as file:
        channels = [value.decode() for value in file['W_var'][()]]
    if sorted(channels) != sorted(CONDITIONS):
        raise ValueError('unexpected DS03 operating-condition channels')
    frames = []
    for name, split in [('dev', 'train'), ('test', 'test')]:
        dataset = NCMAPSSDataset(source, None, data, split=split, val_fraction=0)
        count = dataset.mask.sum(dim=1, keepdim=True)
        mean = dataset.W_seq.double().masked_fill(~dataset.mask[..., None], 0).sum(dim=1) / count
        frame = pd.DataFrame(dataset.samples, columns=['unit', 'cycle']).assign(split=name)
        frame[channels] = mean.numpy()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sort_values(KEYS).reset_index(drop=True)


def fit_condition_probes(labels: pd.DataFrame, targets: pd.DataFrame, split: dict,
                         cross_features: dict) -> tuple[pd.DataFrame, dict, dict, list[dict]]:
    """Fit reference-only, representation-only and combined condition designs."""
    if not targets[KEYS].equals(labels[KEYS]):
        raise ValueError('condition/HI key mismatch')
    rows, reports, parameters = [], {}, {}
    predictions = labels.copy()
    for target in CONDITIONS:
        design = labels[KEYS].assign(hi_gt=targets[target], representation_hi=labels.hi_gt)
        predictions[target] = targets[target]
        baseline_r2 = None
        for name, (features, digest) in {'reference_hi': (None, None), **cross_features}.items():
            designs = [('hi_only', design)] if features is None else [
                ('representation', pd.concat([design.drop(columns='representation_hi'), features], axis=1)),
                ('hi_and_representation', pd.concat([design, features], axis=1)),
            ]
            for kind, table in designs:
                fitted, metrics, params = fit_linear_probes(
                    table[table.split.eq('dev')], table[table.split.eq('test')], split, include_hi=False)
                result = metrics['representation']
                if kind == 'hi_only':
                    baseline_r2 = result['test']['r2']
                key = f'{target}.{name}.{kind}'
                reports[key] = dict(**result, delta_r2_over_hi=(
                    result['test']['r2'] - baseline_r2 if kind == 'hi_and_representation' else None))
                parameters[key] = params['representation']
                predicted = fitted.set_index(KEYS)['predicted_hi_representation']
                predictions[key] = pd.MultiIndex.from_frame(labels[KEYS]).map(predicted)
                test = fitted[fitted.probe_split.eq('test')]
                rows.extend(dict(method=name, output_type=kind, target=target, checkpoint_sha256=digest, alpha=None,
                                 **row) for row in sufficient_statistics(test, 'predicted_hi_representation', 'hi_gt'))

    return predictions, reports, parameters, rows


def run(probe_dir: Path, uihae_dir: Path, phase2_dir: Path, output: Path) -> Path:
    if output.exists():
        raise FileExistsError(output)
    labels, reference, _ = read_probe(probe_dir / 'kgld_mu_d')
    labels = labels[[*KEYS, 'probe_split', 'hi_gt']].sort_values(KEYS).reset_index(drop=True)
    split = {key: reference['metadata'][key] for key in PARTITION}
    targets = condition_targets(probe_dir / 'kgld_mu_d' / 'config.yaml')
    if not targets[KEYS].equals(labels[KEYS]):
        raise ValueError('condition/HI key mismatch')
    rows, cross_features = [], {}
    for model in HEALTH:
        directory = probe_dir / model
        frame, metrics, params = read_probe(directory)
        metadata = metrics['metadata']
        if ({key: metadata[key] for key in PARTITION} != split
                or not frame[labels.columns].sort_values(KEYS).reset_index(drop=True).equals(labels)):
            raise ValueError(f'{model}: different probe partition or reference labels')
        test = frame[frame.probe_split.eq('test')]
        for kind in ('representation', 'representation_ridge', 'hi'):
            if kind not in params:
                continue
            stats = sufficient_statistics(test, f'predicted_hi_{kind}', 'hi_gt')
            rows.extend(dict(method=model, output_type=kind, target='HI',
                             checkpoint_sha256=metadata['checkpoint']['sha256'],
                             alpha=params[kind].get('alpha'), **row) for row in stats)
        if model in CROSS:
            vectors = pd.read_csv(directory / 'probe_features.csv', float_precision='round_trip')
            vectors = vectors.sort_values(KEYS).reset_index(drop=True)
            if not vectors[[*KEYS, 'probe_split']].equals(labels[[*KEYS, 'probe_split']]):
                raise ValueError(f'{model}: representation keys differ from labels')
            columns = [col for col in vectors if col.startswith('representation_')]
            cross_features[model] = (vectors[columns], metadata['checkpoint']['sha256'])

    output.mkdir(parents=True, exist_ok=False)
    predictions, reports, parameters, condition_rows = fit_condition_probes(
        labels, targets, split, cross_features)
    rows.extend(condition_rows)

    ui = pd.read_csv(uihae_dir / 'scores.csv', float_precision='round_trip').sort_values(KEYS).reset_index(drop=True)
    ui_metrics = json.loads((uihae_dir / 'metrics.json').read_text())
    comparison = sorted(phase2_dir.glob('*/scores.csv'))
    if len(comparison) != 5:
        raise ValueError('expected five Phase 2 score tables')
    for scores in comparison + [uihae_dir / 'scores.csv']:
        frame = pd.read_csv(scores, float_precision='round_trip').sort_values(KEYS).reset_index(drop=True)
        if not np.isfinite(frame[['score', 'hi']]).all().all() or not frame[[*KEYS, 'hi_gt']].equals(
                labels[[*KEYS, 'hi_gt']]):
            raise ValueError(f'{scores}: invalid scores or comparison reference keys/values differ')
    test = ui[ui.split.eq('test')]
    stats = sufficient_statistics(test, 'hi', 'hi_gt')
    for row in stats:
        unit = row['unit']
        hi = test.loc[test.unit.eq(unit), 'hi']
        metrics = ui_metrics['test']['per_unit'][str(unit)]
        rows.append(dict(method='uihae', output_type='scaled_hi', target='HI',
                         checkpoint_sha256=ui_metrics['metadata']['checkpoint']['sha256'], alpha=None,
                         first_hi=hi.iloc[0], last_hi=hi.iloc[-1], monotonicity=metrics['monotonicity'],
                         signed_trendability=metrics['trendability'], mi=metrics['mi'], **row))
    predictions.to_csv(output / 'cross_predictions.csv', index=False)
    (output / 'cross_metrics.json').write_text(json.dumps(reports, indent=2, allow_nan=False))
    (output / 'cross_parameters.json').write_text(json.dumps(parameters, indent=2, allow_nan=False))
    pd.DataFrame(rows).to_csv(output / 'test_aggregates.csv', index=False)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe-dir', type=Path, required=True)
    parser.add_argument('--uihae-dir', type=Path, required=True)
    parser.add_argument('--phase2-evaluations', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.probe_dir, args.uihae_dir, args.phase2_evaluations, args.output_dir))


if __name__ == '__main__':
    main()
