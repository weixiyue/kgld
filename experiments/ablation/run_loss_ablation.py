"""Train three isolated KGLD loss ablations using the ordinary public interfaces."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml

from dataset import NCMAPSSDataset, RecordedSampler
from evaluate import run_evaluation
from experiments.ablation.run_knowledge_ablation import PRIOR_CONFIG
from models.kgld import KGLD
import train as training
from utils.ablation import (ABLATION_METRICS as METRICS, ablation_loaders, prepare_variant_data,
                            read_baseline, resolve_training_paths, write_ablation_table)
from utils.experiment import seed_run

BASE_CONFIG = Path(__file__).resolve().parents[2] / 'config/kgld.yaml'
EXPECTED_LOSS_WEIGHTS = dict(
    beta_d=0.1, beta_c=0.25, lambda_hsic=1.0, lambda_mono=10, lambda_spearman=0.5,
    ranking_margin=0.01, ranking_delta_t=3, spearman_tau=0.1,
)
VARIANTS = dict(no_hsic='lambda_hsic', no_pairwise='lambda_mono', no_spearman='lambda_spearman')


def check_variant_parameters(baseline: dict, config: dict, variant: str) -> None:
    """Require exactly the designated loss change, allowing only run bookkeeping."""
    expected, actual = copy.deepcopy(baseline), copy.deepcopy(config)
    if variant != 'full':
        expected['loss_weights'][VARIANTS[variant]] = 0
    for value in (expected, actual):
        for key in ('run_dir', 'run_metadata', 'log_dir', 'checkpoint_dir'):
            value.pop(key, None)
        for key in ('log_dir', 'checkpoint_dir'):
            value.get('logging', {}).pop(key, None)
        for key in ('name', 'description', 'seed', 'loss_ablation'):
            value.get('experiment', {}).pop(key, None)
        if not value.get('experiment'):
            value.pop('experiment', None)
    for key in ('in_features', 'w_summary_dim'):
        if key not in baseline['model']:
            actual['model'].pop(key, None)
    if actual != expected:
        raise ValueError(f'{variant}: parameters differ beyond the designated loss weight')


def variant_configs(baseline: dict, output: Path, seed: int,
                    config_path: Path = BASE_CONFIG, *,
                    variants: tuple[str, ...] = tuple(VARIANTS)) -> dict[str, dict]:
    """Validate current loss values before independently copying each variant."""
    if (baseline.get('loss_weights') != EXPECTED_LOSS_WEIGHTS
            or any(isinstance(value, bool) for value in baseline['loss_weights'].values())):
        raise ValueError(f'{config_path} loss_weights mismatch: expected {EXPECTED_LOSS_WEIGHTS!r}; '
                         f"found {baseline.get('loss_weights')!r}")
    if baseline.get('model_type') != 'kgld' or baseline.get('experiment', {}).get('baseline_type'):
        raise ValueError(f'{config_path} must describe full KGLD')
    configs = {}
    for variant in variants:
        config = copy.deepcopy(baseline)
        for key in ('run_metadata', 'run_dir', 'log_dir', 'checkpoint_dir'):
            config.pop(key, None)
        config.setdefault('experiment', {}).pop('description', None)
        config['experiment'].update(name=variant, seed=seed)
        if variant != 'full':
            config['loss_weights'][VARIANTS[variant]] = 0
            config['experiment']['loss_ablation'] = variant
        config['run_dir'] = str((output / variant).resolve())
        config.setdefault('logging', {}).update(log_dir=config['run_dir'], checkpoint_dir=config['run_dir'])
        config['run_metadata'] = dict(
            variant=variant, seed=seed, source_config=str(config_path), split_seed=42, sampler_seed=42,
        )
        check_variant_parameters(baseline, config, variant)
        configs[variant] = config
    return configs


def checkpoint_stage(epoch: int, settings: dict, epochs_completed: int) -> dict:
    """Map saved completed-epoch numbering to compute_total_loss's zero-based phase."""
    epoch_index = epoch - 1
    transition = int(settings['transition_end_epoch'])
    phase = ('reconstruction' if epoch_index < int(settings['warmup_end_epoch'])
             else 'kl_hsic_transition' if epoch_index < transition else 'temporal_constraints')
    return dict(
        best_epoch=epoch, best_training_epoch_zero_based=epoch_index, phase=phase,
        first_temporal_checkpoint_epoch=transition + 1,
        best_checkpoint_in_temporal_stage=epoch_index >= transition,
        epochs_completed=epochs_completed, training_reached_temporal_stage=epochs_completed > transition,
        selection='minimum_validation_reconstruction',
    )


def write_results(output: Path, results: dict) -> None:
    """Export one test row per variant, keeping missing values blank or as a dash."""
    rows = [[variant, *(values['test'].get(key) for _, key in METRICS)]
            for variant, values in results.items()]
    write_ablation_table(output, 'loss_ablation', 'Variant', rows)


def run(output: Path, seed: int, device: str, dry_run: bool = False, *, paired: bool = False,
        variants: tuple[str, ...] = tuple(VARIANTS)) -> None:
    """Train fresh variants through the ordinary checkpoint selection path."""
    allowed = {'full', *VARIANTS} if paired else set(VARIANTS)
    if not variants or len(set(variants)) != len(variants) or not set(variants) <= allowed:
        raise ValueError('select distinct loss-ablation variants; full requires paired mode')
    output = output.resolve()
    config_path = PRIOR_CONFIG if paired else BASE_CONFIG
    baseline, source = read_baseline(config_path, output)
    if paired:
        baseline['model']['prior_variant'] = 'full'
    configs = variant_configs(baseline, output, seed, config_path, variants=variants)
    for variant, config in configs.items():
        weight = VARIANTS.get(variant)
        change = {} if weight is None else {weight: dict(before=baseline['loss_weights'][weight], after=0)}
        print(json.dumps(dict(variant=variant, seed=seed, output=config['run_dir'],
            loss_change=change,
            bookkeeping={key: config[key] for key in ('experiment', 'run_dir', 'logging', 'run_metadata')}),
            ensure_ascii=False, indent=2), flush=True)
    if dry_run:
        print('Dry run: only the designated loss weight differs; no data/model loaded or output created.')
        return
    data = baseline['data']
    paths = resolve_training_paths(data)
    output.mkdir(parents=True, exist_ok=False)
    results, reports = {}, {}
    for variant, config in configs.items():
        train = NCMAPSSDataset(*paths, data, split='train', val_fraction=float(data['val_split']))
        val = NCMAPSSDataset(*paths, data, split='val', val_fraction=float(data['val_split']))
        prepare_variant_data(config, data, source, train, val)
        check_variant_parameters(baseline, config, variant)
        if paired:
            if (len(train), len(val)) != (516, 147):
                raise ValueError('paired loss ablation requires the original DS03 train/validation split')
            sampler = RecordedSampler(train, config['training'])
            train_loader = DataLoader(train, batch_sampler=sampler)
            val_loader = DataLoader(val, batch_size=sampler.k * sampler.m)
        else:
            train_loader, val_loader = ablation_loaders(train, val, config['training'])
        seed_run(seed)
        model = KGLD(config['model'])
        run_dir = output / variant
        result = training.train_model(model, train_loader, val_loader, config, device,
                                      run_dir=run_dir, audit=paired)
        actual = yaml.safe_load((run_dir / 'config.yaml').read_text(encoding='utf-8'))
        check_variant_parameters(baseline, actual, variant)
        checkpoint_path = Path(result['best_checkpoint'])
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if checkpoint['run_metadata']['variant'] != variant:
            raise ValueError('checkpoint variant differs from requested loss ablation')
        report = checkpoint_stage(checkpoint['epoch'], actual['training'], result['epochs_completed'])
        if not paired:
            # Retain the historical entry point's checkpoint metadata.
            checkpoint.update(config=actual, model_type='kgld', variant=variant, seed=seed,
                              selection=report['selection'], checkpoint_phase=report)
            torch.save(checkpoint, checkpoint_path)
        del checkpoint
        reports[variant] = report
        (run_dir / 'checkpoint_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(f'{variant} selected checkpoint:', json.dumps(report), flush=True)
        if not paired:
            evaluated = run_evaluation(str(run_dir / 'config.yaml'), str(checkpoint_path), str(run_dir), device)
            results[variant] = json.loads((evaluated / 'metrics.json').read_text(encoding='utf-8'))
        del model, train_loader, val_loader, train, val
    if not paired:
        write_results(output, results)
    (output / 'checkpoint_reports.json').write_text(json.dumps(reports, indent=2) + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--paired', action='store_true', help='use the DS03 paper budget and audit training')
    parser.add_argument('--variants', nargs='+', choices=('full', *VARIANTS), default=tuple(VARIANTS))
    args = parser.parse_args()
    run(args.output_dir, args.seed, args.device, args.dry_run, paired=args.paired, variants=tuple(args.variants))


if __name__ == '__main__':
    main()
