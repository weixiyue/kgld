"""Sequential knowledge ablations using the current kgld.yaml and shared train loop."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
import yaml

from dataset import NCMAPSSDataset, RecordedSampler
from torch.utils.data import DataLoader
import evaluate as evaluation
from models import build_model
from models.vae import build_knowledge_ablation
import train as training
from utils.ablation import (ABLATION_METRICS as METRICS, ablation_loaders, prepare_variant_data,
                            read_baseline, resolve_training_paths, write_ablation_table)
from utils.experiment import seed_run as seed_model

BASE_CONFIG = Path(__file__).resolve().parents[2] / 'config/kgld.yaml'
VARIANTS = {
    'no_prior': 'w/o conditional prior',
    'no_film': 'w/o FiLM',
    'no_prior_no_film': 'w/o conditional prior and FiLM',
}
PRIOR_CONFIG = BASE_CONFIG.with_name('ablation') / 'kgld_prior.yaml'
PRIOR_VARIANTS = ('full', 'fixed_d', 'fixed_c', 'fixed_both', 'invariant_d')
FILM_VARIANTS = ('no_film', 'no_prior_no_film')
CHECKPOINT_TYPE = 'kgld_knowledge_ablation'


def check_experiment_parameters(baseline: dict, config: dict) -> None:
    """Allow only variant/seed metadata, output paths and derived input dimensions."""
    expected, actual = copy.deepcopy(baseline), copy.deepcopy(config)
    for value in (expected, actual):
        value.pop('run_metadata', None)
        value.pop('run_dir', None)
        for key in ('log_dir', 'checkpoint_dir'):
            value.get('logging', {}).pop(key, None)
        for key in ('seed', 'knowledge_ablation'):
            value.get('experiment', {}).pop(key, None)
        if not value.get('experiment'):
            value.pop('experiment', None)
    for key in ('in_features', 'w_summary_dim'):
        if key not in baseline['model']:
            actual['model'].pop(key, None)
    if actual != expected:
        raise ValueError('ablation experiment parameters differ from current kgld.yaml baseline')


def variant_configs(baseline: dict, output: Path, seed: int) -> dict[str, dict]:
    """Deepcopy the one current baseline; no historical/full-run settings are read."""
    if baseline.get('model_type') != 'kgld' or baseline.get('experiment', {}).get('baseline_type'):
        raise ValueError('config/kgld.yaml must describe the complete KGLD model')
    configs = {}
    for variant in VARIANTS:
        config = copy.deepcopy(baseline)
        config.setdefault('experiment', {}).update(seed=seed, knowledge_ablation=variant)
        config['run_dir'] = str((output / variant).resolve())
        config.setdefault('logging', {}).update(log_dir=config['run_dir'], checkpoint_dir=config['run_dir'])
        config.setdefault('run_metadata', {}).update(
            seed=seed, variant=variant, split_seed=42, sampler_seed=42,
            source_config=str(BASE_CONFIG), checkpoint_loader='experiments.ablation.run_knowledge_ablation.load_ablation_checkpoint',
        )
        check_experiment_parameters(baseline, config)
        configs[variant] = config
    return configs


def mark_ablation_checkpoint(path: Path, baseline: dict) -> None:
    """Finalize this new run's selected checkpoint with its actual variant/config."""
    config = yaml.safe_load((path.parent / 'config.yaml').read_text(encoding='utf-8'))
    check_experiment_parameters(baseline, config)
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    variant = config['experiment']['knowledge_ablation']
    if variant not in VARIANTS or checkpoint['run_metadata']['variant'] != variant:
        raise ValueError('checkpoint variant does not match run config')
    checkpoint.update(model_type=CHECKPOINT_TYPE, variant=variant, config=config,
                      seed=config['run_metadata']['seed'], selection='minimum_validation_reconstruction')
    torch.save(checkpoint, path)


def load_ablation_checkpoint(path: str | Path, device: str = 'cpu') -> tuple[torch.nn.Module, dict, dict]:
    """Rebuild the recorded ablation, strictly loading its selected state_dict."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get('model_type') != CHECKPOINT_TYPE:
        raise ValueError('expected a finalized knowledge-ablation checkpoint')
    config = checkpoint['config']
    variant = checkpoint['variant']
    if (variant not in VARIANTS or config['experiment']['knowledge_ablation'] != variant
            or checkpoint['run_metadata']['variant'] != variant):
        raise ValueError('inconsistent checkpoint ablation identifiers')
    model = build_knowledge_ablation(config['model'], variant)
    if checkpoint['decoder_use_W_summary'] != model.decoder.use_W_summary:
        raise ValueError('checkpoint decoder_use_W_summary differs from saved config')
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.to(device).eval(), config, checkpoint


def evaluate_ablation(path: Path, device: str) -> dict:
    """Adapt only model loading; reuse public inference, labels, scaling and metrics."""
    model, config, checkpoint = load_ablation_checkpoint(path, device)
    output = path.parent
    for name in ('metrics.json', 'scores.csv', 'hi_curves_dev.png', 'hi_curves_test.png'):
        if (output / name).exists():
            raise FileExistsError(output / name)
    data = config['data']
    h5_path = evaluation._resolve_main_h5_path(data)
    processed = {}

    def datasets():
        # Construct test only after dev inference, as in the original experiment.
        for split, subset in [('dev', 'train'), ('test', 'test')]:
            dataset = NCMAPSSDataset(h5_path, None, data, split=subset, val_fraction=0.0)
            if str(dataset.processed_path) != config['run_metadata']['processed_data']:
                raise ValueError('evaluation preprocessing source differs from training')
            processed[split] = str(dataset.processed_path)
            yield split, dataset

    dev, test, scaler, metrics, references = evaluation.evaluate_splits(
        model, datasets(), data, h5_path, device, config.get('evaluation', {}).get('batch_size', 64),
    )
    metadata = dict(
        protocol_version=evaluation.PROTOCOL_VERSION, model_type=CHECKPOINT_TYPE,
        variant=checkpoint['variant'], config=config, training_run_metadata=checkpoint['run_metadata'],
        checkpoint=dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        epoch=checkpoint['epoch'], selection=checkpoint['selection']),
        scaling=scaler, reference_HI=references, processed_data=processed, device=device,
        mi_random_state=42, score='deterministic posterior mean through unchanged KGLD HIHead',
        dev_definition='all original development flights (train union validation)',
    )
    evaluation.write_evaluation_results(output, dev, test, metadata, metrics, save_plots=True)
    return metrics


def write_comparison(output: Path, results: dict) -> None:
    """Export test overall metrics separately for each ablation; do not rerun full KGLD."""
    rows = [[VARIANTS[variant], *(values['test'][key] for _, key in METRICS)]
            for variant, values in results.items()]
    write_ablation_table(output, 'comparison', '变体', rows)


def run(output: Path, seed: int, device: str, dry_run: bool = False) -> None:
    """Train exactly three variants through train_model, then reevaluate selected weights."""
    output = output.resolve()
    baseline, source = read_baseline(BASE_CONFIG, output)
    configs = variant_configs(baseline, output, seed)
    for variant, config in configs.items():
        differences = {key: value for key, value in config.items() if baseline.get(key) != value}
        print(json.dumps(dict(variant=variant, description=VARIANTS[variant], output=config['run_dir'],
                              config_changes=differences), ensure_ascii=False, indent=2), flush=True)
    if dry_run:
        print('Dry run: experiment parameters match kgld.yaml; no model/data loaded or output created.')
        return
    data = baseline['data']
    paths = resolve_training_paths(data)
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for variant, config in configs.items():
        train = NCMAPSSDataset(*paths, data, split='train', val_fraction=float(data['val_split']))
        val = NCMAPSSDataset(*paths, data, split='val', val_fraction=float(data['val_split']))
        prepare_variant_data(config, data, source, train, val)
        check_experiment_parameters(baseline, config)
        train_loader, val_loader = ablation_loaders(train, val, config['training'])
        seed_model(seed)
        model = build_knowledge_ablation(config['model'], variant)
        result = training.train_model(model, train_loader, val_loader, config, device,
                                      run_dir=output / variant)
        checkpoint_path = Path(result['best_checkpoint'])
        mark_ablation_checkpoint(checkpoint_path, baseline)
        results[variant] = evaluate_ablation(checkpoint_path, device)
        del model, train_loader, val_loader, train, val
    write_comparison(output, results)


def run_prior(output: Path, seed: int, device: str, dry_run: bool = False,
              variants: tuple[str, ...] = PRIOR_VARIANTS) -> None:
    """Run paired prior-output ablations with the paper snapshot budget."""
    output = output.resolve()
    baseline, source = read_baseline(PRIOR_CONFIG, output)
    if dry_run:
        print(f'{PRIOR_CONFIG}: seed {seed}, {baseline["training"]["total_epochs"]} epochs, {variants}')
        return
    data = baseline['data']
    paths = resolve_training_paths(data)
    train = NCMAPSSDataset(*paths, data, split='train', val_fraction=data['val_split'])
    val = NCMAPSSDataset(*paths, data, split='val', val_fraction=data['val_split'])
    if (len(train), len(val)) != (516, 147):
        raise ValueError('prior ablation requires the original DS03 train/validation split')
    output.mkdir(parents=True, exist_ok=False)
    for variant in variants:
        config = copy.deepcopy(baseline)
        config['experiment'] = dict(seed=seed)
        if variant in FILM_VARIANTS:
            config['model']['disable_zc_film'] = True
            config['model']['prior_variant'] = 'full' if variant == 'no_film' else 'fixed_both'
        else:
            config['model']['prior_variant'] = variant
        if variant == 'invariant_d':
            config['loss_weights']['lambda_hsic_u'] = 1
        config['run_metadata'] = dict(seed=seed, variant=variant, split_seed=42, sampler_seed=42,
                                      source_config=str(PRIOR_CONFIG))
        prepare_variant_data(config, data, source, train, val)
        settings = config['training']
        sampler = RecordedSampler(train, settings)
        train_loader = DataLoader(train, batch_sampler=sampler)
        val_loader = DataLoader(val, batch_size=sampler.k * sampler.m)
        seed_model(seed)
        model = build_model(config, config['model'])
        training.train_model(model, train_loader, val_loader, config, device,
                             run_dir=output / variant, audit=True)
        del model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--prior', action='store_true', help='run the paper-budget paired prior ablation')
    parser.add_argument('--prior-variants', nargs='+', choices=PRIOR_VARIANTS + FILM_VARIANTS)
    args = parser.parse_args()
    if args.prior:
        torch.set_num_threads(2)
        run_prior(args.output_dir, args.seed, args.device, args.dry_run,
                  tuple(args.prior_variants) if args.prior_variants else PRIOR_VARIANTS)
    else:
        if args.prior_variants:
            parser.error('--prior-variants requires --prior')
        run(args.output_dir, args.seed, args.device, args.dry_run)


if __name__ == '__main__':
    main()
