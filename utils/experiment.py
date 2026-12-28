"""Run snapshots and state-dict outputs shared by training entry points."""
from __future__ import annotations

import csv
from pathlib import Path
import random

import numpy as np
import torch
import yaml

from dataset import NCMAPSSDataset, ShortWindowDataset
from evaluate import _resolve_main_h5_path
from utils.checkpoint import save_training_checkpoint


def load_training_config(path: str | Path) -> dict:
    """Check the shared YAML structure before model-specific validation."""
    with open(path, encoding='utf-8') as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError('config file must contain a YAML mapping')
    for section in ('data', 'training', 'model'):
        if not isinstance(config.get(section), dict):
            raise ValueError(f'config must include section {section!r}')
    return config


def resolve_run_dir(config_path: str | Path, run_dir: str | Path | None) -> Path:
    """Reject existing runs before data preparation, without creating anything."""
    output = Path(run_dir) if run_dir else Path('runs') / Path(config_path).stem
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'run directory already exists: {output}')
    return output


def create_run_dir(output: Path, config: dict) -> None:
    """Reserve the directory exclusively and record its actual location."""
    output.mkdir(parents=True, exist_ok=False)
    config['run_dir'] = str(output.resolve())


def runtime_metadata(train, val, device: str) -> dict:
    """Read dataset indexes only. Never advance a loader or sampler."""
    metadata = dict(device=str(torch.device(device)), torch_version=str(torch.__version__),
                    numpy_version=np.__version__, torch_num_threads=torch.get_num_threads())
    if hasattr(train, 'processed_path'):
        metadata['processed_data'] = str(train.processed_path)
    for name, dataset in [('train_units', train), ('val_units', val)]:
        if hasattr(dataset, 'samples'):
            metadata[name] = sorted({int(key[0]) for key in dataset.samples})
    return metadata


def seed_run(seed: int) -> None:
    """Recordable Python/NumPy/PyTorch initialization; no cross-framework RNG claim."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def start_run(config_path: str, run_dir: str | None, model_type: str,
              device: str, smoke: bool) -> tuple[dict, Path, NCMAPSSDataset | ShortWindowDataset,
                                                NCMAPSSDataset | ShortWindowDataset]:
    """Resolve common data and record the actual train/val units, without labels."""
    config = load_training_config(config_path)
    if config.get('model_type') != model_type:
        raise ValueError(f'configuration must specify model_type: {model_type}')
    training = config['training']
    if training['checkpoint_selection'] != 'last_epoch' or training['split_seed'] != 42:
        raise ValueError('migrated experiments require last_epoch and the shared split_seed=42')
    seed_run(training['seed'])
    training['device'] = device
    output = resolve_run_dir(config_path, run_dir)
    data = config['data']
    data['h5_path'] = str(Path(_resolve_main_h5_path(data)).resolve())
    for key in ('cycle_hi_path', 'test_cycle_hi_path', 'processed_dir'):
        if data.get(key) is not None:
            data[key] = str(Path(data[key]).resolve())
    dataset_class = (ShortWindowDataset if model_type in ('residual', 'uihae')
                     and data.get('input_mode') == 'short_window' else NCMAPSSDataset)
    train = dataset_class(data['h5_path'], None, data, split='train',
                           val_fraction=data['val_split'], random_seed=training['split_seed'])
    val = dataset_class(data['h5_path'], None, data, split='val',
                         val_fraction=data['val_split'], random_seed=training['split_seed'])
    if data.get('window_normalization') == 'fit_minmax':
        if sorted({unit for unit, _ in train.flight_keys}) != data['window_minmax_fit_units']:
            raise ValueError('short-window Min–Max fit units differ from actual training units')
    config['model']['in_features'] = int(train[0][0].shape[-1])
    config['run_metadata'] = dict(
        source_config=str(Path(config_path).resolve()), seed=training['seed'],
        split_seed=training['split_seed'], sampler_seed=training['seed'], smoke=smoke,
        **runtime_metadata(train, val, device),
    )
    create_run_dir(output, config)
    return config, output, train, val


def save_config(output: Path, config: dict) -> None:
    """Save the resolved actual configuration, including smoke limits."""
    (output / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')


def append_history(output: Path, row: dict, *, first: bool, echo: bool = True) -> None:
    """Persist only the model's real loss terms, weights and work counters."""
    with (output / 'history.csv').open('a', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if first:
            writer.writeheader()
        writer.writerow(row)
    if echo:
        print(row, flush=True)


def save_experiment_checkpoint(path: Path, model: torch.nn.Module,
                               optimizer: torch.optim.Optimizer, config: dict,
                               stage: str, epoch: int, *, residual_state: dict | None = None) -> None:
    """Store complete actual settings; 'best.pt' deliberately selects the last epoch."""
    extra = {} if residual_state is None else {'residual_state': residual_state}
    save_training_checkpoint(path, model, optimizer, config, epoch=epoch, stage=stage,
                             selection='last_epoch', seed=config['training']['seed'], **extra)
