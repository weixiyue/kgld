"""Shared data preparation and test tables for KGLD loss and knowledge ablations."""
from __future__ import annotations

import copy
import csv
import hashlib
from pathlib import Path

import yaml
from torch.utils.data import DataLoader

from dataset import UnitStratifiedSampler
from models.tcn import W_SUMMARY_DIM
import train as training

ABLATION_METRICS = (
    ('MAE↓', 'mae'), ('RMSE↓', 'rmse'), ('Mon↑', 'monotonicity'),
    ('Tren↑', 'trendability'), ('FC↑', 'fc'), ('MI↑', 'mi'),
)


def read_baseline(path: Path, output: Path) -> tuple[dict, bytes]:
    """Keep the same source bytes for parsing and the training provenance hash."""
    if output.exists():
        raise FileExistsError(f'output root already exists: {output}')
    source = path.read_bytes()
    return yaml.safe_load(source), source


def resolve_training_paths(data: dict) -> tuple[str, str | None]:
    """Record absolute snapshot paths while keeping the original dataset arguments."""
    h5_path = training._resolve_main_h5_path(data)
    cycle_hi_path = training._resolve_cycle_hi_path(data, h5_path)
    data['h5_path'] = str(h5_path.absolute())
    data['cycle_hi_path'] = None if cycle_hi_path is None else str(cycle_hi_path.absolute())
    if data.get('test_cycle_hi_path') is not None:
        data['test_cycle_hi_path'] = str(Path(data['test_cycle_hi_path']).absolute())
    return str(h5_path), None if cycle_hi_path is None else str(cycle_hi_path)


def prepare_variant_data(config: dict, data: dict, source: bytes, train, val) -> None:
    """Complete the variant snapshot before its experiment-specific parameter check."""
    config['data'] = copy.deepcopy(data)
    config['model'].setdefault('in_features', int(train[0][0].shape[-1]))
    config['model'].setdefault('w_summary_dim', W_SUMMARY_DIM)
    config['run_metadata'].update(
        source_config_sha256=hashlib.sha256(source).hexdigest(), processed_data=str(train.processed_path),
        train_units=sorted({key[0] for key in train.samples}), val_units=sorted({key[0] for key in val.samples}),
    )


def ablation_loaders(train, val, settings: dict) -> tuple[DataLoader, DataLoader]:
    """Use the baseline unit sampler and sequential validation batches."""
    k, m = int(settings['k_units_per_batch']), int(settings['m_cycles_per_unit'])
    train_loader = DataLoader(train, batch_sampler=UnitStratifiedSampler(train, k=k, m=m))
    val_loader = DataLoader(val, batch_size=k * m, shuffle=False)
    return train_loader, val_loader


def write_ablation_table(output: Path, stem: str, title: str, rows: list[list]) -> None:
    """Write ordered test values at CSV precision and six decimal places in Markdown."""
    columns = [title, *(label for label, _ in ABLATION_METRICS)]
    with (output / f'{stem}.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)
    lines = ['| ' + ' | '.join(columns) + ' |',
             '| ' + ' | '.join(['---'] + ['---:'] * len(ABLATION_METRICS)) + ' |']
    for name, *values in rows:
        cells = [name] + ['—' if value is None else f'{value:.6f}' for value in values]
        lines.append('| ' + ' | '.join(cells) + ' |')
    (output / f'{stem}.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
