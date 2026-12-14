"""Draw each engine separately using the exported HI without rescaling."""
import argparse
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .artifacts import read_flights, read_json
from .style import (DPI, DOUBLE, SINGLE, REFERENCE, method_color, output_arguments,
                    panel, paper_style, save_figure)


def run(input_dir, output_dir, split='test', units=None, dpi=DPI, overwrite=False):
    folder = Path(input_dir)
    files = [folder / 'scores.csv']
    data = read_flights(files[0], ['score', 'hi', 'rul'], ('dev', 'test'))
    data = data[data.split == split].sort_values(['unit', 'cycle'])
    if data.empty:
        raise ValueError(f'no scores for {split}')
    if units is not None:
        missing = set(units) - set(data.unit)
        if missing or not units:
            raise ValueError(f'invalid units for {split}: {sorted(missing)}')
        data = data[data.unit.isin(units)]
    units = data.unit.unique().astype(int).tolist()
    reference = 'hi_gt' in data and data.hi_gt.notna().any()
    if not reference:
        warnings.warn('Reference HI unavailable, showing predictions only')
    elif not np.isfinite(data.hi_gt).all():
        raise ValueError('incomplete reference HI for selected flights')

    meta = {}
    if (folder / 'metrics.json').is_file():
        files.append(folder / 'metrics.json')
        meta = read_json(files[-1]).get('metadata', {})
    config = meta.get('config', {})
    kind = config.get('experiment', {}).get('baseline_type') or config.get('model_type')
    method = {'kgld': 'KGLD', 'oc_ivae': 'KGLD', 'vae': 'VAE', 'cvae': 'cVAE',
              'ocald': 'OCALD', 'proposal_cnn': 'Proposal-C'}.get(kind, kind)
    if kind == 'residual':
        method = 'Residual-' + config['model']['variant']
    columns = min(2, len(units))
    rows = (len(units) + columns - 1) // columns
    with paper_style():
        fig = plt.figure(figsize=(SINGLE if columns == 1 else DOUBLE, rows * 2.35 + .3),
                         layout='constrained')
        for i, (unit, frame) in enumerate(data.groupby('unit')):
            ax = fig.add_subplot(rows, columns, i + 1)
            marker = '.' if len(frame) == 1 else None
            ax.plot(frame.cycle, frame.hi, label='Predicted HI', marker=marker,
                    color=method_color(method) if method else '#0072B2')
            if reference:
                ax.plot(frame.cycle, frame.hi_gt, '--', label='Reference HI',
                        marker=marker, color=REFERENCE)
            ax.set(title=panel(i, f'Unit {int(unit)} ({split})'), xlabel='Cycle', ylabel='Health Indicator')
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.grid(axis='y')
        fig.legend(*ax.get_legend_handles_labels(), loc='outside upper center', ncol=2, frameon=False)
        save_figure(fig, output_dir, f'hi_curves_{split}', sources=files, dpi=dpi, overwrite=overwrite,
                    split=split, units=units, reference=bool(reference), source_run=str(folder.resolve()),
                    checkpoint_sha256=meta.get('checkpoint', {}).get('sha256'),
                    methods=[method] if method else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--split', choices=['dev', 'test'], default='test')
    parser.add_argument('--units', nargs='+', type=int)
    output_arguments(parser)
    run(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
