"""Render test variants or paired W-summary values and the recorded false minus true."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .style import DOUBLE, DPI, output_arguments, panel, paper_style, save_figure
from .tables import LABELS, draw_table, metric_key, read_table, select_metrics, table_arguments

PAIR = ['true', 'false', 'false_minus_true']


def draw_pairs(frame, metrics, output, name, **options):
    frame['metric'] = frame.metric.map(metric_key)
    keys = select_metrics(frame.metric.unique(), metrics)
    splits = [s for s in ('dev', 'test') if s in set(frame.split)]
    if (not splits or not frame.split.isin(splits).all() or frame.duplicated(['split', 'metric']).any()
            or not np.isfinite(frame[PAIR].to_numpy(float)).all()):
        raise ValueError('invalid paired results')
    indexed = frame.set_index(['split', 'metric'])
    values = indexed.loc[[(s, k) for k in keys for s in splits], PAIR]
    columns = min(2, len(keys))
    with paper_style():
        fig = plt.figure(figsize=(DOUBLE, 1.95 * ((len(keys) + 1) // 2) + .45), layout='constrained')
        for i, key in enumerate(keys):
            ax = fig.add_subplot((len(keys) + 1) // 2, columns, i + 1)
            ax.set_title(panel(i, LABELS[key]))
            ax.set_yticks(range(len(splits)), splits)
            ax.set_ylim(len(splits) - .3, -.35)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis='x')
            for j, split in enumerate(splits):
                on, off, delta = values.loc[(split, key)]
                ax.plot(on, j, 'o', color='#0072B2', label='true')
                ax.plot(off, j, 'x', color='#D55E00', label='false')
                ax.text(.5, j + .35, f'Δ = {delta:+.5g}', transform=ax.get_yaxis_transform(),
                        ha='center', va='center', fontsize=9)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles[:2], labels[:2], title='W-summary  (Δ = false − true)',
                   loc='outside upper center', ncol=2, frameon=False)
        save_figure(fig, output, name, metrics=keys, split=splits, methods=PAIR[:2],
                    difference=PAIR[2], **options)


def run(input_file, output_dir, name, metrics=None, dpi=DPI, overwrite=False):
    path = Path(input_file)
    options = dict(sources=[path], source_run=str(path.resolve().parent), dpi=dpi, overwrite=overwrite)
    if set(['split', 'metric'] + PAIR) <= set(pd.read_csv(path, nrows=0)):
        draw_pairs(pd.read_csv(path, float_precision='round_trip'), metrics, output_dir, name, **options)
    else:
        draw_table(read_table(path, ('variant', '变体')), metrics, output_dir, name, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-file', required=True)
    parser.add_argument('--name', required=True)
    table_arguments(parser)
    output_arguments(parser)
    run(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
