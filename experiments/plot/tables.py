"""Faceted point plots of exported values, with one scale per metric."""
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .style import DOUBLE, method_color, panel, paper_style, save_figure

LABELS = {'mae': 'MAE↓', 'rmse': 'RMSE↓', 'mape': 'MAPE↓', 'monotonicity': 'Mon↑',
          'trendability': 'Tren↑', 'fc': 'FC↑', 'mi': 'MI↑'}


def metric_key(value):
    key = value.strip().lower().rstrip('↑↓')
    return {'mon': 'monotonicity', 'tren': 'trendability'}.get(key, key)


def select_metrics(available, requested):
    keys = [metric_key(k) for k in requested] if requested else list(available)
    if not keys or len(set(keys)) != len(keys) or set(keys) - (set(available) & LABELS.keys()):
        raise ValueError(f'expected distinct metrics from {list(available)}')
    return keys


def read_table(path, headers):
    frame = pd.read_csv(path, float_precision='round_trip', keep_default_na=False,
                        na_values=['', 'NaN', 'nan', 'N/A', '—', '-'])
    first = frame.columns[0]
    if (first.lower() not in headers or frame.empty or frame[first].isna().any()
            or frame[first].duplicated().any()):
        raise ValueError(f'{path}: expected unique nonempty {headers} rows')
    frame[first] = frame[first].astype(str)
    frame = frame.set_index(first)
    frame.columns = [metric_key(c) for c in frame]
    if frame.columns.duplicated().any():
        raise ValueError('duplicate metric columns')
    return frame


def draw_table(frame, metrics, output, name, **options):
    keys = select_metrics([k for k in frame if k in LABELS], metrics)
    values = frame[keys].to_numpy(float)
    if np.isinf(values).any():
        raise ValueError('infinite metric value')
    methods = frame.index.tolist()
    columns = min(len(keys), 2)
    rows = (len(keys) + columns - 1) // columns
    with paper_style():
        fig = plt.figure(figsize=(DOUBLE, rows * (1 + .32 * len(methods))), layout='constrained')
        for i, key in enumerate(keys):
            ax = fig.add_subplot(rows, columns, i + 1)
            ax.set_title(panel(i, LABELS[key]))
            ax.set_yticks(range(len(methods)), methods)
            ax.set_ylim(len(methods) - .5, -.5)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.grid()
            ax.margins(x=.12)
            for j, method in enumerate(methods):
                value = values[j, i]
                if np.isnan(value):
                    ax.text(.5, j, 'N/A', transform=ax.get_yaxis_transform(), ha='center', va='center')
                else:
                    ax.plot(value, j, 'D' if method == 'KGLD' else 'o', color=method_color(method))
        save_figure(fig, output, name, methods=methods, metrics=keys, split='test', **options)


def table_arguments(parser):
    parser.add_argument('--metrics', nargs='+', help='e.g. mae rmse mon tren fc mi')
