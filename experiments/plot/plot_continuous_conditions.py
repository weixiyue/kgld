"""Redraw continuous conditions from saved flight exports."""
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import input_arguments, latent_options, D_COLUMNS, check_ratio, check_samples, read_flights, read_json
from .style import DPI, paper_style, save_figure, CONTINUOUS, SCATTER_SIZE


def color_ranges(points):
    return {c: dict(vmin=float(points[c].min()), vmax=float(points[c].max()))
            for c in ('mean_mach', 'mean_altitude')}


def plot_conditions(points: pd.DataFrame, pca: dict, output: Path, *, ranges=None, **options) -> dict:
    """Use one full-test color scale per column and identical latent coordinates within each row."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    columns = ['mean_mach', 'mean_altitude']
    if ranges is None:
        ranges = color_ranges(points)
    ratio = pca['explained_variance_ratio']
    with paper_style():
        fig = plt.figure(figsize=(10, 8), layout='constrained')
        grid = fig.add_gridspec(2, 4, width_ratios=[1, .045, 1, .045])
        axes = np.empty((2, 2), dtype=object)
        for row in range(2):
            for col in range(2):
                axes[row, col] = fig.add_subplot(grid[row, 2 * col],
                    sharex=axes[row, 0] if col else None, sharey=axes[row, 0] if col else None)
        for col, condition in enumerate(columns):
            norm = Normalize(**ranges[condition])
            for row, xy_columns in enumerate([D_COLUMNS, ['PC1', 'PC2']]):
                ax = axes[row, col]
                scatter = ax.scatter(*points[xy_columns].to_numpy().T, c=points[condition],
                    cmap=CONTINUOUS, norm=norm, s=SCATTER_SIZE, alpha=.75, edgecolors='none')
                ax.set_aspect('equal', adjustable='box')
                ax.set_axisbelow(True)
                ax.grid(True)
                ax.margins(.10)
                ax.set_xlabel(r'$\mu_{d,1}$' if row == 0 else f'PC1 ({ratio[0]:.2%})')
                ax.set_ylabel(r'$\mu_{d,2}$' if row == 0 else f'PC2 ({ratio[1]:.2%})')
            fig.colorbar(scatter, cax=fig.add_subplot(grid[:, 2 * col + 1]),
                         label='Mean Mach number' if col == 0 else 'Mean altitude (dev z-score)')
        axes[0, 0].set_title('Flight mean Mach number', pad=12)
        axes[0, 1].set_title('Flight mean altitude', pad=12)
        save_figure(fig, output, 'continuous_condition_latent', **options)
    return ranges


def run(input_dir, output_dir, dpi=DPI, overwrite=False):
    input_dir = Path(input_dir)
    files = [input_dir / 'plot_data.csv', input_dir / 'metadata.json']
    points = read_flights(files[0], D_COLUMNS + ['PC1', 'PC2', 'mean_mach', 'mean_altitude'])
    meta = read_json(files[1])
    check_samples(points, meta.get('n_test'), meta.get('test_units'))
    if meta.get('pca_fit_split', 'dev') != 'dev' or not meta.get('all_panels_same_test_keys', True):
        raise ValueError('expected dev PCA and matching test flights')
    check_ratio(meta)
    ranges = meta['color_ranges'] if 'color_ranges' in meta else color_ranges(points)
    for column in ('mean_mach', 'mean_altitude'):
        limits = ranges[column]
        if not np.isfinite([limits['vmin'], limits['vmax']]).all() or limits['vmin'] > limits['vmax']:
            raise ValueError(f'invalid range for {column}')
    plot_conditions(points, meta, output_dir, ranges=ranges, color_ranges=ranges,
                    explained_variance_ratio=meta['explained_variance_ratio'],
                    **latent_options(points, meta, files, dpi, overwrite))


def main():
    run(**vars(input_arguments(__doc__)))


if __name__ == '__main__':
    main()
