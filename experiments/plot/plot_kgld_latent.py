"""Redraw KGLD latent from saved flight exports."""
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import input_arguments, latent_options, COORDINATES, HEALTH, load_health
from .style import DPI, paper_style, save_figure, COLORS, CONTINUOUS


def projection_geometry(points, weight):
    xy = points[COORDINATES].to_numpy()
    low, high = xy.min(axis=0), xy.max(axis=0)
    span = float(np.max(high - low))
    if span == 0:
        span = 1.0  # Drawing extent only; coordinates remain unchanged.
    center = (low + high) / 2
    direction = weight / np.linalg.norm(weight)
    # Reserve a top band outside the full point cloud. Both arrow endpoints stay in it.
    length = 0.28 * span
    midpoint = np.array([center[0], high[1] + 0.27 * span])
    start, end = midpoint - direction * length / 2, midpoint + direction * length / 2
    xlim = [center[0] - 0.66 * span, center[0] + 0.66 * span]
    ylim = [low[1] - 0.12 * span, high[1] + 0.52 * span]
    return dict(label_position=[midpoint[0], high[1] + .46 * span], xlim=xlim, ylim=ylim,
                arrow_start=start.tolist(), arrow_end=end.tolist(),
                arrow='positive trained weight a; translated and uniformly scaled, not a time direction',
                coordinates='original posterior means; no per-coordinate scaling or dimensionality reduction')


def plot_latent(points: pd.DataFrame, weight: np.ndarray, output: Path, **options) -> dict:
    """Use unmodified latent coordinates, equal scales and the same translated arrow in both panels."""
    import matplotlib.pyplot as plt

    xy = points[COORDINATES].to_numpy()
    geometry = projection_geometry(points, weight)
    xlim, ylim = geometry['xlim'], geometry['ylim']
    start, end = geometry['arrow_start'], geometry['arrow_end']
    with paper_style():
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.8), layout='constrained', sharex=True, sharey=True)
        scatter = axes[0].scatter(*xy.T, c=points.hi_gt, cmap=CONTINUOUS, s=15, alpha=.75,
                                  edgecolors='none')
        fig.colorbar(scatter, ax=axes[0], label='Reference HI', fraction=.046, pad=.035)
        for fc, color in enumerate(COLORS, start=1):
            selected = points.Fc.eq(fc)
            axes[1].scatter(*xy[selected].T, color=color, s=15, alpha=.75,
                            edgecolors='none', label=f'Fc {fc}')
        axes[1].legend(loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=3,
                       frameon=False, handletextpad=.3, columnspacing=.9)
        axes[0].set_title('(a) Reference health', pad=42)
        axes[1].set_title('(b) Flight category', pad=42)
        for ax in axes:
            ax.set(xlabel=r'$\mu_{d,1}$', ylabel=r'$\mu_{d,2}$', xlim=xlim, ylim=ylim)
            ax.set_aspect('equal', adjustable='box')
            ax.set_axisbelow(True)
            ax.grid(True)
            ax.annotate('', xy=end, xytext=start,
                        arrowprops=dict(arrowstyle='-|>', color='black', lw=1.6, mutation_scale=14))
            ax.text(*geometry['label_position'], r'$a$: increasing HI', ha='center', va='center')
        save_figure(fig, output, 'latent_space', **options)
    return geometry


def run(input_dir, output_dir, dpi=DPI, overwrite=False):
    input_dir = Path(input_dir)
    points, weight, meta = load_health(input_dir)
    files = [input_dir / f for f in HEALTH]
    plot_latent(points, weight, output_dir, hi_head_weight=weight.tolist(),
                **latent_options(points, meta, files, dpi, overwrite))


def main():
    run(**vars(input_arguments(__doc__)))


if __name__ == '__main__':
    main()
