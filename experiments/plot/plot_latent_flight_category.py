"""Redraw latent flight category from saved flight exports."""
from pathlib import Path

import pandas as pd

from .artifacts import input_arguments, latent_options, D_COLUMNS, OPERATING, load_operating
from .style import DPI, paper_style, save_figure, COLORS, SCATTER_SIZE


def plot_comparison(test: pd.DataFrame, parameters: dict, output: Path, **options) -> None:
    """Draw all test flights with independent equal-aspect latent and PCA coordinate axes."""
    import matplotlib.pyplot as plt

    ratio = parameters['explained_variance_ratio']
    with paper_style():
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
        for ax, columns in zip(axes, [D_COLUMNS, ['PC1', 'PC2']], strict=True):
            for fc, color in enumerate(COLORS, start=1):
                xy = test.loc[test.Fc.eq(fc), columns].to_numpy()
                ax.scatter(*xy.T, color=color, label=f'Fc {fc}', s=SCATTER_SIZE, alpha=.65, edgecolors='none')
            ax.set_aspect('equal', adjustable='box')
            ax.set_axisbelow(True)
            ax.grid(True)
            ax.margins(.10)
            ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=3, frameon=False)
        axes[0].set(xlabel=r'$\mu_{d,1}$', ylabel=r'$\mu_{d,2}$')
        axes[1].set(xlabel=f'PC1 ({ratio[0]:.2%})', ylabel=f'PC2 ({ratio[1]:.2%})')
        axes[0].set_title('(a) Degradation representation', pad=38)
        axes[1].set_title('(b) Operating-response representation', pad=38)
        save_figure(fig, output, 'latent_flight_category', **options)


def run(input_dir, output_dir, dpi=DPI, overwrite=False):
    input_dir = Path(input_dir)
    points, pca, meta = load_operating(input_dir)
    files = [input_dir / f for f in OPERATING]
    plot_comparison(points, pca, output_dir, explained_variance_ratio=pca['explained_variance_ratio'],
                    **latent_options(points, meta, files, dpi, overwrite))


def main():
    run(**vars(input_arguments(__doc__)))


if __name__ == '__main__':
    main()
