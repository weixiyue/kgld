"""Combine existing paper-checkpoint health and flight-category latent plots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import (HEALTH, OPERATING, KEYS, D_COLUMNS, RTOL, ATOL, load_health,
                        load_operating, latent_options)
from .style import COLORS, CONTINUOUS, DPI, output_arguments, paper_style, save_figure


def load_points(health_dir: Path, operating_dir: Path) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Join verified test exports and reuse the trained HI weight and dev PCA without fitting."""
    left, weight, health = load_health(health_dir)
    right, pca, operating = load_operating(operating_dir)
    digest = health['checkpoint']['sha256']
    if not digest or digest != operating['checkpoint']['sha256']:
        raise ValueError('latent exports must use the same checkpoint SHA256')
    if (Path(health['data']['processed']).resolve() != Path(operating['data']['processed']).resolve()
            or health['resolved_config']['model'] != operating['resolved_config']['model']
            or health['resolved_config']['data'] != operating['resolved_config']['data']):
        raise ValueError('latent exports differ in model or preprocessing source')
    joined = right.merge(left, on=KEYS, how='outer', validate='one_to_one', indicator=True,
                          suffixes=('', '_health'))
    if not joined['_merge'].eq('both').all():
        raise ValueError('health/operating test flight-key coverage mismatch')
    np.testing.assert_allclose(joined[D_COLUMNS], joined[['representation_0', 'representation_1']],
                               rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(joined.Fc, joined.Fc_health)
    points = joined[KEYS + D_COLUMNS + ['PC1', 'PC2', 'Fc', 'hi_gt', 'score']].sort_values(KEYS).reset_index(drop=True)
    if not np.isfinite(points.drop(columns='split').to_numpy()).all() or not points.Fc.isin([1, 2, 3]).all():
        raise ValueError('nonfinite coordinates/HI or invalid flight category')
    np.testing.assert_allclose(points[D_COLUMNS].to_numpy() @ weight, points.score, rtol=RTOL, atol=ATOL)
    metadata = dict(checkpoint=health['checkpoint'], data=health['data'],
        health_source=str(health_dir.resolve()), operating_source=str(operating_dir.resolve()),
        hi_head_weight=weight.tolist(), pca_source=str((operating_dir / 'pca_parameters.json').resolve()),
        explained_variance_ratio=pca['explained_variance_ratio'], n_pca_fit=len(pca['fit_keys']), pca_fit_split='dev',
        n_test=len(points), units=sorted(points.unit.unique().astype(int).tolist()),
        Fc_counts={str(int(k)): int(v) for k, v in points.Fc.value_counts().sort_index().items()},
        identical_test_keys=True, network_inference=False, pca_refit=False,
        category_basis=operating['category_encoding_basis'],
        reference_key_provenance=health['data']['reference_key_provenance'])
    return points, weight, metadata


def plot_summary(points: pd.DataFrame, weight: np.ndarray, metadata: dict, output: Path, **options) -> None:
    """Plot both branches for the same flights; only the left panel has the trained HI arrow."""
    import matplotlib.pyplot as plt

    xy = points[D_COLUMNS].to_numpy()
    low, high = xy.min(axis=0), xy.max(axis=0)
    span = float(np.max(high - low)) or 1.
    center = (low + high) / 2
    middle = np.array([center[0], high[1] + .27 * span])
    delta = weight / np.linalg.norm(weight) * .28 * span
    ratio = metadata['explained_variance_ratio']
    with paper_style():
        fig = plt.figure(figsize=(10.5, 4.8), layout='constrained')
        grid = fig.add_gridspec(1, 3, width_ratios=[1, .045, 1.15])
        left, bar, right = [fig.add_subplot(grid[0, i]) for i in range(3)]
        scatter = left.scatter(*xy.T, c=points.hi_gt, cmap=CONTINUOUS, s=14, alpha=.75, edgecolors='none')
        fig.colorbar(scatter, cax=bar, label='Reference HI')
        left.set(xlabel=r'$\mu_{d,1}$', ylabel=r'$\mu_{d,2}$',
                 xlim=(center[0]-.66*span, center[0]+.66*span),
                 ylim=(low[1]-.12*span, high[1]+.52*span))
        left.annotate('', xy=middle+delta/2, xytext=middle-delta/2,
                      arrowprops=dict(arrowstyle='-|>', color='black', lw=1.6, mutation_scale=14))
        left.text(middle[0], high[1]+.46*span, 'Increasing HI', ha='center', va='center')
        for fc, color in enumerate(COLORS, 1):
            selected = points.Fc.eq(fc)
            right.scatter(points.loc[selected, 'PC1'], points.loc[selected, 'PC2'],
                          color=color, label=f'Fc {fc}', s=14, alpha=.65, edgecolors='none')
        right.set(xlabel=f'PC1 ({ratio[0]:.2%})', ylabel=f'PC2 ({ratio[1]:.2%})')
        right.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=3, frameon=False)
        right.margins(.1)
        for ax in (left, right):
            ax.set_aspect('equal', adjustable='box')
            ax.set_axisbelow(True)
            ax.grid(True)
        left.set_title('(a) Degradation representation', pad=34)
        right.set_title('(b) Operating-response representation', pad=34)
        save_figure(fig, output, 'latent_summary', **options)


def run(health_dir: str, operating_dir: str, output_dir: str, dpi=DPI, overwrite=False) -> Path:
    output = Path(output_dir)
    health, operating = Path(health_dir), Path(operating_dir)
    points, weight, metadata = load_points(health, operating)
    files = [health / f for f in HEALTH] + [operating / f for f in OPERATING]
    plot_summary(points, weight, metadata, output,
                 explained_variance_ratio=metadata['explained_variance_ratio'],
                 hi_head_weight=weight.tolist(), **latent_options(points, metadata, files, dpi, overwrite))
    # Keep legacy sidecars in fresh directories. Never replace data on a redraw.
    csv, info = output / 'plot_data.csv', output / 'metadata.json'
    if not any(path.exists() or path.is_symlink() for path in (csv, info)):
        points.to_csv(csv, index=False, mode='x')
        with info.open('x', encoding='utf-8') as stream:
            json.dump(metadata, stream, indent=2, allow_nan=False)
    else:
        print('Existing sidecars retained. See latent_summary.meta.json for current sources.')
    print(f'Combined plot saved to {output}; identical test flights={len(points)}', flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--health-dir', default='runs/kgld_latent_visualization')
    parser.add_argument('--operating-dir', default='runs/kgld_latent_flight_category')
    output_arguments(parser)
    args = parser.parse_args()
    run(**vars(args))


if __name__ == '__main__':
    main()
