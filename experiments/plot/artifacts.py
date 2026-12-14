"""Flight tables and latent export checks without model or dataset dependencies."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .style import output_arguments

KEYS = ['split', 'unit', 'cycle']
D_COLUMNS = [f'mu_d_{i}' for i in range(2)]
C_COLUMNS = [f'mu_c_{i}' for i in range(8)]
COORDINATES = ['representation_0', 'representation_1']
RTOL, ATOL = 2e-5, 2e-6
HEALTH = ('latent_points.csv', 'projection.json')
OPERATING = ('test_projection.csv', 'metadata.json', 'latent_features.csv', 'pca_parameters.json')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_flights(path, columns, splits=('test',)):
    frame = pd.read_csv(path, float_precision='round_trip')
    missing = set(KEYS + columns) - set(frame)
    if missing:
        raise ValueError(f'{path}: missing {sorted(missing)}')
    keys = frame[['unit', 'cycle']].to_numpy(float)
    if (frame.empty or frame.duplicated(KEYS).any() or not np.isfinite(keys).all()
            or (keys != np.floor(keys)).any() or not frame.split.isin(splits).all()):
        raise ValueError(f'{path}: invalid or duplicate split/unit/cycle keys')
    if not np.isfinite(frame[columns].to_numpy(float)).all():
        raise ValueError(f'{path}: nonfinite plot data')
    if 'Fc' in frame and not frame.Fc.isin([1, 2, 3]).all():
        raise ValueError(f'{path}: invalid flight category')
    return frame


def check_samples(frame, count, units):
    if (count is not None and len(frame) != count
            or units is not None and sorted(frame.unit.unique()) != sorted(units)):
        raise ValueError('flight coverage mismatch with metadata')


def load_health(folder):
    points = read_flights(folder / HEALTH[0], COORDINATES + ['Fc', 'hi_gt', 'score'])
    meta = read_json(folder / HEALTH[1])
    check_samples(points, meta.get('n_flights'), meta.get('units'))
    weight = np.asarray(meta['hi_head_weight'], dtype=float)
    if weight.shape != (2,) or not np.isfinite(weight).all() or np.linalg.norm(weight) == 0:
        raise ValueError('expected a finite nonzero two-dimensional HIHead weight')
    np.testing.assert_allclose(points[COORDINATES].to_numpy() @ weight, points.score, rtol=RTOL, atol=ATOL)
    return points, weight, meta


def check_ratio(meta):
    ratio = np.asarray(meta['explained_variance_ratio'])
    if ratio.shape != (2,) or not np.isfinite(ratio).all() or (ratio < 0).any() or ratio.sum() > 1 + 1e-12:
        raise ValueError('invalid PCA variance ratios')


def load_operating(folder):
    points = read_flights(folder / OPERATING[0], D_COLUMNS + ['Fc', 'PC1', 'PC2'])
    meta = read_json(folder / OPERATING[1])
    features = read_flights(folder / OPERATING[2], D_COLUMNS + C_COLUMNS + ['Fc'], ('dev', 'test'))
    pca = read_json(folder / OPERATING[3])
    check_ratio(pca)
    for split in ('dev', 'test'):
        sample = meta.get('samples', {}).get(split, {})
        check_samples(features[features.split == split], sample.get('n_flights'), sample.get('units'))
    dev = features[features.split == 'dev'].sort_values(KEYS)
    if (pca.get('feature_columns', C_COLUMNS) != C_COLUMNS or pca.get('fit_labels_used')
            or pca.get('n_components', 2) != 2):
        raise ValueError('expected unlabelled PCA of the original condition columns')
    if (dev.empty or pca['fit_keys'] != dev[KEYS].values.tolist() or pca['fit_split'] != 'dev'
            or pca['svd_solver'] != 'full' or pca['standardization'] or pca['whiten']):
        raise ValueError('PCA must use all dev raw posterior means without scaling')
    test = features[features.split == 'test'].sort_values(KEYS)
    ordered = points.sort_values(KEYS)
    if test[KEYS].values.tolist() != ordered[KEYS].values.tolist():
        raise ValueError('operating test key coverage mismatch')
    np.testing.assert_array_equal(test[D_COLUMNS + ['Fc']], ordered[D_COLUMNS + ['Fc']])
    np.testing.assert_allclose((test[C_COLUMNS].to_numpy() - pca['mean']) @ np.array(pca['components']).T,
                               ordered[['PC1', 'PC2']], rtol=1e-12, atol=1e-14)
    return points, pca, meta


def input_arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--input-dir', required=True, type=Path)
    output_arguments(parser)
    return parser.parse_args()


def latent_options(points, meta, files, dpi, overwrite):
    checkpoint = meta.get('checkpoint', {})
    return dict(sources=files, dpi=dpi, overwrite=overwrite, split='test',
                units=sorted(points.unit.unique().astype(int).tolist()),
                checkpoint_sha256=checkpoint.get('sha256'),
                source_run=str(Path(checkpoint['path']).parent) if checkpoint.get('path') else None)
