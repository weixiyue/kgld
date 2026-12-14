"""Inspect plotted values and provenance independently of rendering differences."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
import numpy as np
import pandas as pd

from experiments.plot import (plot_ablation, plot_continuous_conditions, plot_hi_curves,
                              plot_kgld_latent, plot_latent_flight_category, plot_latent_summary,
                              plot_main_comparison, style)
from test_latent_summary import exports


class PaperPlots(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / 'figures'
        self.addCleanup(plt.close, 'all')

    def metadata(self, name):
        data = json.loads((self.out / f'{name}.meta.json').read_text())
        self.assertEqual(data['figure_name'], name)
        self.assertEqual(set(data['source_files']), set(data['source_sha256']))
        self.assertTrue(data['font'])
        for extension, magic in [('pdf', b'%PDF'), ('png', b'\x89PNG')]:
            file = self.out / f'{name}.{extension}'
            self.assertTrue(file.read_bytes().startswith(magic))
            self.assertIn(file.name, data['files'])
        return data

    def test_pure_imports(self):
        subprocess.run([sys.executable, '-B', '-c', """
import importlib, pathlib, sys
for path in pathlib.Path('experiments/plot').glob('plot_*.py'):
    importlib.import_module('experiments.plot.' + path.stem)
for mod in ('torch','h5py','sklearn','train','evaluate','dataset','models','experiments.analysis'):
    assert mod not in sys.modules, mod
"""], cwd=Path(__file__).resolve().parents[1], check=True)

    def test_latents_without_checkpoint_cache_or_fit(self):
        health, operating = exports(self.root)
        (self.root / 'best.pt').unlink()
        (self.root / 'cache.h5').unlink()
        tab = pd.read_csv(operating / 'test_projection.csv', float_precision='round_trip')
        pca = json.loads((operating / 'pca_parameters.json').read_text())
        meta = json.loads((operating / 'metadata.json').read_text())
        meta.update(explained_variance_ratio=pca['explained_variance_ratio'],
                    color_ranges=dict(mean_mach=dict(vmin=.1, vmax=.9), mean_altitude=dict(vmin=-3, vmax=3)))
        (self.root / 'metadata.json').write_text(json.dumps(meta))
        tab.assign(mean_mach=.4, mean_altitude=.2).to_csv(self.root / 'plot_data.csv', index=False)
        with patch('torch.load', side_effect=AssertionError), patch('h5py.File', side_effect=AssertionError), \
                patch('sklearn.decomposition.PCA.fit', side_effect=AssertionError), patch.object(plt, 'close'):
            plot_latent_summary.run(health, operating, self.out, dpi=50)
            plot_kgld_latent.run(health, self.out, dpi=50)
            arrow = plt.gcf().axes[0].texts[0]
            delta = np.subtract(arrow.xy, arrow.xyann)
            w = meta['hi_head_weight']
            np.testing.assert_allclose(delta / np.linalg.norm(delta), w / np.linalg.norm(w))
            plot_latent_flight_category.run(operating, self.out, dpi=50)
            ax = plt.gcf().axes[1]
            self.assertIn(f"{pca['explained_variance_ratio'][0]:.2%}", ax.get_xlabel())
            for fc, collection in enumerate(ax.collections, 1):
                np.testing.assert_array_equal(collection.get_offsets(), tab.loc[tab.Fc == fc, ['PC1', 'PC2']])
                self.assertEqual(to_hex(collection.get_facecolors()[0]).upper(), style.COLORS[fc-1])
            plot_continuous_conditions.run(self.root, self.out, dpi=50)
            self.assertEqual(plt.gcf().axes[2].collections[0].get_clim(), (.1, .9))
            np.testing.assert_array_equal(plt.gcf().axes[2].collections[0].get_offsets(), tab[['PC1', 'PC2']])
        for name in ['latent_summary', 'latent_space', 'latent_flight_category', 'continuous_condition_latent']:
            self.assertEqual(self.metadata(name)['checkpoint_sha256'], meta['checkpoint']['sha256'])
        meta['checkpoint']['sha256'] = 'different'
        (operating / 'metadata.json').write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            plot_latent_summary.load_points(health, operating)

    def test_hi_raw_order_and_file_guards(self):
        csv = self.root / 'scores.csv'
        csv.write_text('split,unit,cycle,score,hi,hi_gt,rul\ndev,1,1,2,8,,1\n'
                       'test,2,1,1,.4,.5,0\ntest,1,2,7,-.2,0,0\ntest,1,1,12,1.3,1,1\n')
        before = csv.read_bytes()
        font = list(plt.rcParams['font.family'])
        with patch.object(plt, 'close'):
            plot_hi_curves.run(self.root, self.out, dpi=60)
            first, second = plt.gcf().axes
            np.testing.assert_array_equal(first.lines[0].get_xydata(), [[1, 1.3], [2, -.2]])
            np.testing.assert_array_equal(first.lines[1].get_ydata(), [1, 0])
            np.testing.assert_array_equal(second.lines[0].get_ydata(), [.4])
        plt.close('all')
        self.assertEqual(font, plt.rcParams['font.family'])
        info = self.metadata('hi_curves_test')
        self.assertEqual(info['dpi'], 60)
        self.assertEqual(info['units'], [1, 2])
        with self.assertRaises(FileExistsError):
            plot_hi_curves.run(self.root, self.out)
        with self.assertRaisesRegex(ValueError, 'units'):
            plot_hi_curves.run(self.root, self.out, units=[7])
        with self.assertWarnsRegex(UserWarning, 'Reference'):
            plot_hi_curves.run(self.root, self.out, split='dev', dpi=50)
        protected = self.out / 'hi_curves_dev.png'
        original = protected.read_bytes()
        plot_hi_curves.run(self.root, self.out, units=[2], overwrite=True, dpi=50)
        self.assertEqual(self.metadata('hi_curves_test')['units'], [2])
        self.assertEqual(original, protected.read_bytes())
        self.assertEqual(before, csv.read_bytes())
        self.assertFalse(plt.get_fignums())

    def test_manifest_order_and_missing_values(self):
        (self.root / 'main_results.csv').write_text('方法,运行名称,MAE↓,MI↑\nNew,b,,.2\nKGLD,a,.125,.6\n')
        (self.root / 'manifest.yaml').write_text('runs: [{name: KGLD}, {name: New}]')
        (self.root / 'summary.json').write_text('{"counts":{"skipped":1}}')
        with self.assertWarnsRegex(UserWarning, 'Incomplete'), patch.object(plt, 'close'):
            plot_main_comparison.run(self.root, self.out, ['mi', 'mae'], dpi=60)
            mi, mae = plt.gcf().axes
            self.assertEqual([label.get_text() for label in mi.get_yticklabels()], ['KGLD', 'New'])
            self.assertEqual([line.get_xdata()[0] for line in mae.lines], [.125])
            self.assertIn('MI↑', mi.get_title())
            self.assertIn('MAE↓', mae.get_title())
            self.assertEqual(mi.lines[1].get_color(), style.method_color('New'))
        self.assertTrue(self.metadata('main_comparison')['incomplete'])

    def test_variant_tables_and_recorded_pair_sign(self):
        csv = self.root / 'comparison.csv'
        for header, name in [('Variant', 'loss'), ('变体', 'knowledge')]:
            csv.write_text(f'{header},RMSE↓\nb,.4\na,.7\n')
            plot_ablation.run(csv, self.out, name, dpi=50)
            self.assertEqual(self.metadata(name)['methods'], ['b', 'a'])
        with self.assertRaises(ValueError):
            plot_ablation.run(csv, self.out, '../invalid')
        csv.write_text('split,metric,true,false,false_minus_true\ntest,mae,.4,.1,-.299\ndev,mae,.2,.3,.1\n')
        with patch.object(plt, 'close'):
            plot_ablation.run(csv, self.out, 'paired', dpi=50)
            ax = plt.gcf().axes[0]
            self.assertEqual([t.get_text() for t in ax.texts], ['Δ = +0.1', 'Δ = -0.299'])
            self.assertEqual([line.get_xdata()[0] for line in ax.lines], [.2, .3, .4, .1])
        self.assertEqual(self.metadata('paired')['difference'], 'false_minus_true')
