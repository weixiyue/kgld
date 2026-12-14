"""Ablation table contracts and loss isolation on CPU."""
import csv
from pathlib import Path
import tempfile
import unittest

import torch
import yaml

from experiments.ablation import run_knowledge_ablation as knowledge
from experiments.ablation import run_loss_ablation as loss
from models.kgld import KGLD
from utils.losses import (compute_total_loss, gaussian_kl_loss, hsic_loss, masked_recon_loss,
                          monotonicity_loss, soft_spearman_loss)


class AblationUtils(unittest.TestCase):
    def test_table_contracts(self):
        values = dict(mae=.1234567890123, rmse=None, monotonicity=.3, trendability=.4, fc=.5, mi=.6)
        cases = [
            (loss.write_results, 'loss_ablation', 'Variant',
             ['no_hsic', 'no_pairwise', 'no_spearman'], ['no_hsic', 'no_pairwise', 'no_spearman']),
            (knowledge.write_comparison, 'comparison', '变体',
             ['no_prior', 'no_film', 'no_prior_no_film'],
             ['w/o conditional prior', 'w/o FiLM', 'w/o conditional prior and FiLM']),
        ]
        for write, stem, title, variants, names in cases:
            with self.subTest(stem=stem), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                write(root, {v: dict(dev=dict(mae=99), test=values) for v in variants})
                self.assertEqual({p.name for p in root.iterdir()}, {stem + '.csv', stem + '.md'})
                with (root / f'{stem}.csv').open(encoding='utf-8', newline='') as file:
                    header, *rows = csv.reader(file)
                self.assertEqual(header, [title, 'MAE↓', 'RMSE↓', 'Mon↑', 'Tren↑', 'FC↑', 'MI↑'])
                self.assertEqual(rows, [[n, '0.1234567890123', '', '0.3', '0.4', '0.5', '0.6']
                                        for n in names])
                lines = (root / f'{stem}.md').read_text(encoding='utf-8').splitlines()
                self.assertEqual(lines[0], '| ' + ' | '.join(header) + ' |')
                self.assertEqual(lines[1], '| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
                self.assertEqual(lines[2:], [
                    f'| {n} | 0.123457 | — | 0.300000 | 0.400000 | 0.500000 | 0.600000 |'
                    for n in names])

    def test_absent_key_differs_from_null(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            loss.write_results(root, {'no_hsic': {'test': {}}})
            self.assertEqual((root / 'loss_ablation.md').read_text().count('—'), 6)
            with self.assertRaisesRegex(KeyError, 'mae'):
                knowledge.write_comparison(root, {'no_prior': {'test': {}}})

    def test_temporal_phase_gradients_match_retained_terms(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(17)
        config = yaml.safe_load(loss.BASE_CONFIG.read_text())
        config['model'].update(in_features=14, c_hidden=4, n_backbone_layers=1, n_decoder_layers=1)
        model = KGLD(config['model']).eval()
        x = torch.randn(8, 8, 14)
        mask = torch.ones(8, 8, dtype=torch.bool)
        units, cycles = torch.ones(8, dtype=torch.long), torch.arange(1, 9)
        out = model(x, mask, torch.randn(8, 11), torch.randn(8, 8, 4))
        weights = config['loss_weights']
        base = masked_recon_loss(out['x_hat'], x, mask)
        for branch in ('d', 'c'):
            base = base + weights[f'beta_{branch}'] * gaussian_kl_loss(
                out[f'mu_{branch}'], out[f'log_var_{branch}'],
                out[f'mu_{branch}_prior'], out[f'log_var_{branch}_prior'])
        penalties = {
            'no_hsic': weights['lambda_hsic'] * hsic_loss(out['z_d'], out['z_c']),
            'no_pairwise': weights['lambda_mono'] * monotonicity_loss(
                out['hi_raw'], cycles, units, delta_t=weights['ranking_delta_t'], margin=weights['ranking_margin']),
            'no_spearman': weights['lambda_spearman'] * soft_spearman_loss(
                out['hi_raw'], cycles, units, tau=weights['spearman_tau']),
        }
        params = list(model.parameters())
        for variant, cfg in loss.variant_configs(config, Path('unused'), 17).items():
            expected = base
            for name, term in penalties.items():
                if name != variant:
                    expected = expected + term
            settings = {**cfg['training'], **cfg['loss_weights']}
            actual, _ = compute_total_loss(out, x, mask, cycles, units,
                                           settings['transition_end_epoch'], settings)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            torch.testing.assert_close(torch.autograd.grad(actual, params, retain_graph=True),
                                       torch.autograd.grad(expected, params, retain_graph=True),
                                       atol=0, rtol=0)
