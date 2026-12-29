"""Paired prior, staged invariance and fit-only short-window normalization."""
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from models import build_model
from models.kgld import KGLD, PriorNetwork
from train import validate
from utils.losses import compute_total_loss, gaussian_kl_loss, hsic_loss
from utils.preprocess import fit_window_minmax


class PriorAblationTests(unittest.TestCase):
    def setUp(self):
        self.model_config = dict(in_features=14, c_hidden=8, n_backbone_layers=1,
                                 n_decoder_layers=1, decoder_use_W_summary=True)
        self.loss_config = dict(warmup_end_epoch=10, transition_end_epoch=25,
                                beta_d=.1, beta_c=.25, lambda_hsic=1, lambda_mono=10,
                                lambda_spearman=.5, ranking_margin=.01,
                                ranking_delta_t=3, spearman_tau=.1)
        self.x = torch.randn(8, 12, 14)
        self.mask = torch.ones(8, 12, dtype=torch.bool)
        self.u = torch.randn(8, 11)
        self.w = torch.randn(8, 12, 4)
        self.cycles = torch.arange(1, 9)
        self.units = torch.ones(8, dtype=torch.long)

    def loss(self, outputs, epoch, settings, **kwargs):
        return compute_total_loss(outputs, self.x, self.mask, self.cycles,
                                  self.units, epoch, settings, **kwargs)

    def test_shared_initialization_forward_and_default_loss(self):
        def build(**config):
            torch.manual_seed(42)
            return KGLD(dict(self.model_config, **config)).eval()

        implicit = build()
        full = build(prior_variant='full')
        expected = implicit(self.x, self.mask, self.u, self.w)
        actual = full(self.x, self.mask, self.u, self.w)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        for epoch in (0, 10, 25):
            expected_total, expected_terms = self.loss(expected, epoch, self.loss_config)
            actual_total, actual_terms = self.loss(
                actual, epoch, dict(self.loss_config, lambda_hsic_u=0), u=self.u)
            self.assertEqual(expected_total.item(), actual_total.item())
            self.assertEqual(expected_terms.keys(), actual_terms.keys())
            for key in expected_terms:
                self.assertEqual(float(actual_terms[key]), float(expected_terms[key]))

        for variant in ('fixed_d', 'fixed_c', 'fixed_both', 'invariant_d'):
            model = build(prior_variant=variant)
            self.assertEqual(model.state_dict().keys(), full.state_dict().keys())
            for key, parameter in model.state_dict().items():
                torch.testing.assert_close(parameter, full.state_dict()[key], rtol=0, atol=0)
            self.assertTrue(model.decoder.use_W_summary)
            output = model(self.x, self.mask, self.u, self.w)
            for key in ('mu_d', 'mu_c', 'hi_raw', 'x_hat'):
                torch.testing.assert_close(output[key], actual[key], rtol=0, atol=0)
        changed = full(self.x, self.mask, -self.u, self.w + 1)
        self.assertFalse(torch.equal(changed['mu_c'], actual['mu_c']))
        self.assertFalse(torch.equal(changed['x_hat'], actual['x_hat']))

    def test_fixed_gaussians_and_conditional_gradients(self):
        for variant, fixed in [('fixed_d', {0}), ('fixed_c', {1}),
                               ('fixed_both', {0, 1}), ('invariant_d', {0})]:
            prior = PriorNetwork(dict(self.model_config, prior_variant=variant))
            # The historical d head initializes to zero. Give it a nonzero weight
            # to distinguish a conditional head from a fixed prior in this test.
            with torch.no_grad():
                prior.zd_head.weight.fill_(.1)
            first, second = prior(self.u), prior(-self.u)
            for branch, head in enumerate((prior.zd_head, prior.zc_head)):
                m, v = first[2 * branch:2 * branch + 2]
                mu = torch.full_like(m, .7, requires_grad=True)
                logvar = torch.full_like(v, -.4)
                loss = gaussian_kl_loss(mu, logvar, m, v)
                loss.backward(retain_graph=True)
                if branch in fixed:
                    for index in (2 * branch, 2 * branch + 1):
                        self.assertEqual(torch.count_nonzero(first[index]).item(), 0)
                        self.assertTrue(torch.equal(first[index], second[index]))
                    expected = .5 * (mu.square() + logvar.exp() - 1 - logvar).mean()
                    torch.testing.assert_close(loss, expected)
                    self.assertIsNone(head.weight.grad)
                else:
                    self.assertFalse(torch.equal(m, second[2 * branch]))
                    self.assertGreater(head.weight.grad.abs().sum().item(), 0)
                self.assertGreater(mu.grad.abs().sum().item(), 0)

    def test_paired_no_film_changes_only_the_condition_posterior(self):
        for variant in ('full', 'fixed_both'):
            config = dict(self.model_config, prior_variant=variant)
            torch.manual_seed(42)
            source = build_model({}, config)
            after_source = torch.get_rng_state()
            torch.manual_seed(42)
            stripped = build_model({}, dict(config, disable_zc_film=True))
            self.assertTrue(torch.equal(torch.get_rng_state(), after_source))
            retained = {k: v for k, v in source.state_dict().items() if '.film_generator.' not in k}
            self.assertEqual(retained.keys(), stripped.state_dict().keys())
            for name, tensor in stripped.state_dict().items():
                self.assertTrue(torch.equal(tensor, retained[name]), name)

            inputs = (self.x, self.mask, self.u, self.w)
            torch.manual_seed(123)
            full = source(*inputs)
            after_forward = torch.get_rng_state()
            torch.manual_seed(123)
            reduced = stripped(*inputs)
            self.assertTrue(torch.equal(torch.get_rng_state(), after_forward))
            for key in ('mu_d', 'log_var_d', 'z_d', 'hi_raw', 'mu_d_prior',
                        'log_var_d_prior', 'mu_c_prior', 'log_var_c_prior'):
                torch.testing.assert_close(reduced[key], full[key], rtol=0, atol=0)
            self.assertFalse(torch.equal(reduced['mu_c'], full['mu_c']))
            stripped.eval()
            fixed = stripped(*inputs)
            changed_u = stripped(self.x, self.mask, -self.u, self.w)
            changed_w = stripped(self.x, self.mask, self.u, self.w + 1)
            self.assertTrue(torch.equal(fixed['mu_c'], changed_u['mu_c']))
            self.assertTrue(torch.equal(fixed['log_var_c'], changed_u['log_var_c']))
            self.assertFalse(torch.equal(fixed['x_hat'], changed_w['x_hat']))
            total, terms = self.loss(reduced, 25, self.loss_config)
            self.assertTrue(torch.isfinite(total))
            self.assertGreater(terms['kl_d'], 0)
            self.assertGreater(terms['kl_c'], 0)
            self.assertIn('hsic', terms)

    def test_validation_reconstruction_ignores_batch_targets_and_identifiers(self):
        model = build_model({}, dict(self.model_config, disable_zc_film=True))
        inputs = (self.x, self.mask, self.u, self.w)
        first = TensorDataset(*inputs, self.cycles, self.units, torch.zeros_like(self.cycles))
        second = TensorDataset(*inputs, -self.cycles, -self.units, torch.ones_like(self.cycles))
        device = torch.device('cpu')
        self.assertEqual(validate(model, DataLoader(first, batch_size=3), 1, device),
                         validate(model, DataLoader(second, batch_size=3), 1, device))

    def test_invariance_is_added_only_after_warmup(self):
        model = KGLD(dict(self.model_config, prior_variant='invariant_d')).eval()
        output = model(self.x, self.mask, self.u, self.w)
        settings = dict(self.loss_config, lambda_hsic_u=1)
        for epoch in (9, 10, 25):
            base, base_terms = self.loss(output, epoch, self.loss_config)
            active, terms = self.loss(output, epoch, settings, u=self.u)
            expected = hsic_loss(output['mu_d'], self.u) if epoch >= 10 else base.new_zeros(())
            torch.testing.assert_close(active, base + expected, rtol=0, atol=0)
            self.assertEqual(terms['hsic_u'], expected.item())
            self.assertEqual(terms['hsic'], base_terms['hsic'])
        gradient, = torch.autograd.grad(active, output['mu_d'])
        self.assertTrue(torch.isfinite(gradient).all())


class WindowMinMaxTests(unittest.TestCase):
    def test_fit_units_only_and_constant_train_channel(self):
        cycles = {
            (1, 1): dict(X_s=np.array([[1, 4], [2, 4]]), W=np.array([[2], [6]])),
            (2, 1): dict(X_s=np.array([[0, 4], [3, 4]]), W=np.array([[1], [5]])),
            (3, 1): dict(X_s=np.array([[-100, 0], [100, 100]]), W=np.array([[99], [99]])),
        }
        bounds = fit_window_minmax(cycles, sorted(cycles), [1, 2])
        np.testing.assert_array_equal(bounds['X_s'], [[0, 4], [3, 4]])
        np.testing.assert_array_equal(bounds['W'], [[1], [6]])
