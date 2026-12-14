"""Exact CPU comparisons against the original flight-level inference expressions."""
from pathlib import Path
import unittest

import numpy as np
import torch
from torch.utils.data import TensorDataset
import yaml

from evaluate import predict_cycles
from models import build_model, get_method_name
from models.inference import extract_representation, predict_health_score
from models.ocald import OCALD, to_valid_prefix
from models.vae import build_knowledge_ablation

ROOT = Path(__file__).resolve().parents[1]


class ModelInference(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(12)
        self.x = torch.randn(3, 8, 14)
        self.mask = torch.arange(8)[None, :] >= torch.tensor([[0], [2], [4]])
        self.u = torch.randn(3, 11)
        self.w = torch.randn(3, 8, 4)
        self.x[~self.mask] = 0
        self.w[~self.mask] = 0

    def check_outputs(self, model, score, vector, width):
        actual = predict_health_score(model, self.x, self.mask, self.u, self.w)
        features = extract_representation(model, self.x, self.mask, self.w)
        self.assertEqual(actual.shape, (3,))
        self.assertEqual(features.shape, (3, width))
        # assert_close also verifies dtype and device by default.
        torch.testing.assert_close(actual, score, atol=0, rtol=0)
        torch.testing.assert_close(features, vector, atol=0, rtol=0)

    @torch.no_grad()
    def test_kgld_family(self):
        config = dict(in_features=14, c_hidden=4, n_backbone_layers=1, n_decoder_layers=1,
                      d_zd=2, d_zc=8, u_dim=11, decoder_use_W_summary=True)
        for variant in ('kgld', 'oc_ivae', 'vae', 'cvae', 'no_prior', 'no_film', 'no_prior_no_film'):
            with self.subTest(variant=variant):
                if variant.startswith('no_'):
                    model = build_knowledge_ablation(config, variant)
                elif variant in ('vae', 'cvae'):
                    model = build_model(dict(experiment=dict(baseline_type=variant)), config)
                else:
                    model = build_model(dict(model_type=variant), config)
                model.eval()
                score = model(self.x, self.mask, self.u, self.w)['hi_raw']
                vector = model.zd_branch(model.backbone(self.x, self.mask), self.mask)[0]
                self.check_outputs(model, score, vector, 2)

    @torch.no_grad()
    def test_ocald(self):
        for use_w in (False, True):
            model = OCALD(dict(in_features=14, gru_layers=1, bidirectional=False,
                               latent_i_dim=8, latent_c_dim=8, decoder_use_w=use_w,
                               sensor_hidden_dim=4, condition_dim=4, condition_hidden_dim=4,
                               decoder_hidden_dims=[4, 4], hi_hidden_dim=4)).eval()
            score = model.health_score(self.x, self.w, self.mask)
            x, _, mask = to_valid_prefix(self.x, self.w, self.mask)
            self.check_outputs(model, score, model.encode(x, mask)[0], 8)

    @torch.no_grad()
    def test_proposal(self):
        config = yaml.safe_load((ROOT / 'config/baselines/proposal_cnn_c.yaml').read_text())
        model = build_model(config, dict(config['model'], window_size=8)).eval()
        z = model.encode(self.x)
        self.check_outputs(model, z, z[:, None], 1)

    def test_unsupported(self):
        model = torch.nn.Identity()
        with self.assertRaisesRegex(ValueError, 'Identity'):
            predict_health_score(model, self.x, self.mask, self.u, self.w)
        with self.assertRaisesRegex(ValueError, 'Identity'):
            extract_representation(model, self.x, self.mask, self.w)
        with self.assertRaisesRegex(ValueError, 'unknown model_type'):
            get_method_name(dict(model_type='unknown'))

    @torch.no_grad()
    def test_residual_flight_dispatch(self):
        data = TensorDataset(self.x, self.mask, self.u, self.w, *([torch.arange(3)] * 3))
        data.samples = [(1, i) for i in range(3)]
        state = dict(components=np.eye(1, 112, dtype=np.float32), mean=np.zeros(112, dtype=np.float32),
                     direction=-1, fit_split='dev')
        for variant in ('a', 'b'):
            config = yaml.safe_load((ROOT / f'config/baselines/residual_{variant}_short_window.yaml').read_text())
            model = build_model(config, config['model']).eval()
            with self.assertRaises(ValueError):
                predict_health_score(model, self.x, self.mask, self.u, self.w)
            with self.assertRaises(ValueError):
                extract_representation(model, self.x, self.mask, self.w)
            expected = -(model(self.x, self.w) - self.x).abs()[:, 0, 0]
            scores = predict_cycles(model, data, residual_state=state)
            np.testing.assert_array_equal(scores.score.to_numpy(), expected.numpy())

    def test_method_names(self):
        cases = [
            ({}, 'KGLD'), (dict(model_type='oc_ivae'), 'KGLD'),
            (dict(experiment=dict(baseline_type='vae')), 'VAE'),
            (dict(experiment=dict(baseline_type='cvae')), 'cVAE'),
            (dict(model_type='proposal_cnn'), 'Proposal-C'),
            (dict(model_type='ocald', training=dict(pipeline='joint'), model=dict(decoder_use_w=True)),
             'OCALD (joint, decoder W=True)'),
            (dict(model_type='residual', model=dict(variant='A'), data={}), 'Residual-A (flight)'),
            (dict(model_type='residual', model=dict(variant='B'), data=dict(input_mode='short_window')),
             'Residual-B (short_window)'),
        ]
        for config, expected in cases:
            self.assertEqual(get_method_name(config), expected)
