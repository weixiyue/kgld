"""Checkpoint schema, strict guards and exact CPU inference across formats."""
from pathlib import Path
import tempfile
import unittest

import torch

from evaluate import load_evaluation_model, read_evaluation_checkpoint
from models import build_model, get_method_name
from train import load_checkpoint, save_checkpoint
from utils.experiment import save_config, save_experiment_checkpoint


class CheckpointCompatibility(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / 'best.pt'
        self.config = dict(
            model_type='kgld', data=dict(h5_path='synthetic.h5', val_split=.2),
            model=dict(in_features=14, c_hidden=4, n_backbone_layers=1,
                       n_decoder_layers=1, decoder_use_W_summary=True),
            training={}, run_metadata=dict(processed_data='prepared.h5', seed=None))
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(29)
        self.x = torch.randn(2, 8, 14)
        self.inputs = (self.x, torch.ones(2, 8, dtype=torch.bool),
                       torch.randn(2, 11), torch.randn(2, 8, 4))

    def read(self):
        return read_evaluation_checkpoint(str(self.root / 'config.yaml'), str(self.path), 'cpu')

    def test_kgld_family_new_and_legacy(self):
        for variant, name in [(None, 'KGLD'), ('vae', 'VAE'), ('cvae', 'cVAE')]:
            with self.subTest(variant=variant):
                config = dict(self.config, experiment=dict(baseline_type=variant))
                save_config(self.root, config)
                model = build_model(config, config['model']).eval()
                optimizer = torch.optim.AdamW(model.parameters())
                model(*self.inputs)['hi_raw'].sum().backward()
                optimizer.step()
                expected = model(*self.inputs)['hi_raw'].detach()
                save_checkpoint(self.path, model, optimizer, config, 3, .125)
                raw, _, saved, _, _ = self.read()
                self.assertEqual(raw, config)
                self.assertEqual(saved['model_config'], config['model'])
                self.assertEqual(saved['run_metadata'], config['run_metadata'])
                self.assertEqual(saved['model_type'], 'kgld')
                self.assertEqual(saved['processed_data'], 'prepared.h5')
                self.assertIsNone(saved['seed'])
                self.assertEqual(saved['selection'], 'minimum_validation_reconstruction')
                self.assertTrue(saved['decoder_use_W_summary'])
                # Construct the historical payload directly from the trained instance.
                legacy = dict(model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                              model_config=config['model'], best_val_recon=.125, epoch=3)
                alias = dict(config, model_type='oc_ivae')
                for payload in (saved, legacy, dict(legacy, config=alias),
                                dict(legacy, config=alias, model_type='oc_ivae')):
                    torch.save(payload, self.path)
                    raw, flat, cp, _, _ = self.read()
                    self.assertEqual(get_method_name(raw), name)
                    restored = load_evaluation_model(raw, flat, cp, [(self.x[0],)]).eval()
                    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
                    torch.testing.assert_close(restored(*self.inputs)['hi_raw'], expected, rtol=0, atol=0)
                    resumed = torch.optim.AdamW(restored.parameters())
                    result = load_checkpoint(self.path, restored, resumed, 'cpu')
                    self.assertEqual(result, dict(epoch=3, best_val_recon=.125))
                    torch.testing.assert_close(resumed.state_dict(), optimizer.state_dict(), rtol=0, atol=0)

    def test_structure_preprocessing_and_decoder_guards(self):
        config = self.config
        model = build_model(config, config['model'])
        save_checkpoint(self.path, model, torch.optim.AdamW(model.parameters()), config, 1, .5)
        for section, change in [('model', dict(c_hidden=8)), ('data', dict(val_split=.3))]:
            save_config(self.root, {**config, section: dict(config[section], **change)})
            with self.assertRaisesRegex(ValueError, 'external'):
                self.read()
        save_config(self.root, config)
        raw, flat, cp, _, _ = self.read()
        cp['decoder_use_W_summary'] = False
        with self.assertRaisesRegex(ValueError, 'decoder_use_W_summary'):
            load_evaluation_model(raw, flat, cp, [(self.x[0],)])

    def test_migrated_stages_and_residual_state(self):
        # Serialization is independent of network architecture.
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters())
        for kind, stage in [('ocald', 'representation'), ('ocald', 'hi'), ('ocald', 'joint'),
                            ('proposal_cnn', 'proposal_cnn_c'), ('residual', 'residual')]:
            with self.subTest(stage=stage):
                config = dict(self.config, model_type=kind, training=dict(seed=17),
                              run_metadata=dict(seed=17, processed_data='cache.h5'))
                save_config(self.root, config)
                state = None
                if kind == 'residual':
                    state = dict(direction=-1, components=torch.eye(2), mean=torch.zeros(2),
                                 input_mode='short_window', stride=4, fit_keys=[[1, 2]])
                save_experiment_checkpoint(self.path, model, optimizer, config, stage, 5,
                                           residual_state=state)
                cp = torch.load(self.path, map_location='cpu', weights_only=False)
                self.assertEqual(cp['config'], config)
                self.assertEqual(cp['stage'], stage)
                self.assertEqual(cp['seed'], 17)
                self.assertEqual(cp['selection'], 'last_epoch')
                self.assertEqual(cp['epoch'], 5)
                if state is not None:
                    self.assertEqual(cp['residual_state'].keys(), state.keys())
                    for key, expected in state.items():
                        actual = cp['residual_state'][key]
                        if isinstance(expected, torch.Tensor):
                            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                        else:
                            self.assertEqual(actual, expected)
                if stage == 'representation':
                    with self.assertRaisesRegex(ValueError, 'no trained HIHead'):
                        self.read()
                else:
                    self.assertEqual(self.read()[0], config)
