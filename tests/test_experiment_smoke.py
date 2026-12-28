"""CPU-only end-to-end smokes; all fixtures and generated weights auto-clean."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
import pandas as pd
import torch
import yaml

from dataset import NCMAPSSDataset
from evaluate import predict_cycles, run_evaluation
from models import build_model
from utils.linear_probe import extract_representations
from utils.metrics import evaluate_all

ROOT = Path(__file__).resolve().parents[1]


class ExperimentSmoke(unittest.TestCase):
    def test_all_new_entries_and_full_dev_evaluation(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(prefix='oc_ivae_migration_smoke_') as directory:
            root = Path(directory)
            rng = np.random.default_rng(25)
            raw = root / 'synthetic.h5'
            with h5py.File(raw, 'w') as source:
                for split, units in [('dev', range(1, 7)), ('test', range(7, 9))]:
                    a = np.asarray([[u, c, u % 3 + 1, 1] for u in units for c in range(1, 25)
                                    for _ in range(9 + c)], dtype=float)
                    x = rng.normal(size=(len(a), 14))
                    x[:, 0] = 2  # dead sensor follows shared preprocessing
                    source[f'A_{split}'] = a
                    source[f'X_s_{split}'] = x
                    source[f'W_{split}'] = rng.normal(size=(len(a), 4))
                    source[f'Y_{split}'] = (25 - a[:, 1])[:, None]
                    pd.DataFrame([dict(unit=u, cycle=c, HI=1 - c / 25) for u in units
                                  for c in range(1, 25)]).to_hdf(root / f'cycle_{split}.h5', key='df')
            reference = None
            for name in ('ocald_original', 'ocald_joint', 'ocald_joint_decoder_w', 'proposal_cnn_c', 'residual_a', 'residual_b'):
                with self.subTest(name=name):
                    config = yaml.safe_load((ROOT / ('config/baselines/proposal_cnn_c.yaml' if name == 'proposal_cnn_c' else f'config/history/{name}.yaml')).read_text())
                    config['data'].update(h5_path=str(raw), downsample_factor=2,
                        cycle_hi_path=str(root / 'cycle_dev.h5'), test_cycle_hi_path=str(root / 'cycle_test.h5'),
                        processed_dir=str(root / 'processed'))
                    if name.startswith('residual_'):
                        config['training']['batch_size'] = 7
                    source = root / f'{name}.yaml'
                    source.write_text(yaml.safe_dump(config))
                    output = root / name
                    entry = 'experiments.baselines.train_proposal_cnn' if name == 'proposal_cnn_c' else 'experiments.baselines.train_ocald'
                    if name.startswith('residual_'):
                        entry = 'experiments.baselines.train_residual'
                    command = [sys.executable, '-m', entry, '--config', str(source), '--run-dir', str(output),
                               '--device', 'cpu', '--threads', '2', '--smoke']
                    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                        env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    saved = yaml.safe_load((output / 'config.yaml').read_text())
                    cp = torch.load(output / 'best.pt', map_location='cpu', weights_only=False)
                    self.assertEqual(cp['config'], saved)
                    self.assertEqual(cp['selection'], 'last_epoch')
                    self.assertEqual(cp['seed'], 42)
                    self.assertEqual(cp['epoch'], 1)
                    train = NCMAPSSDataset(str(raw), None, saved['data'])
                    val = NCMAPSSDataset(str(raw), None, saved['data'], split='val')
                    dev = NCMAPSSDataset(str(raw), None, saved['data'], val_fraction=0)
                    keys = (str(train.processed_path), train.samples, val.samples, dev.samples)
                    if reference is None: reference = keys
                    self.assertEqual(reference, keys)
                    metrics = json.loads((output / 'metrics.json').read_text())
                    self.assertEqual(metrics['metadata']['n_cycles'], dict(dev=144, test=48))
                    self.assertEqual(metrics['metadata']['scaling']['n_samples_seen_'], 144)
                    self.assertEqual(metrics['metadata']['original_unit_split']['train'], saved['run_metadata']['train_units'])
                    frame = pd.read_csv(output / 'scores.csv', float_precision='round_trip')
                    model = build_model(saved, saved['model']).eval()
                    model.load_state_dict(cp['model_state_dict'])
                    pred = predict_cycles(model, dev, batch_size=saved['evaluation']['batch_size'],
                                          residual_state=cp.get('residual_state'))
                    np.testing.assert_array_equal(pred.score, frame[frame.split == 'dev'].score)
                    for split in ('dev', 'test'):
                        recomputed = evaluate_all(frame[frame.split == split], random_state=42)
                        for key in ('mae', 'rmse', 'mape', 'monotonicity', 'trendability', 'fc', 'mi'):
                            self.assertEqual(recomputed[key], metrics[split][key])
                        self.assertTrue((output / f'hi_curves_{split}.png').is_file())
                    history = pd.read_csv(output / 'history.csv')
                    self.assertTrue((history.optimizer_steps == 1).all())
                    self.assertTrue((history.seconds > 0).all())
                    if name.startswith('residual_'):
                        state = cp['residual_state']
                        self.assertEqual(state['fit_keys'], [list(k) for k in dev.samples])
                        self.assertEqual(state['n_samples_seen'], 144)
                        self.assertEqual(state['fit_split'], 'dev')
                        eligible = [list(k) for k in train.samples if k[1] <= 20]
                        self.assertEqual(saved['run_metadata']['eligible_training_keys'], eligible)
                        drawn = saved['run_metadata']['last_epoch_training_keys']
                        self.assertEqual(len(drawn), 7)
                        self.assertTrue(all(k in eligible for k in drawn))
                        self.assertTrue(set(u for u, _ in drawn).isdisjoint(u for u, _ in val.samples))
                        self.assertEqual(history.samples_drawn.iloc[0], 7)
                        self.assertNotIn('kl_i', history)
                        self.assertNotIn('hsic', history)
                        # Independent evaluation reloads saved PCA, never fits on test.
                        from unittest.mock import patch
                        with patch('models.residual.PCA.fit', side_effect=AssertionError('unexpected refit')):
                            again = run_evaluation(str(output / 'config.yaml'), str(output / 'best.pt'),
                                                   str(root / f'{name}_reeval'), 'cpu', save_plots=False)
                        self.assertEqual((again / 'scores.csv').read_bytes(), (output / 'scores.csv').read_bytes())
                    if name == 'proposal_cnn_c':
                        self.assertNotIn('kl_i', history)
                        self.assertNotIn('hsic', history)
                    if name == 'ocald_original':
                        rep = torch.load(output / 'representation.pt', map_location='cpu', weights_only=False)
                        for key, value in rep['model_state_dict'].items():
                            if not key.startswith('hi_head.'):
                                torch.testing.assert_close(value, cp['model_state_dict'][key], rtol=0, atol=0)
                        self.assertTrue(any(not torch.equal(value, cp['model_state_dict'][key])
                            for key, value in rep['model_state_dict'].items() if key.startswith('hi_head.')))
                    # External model or preprocessing modifications must fail before inference.
                    for section, key, value in [('model', 'in_features', 13), ('data', 'downsample_factor', 3)]:
                        altered = copy.deepcopy(saved)
                        altered[section][key] = value
                        bad = root / 'bad.yaml'
                        bad.write_text(yaml.safe_dump(altered))
                        with self.assertRaises(ValueError):
                            run_evaluation(str(bad), str(output / 'best.pt'), str(root / 'invalid'), 'cpu')
                    with self.assertRaises(FileExistsError):
                        run_evaluation(str(output / 'config.yaml'), str(output / 'best.pt'), str(output), 'cpu')

            config = yaml.safe_load((ROOT / 'config/baselines/contrastive_hi.yaml').read_text())
            config['data'].update(h5_path=str(raw), downsample_factor=2, processed_dir=str(root / 'processed'),
                cycle_hi_path=str(root / 'absent_dev.h5'), test_cycle_hi_path=str(root / 'absent_test.h5'))
            source = root / 'contrastive.yaml'
            source.write_text(yaml.safe_dump(config))
            output = root / 'contrastive_train'
            result = subprocess.run([sys.executable, '-m', 'experiments.baselines.train_contrastive_hi',
                                     '--config', str(source), '--run-dir', str(output), '--smoke', '--device', 'cpu'],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            cp = torch.load(output / 'best.pt', map_location='cpu', weights_only=False)
            train = NCMAPSSDataset(str(raw), config=config['data'])
            self.assertEqual(cp['config'], yaml.safe_load((output / 'config.yaml').read_text()))
            self.assertEqual((cp['epoch'], cp['selection'], cp['seed']), (1, 'last_epoch', 42))
            self.assertEqual(cp['run_metadata']['healthy_reference_keys'],
                             [list(key) for key in train.samples if key[1] <= 5])
            self.assertEqual(cp['run_metadata']['n_train'], 96)
            for split in ('dev', 'test'):
                (root / f'absent_{split}.h5').write_bytes((root / f'cycle_{split}.h5').read_bytes())
            from unittest.mock import patch
            with patch('models.contrastive_hi.OneClassSVM.fit', side_effect=AssertionError('unexpected refit')):
                evaluated = run_evaluation(str(output / 'config.yaml'), str(output / 'best.pt'),
                                           str(root / 'contrastive_eval'), 'cpu', save_plots=False)
            scores = pd.read_csv(evaluated / 'scores.csv', float_precision='round_trip')
            self.assertEqual(scores.groupby('split').size().to_dict(), {'dev': 144, 'test': 48})
            self.assertFalse(scores.duplicated(['unit', 'cycle']).any())
            self.assertTrue(np.isfinite(scores[['score', 'hi', 'hi_gt']]).all().all())
            model = build_model(cp['config'], cp['config']['model'])
            model.load_state_dict(cp['model_state_dict'])
            test = NCMAPSSDataset(str(raw), config=config['data'], split='test')
            np.testing.assert_array_equal(predict_cycles(model, test).score, scores.loc[scores.split.eq('test'), 'score'])

            config = yaml.safe_load((ROOT / 'config/baselines/frame_projections.yaml').read_text())
            config['data'].update(h5_path=str(raw), downsample_factor=2, processed_dir=str(root / 'processed'),
                cycle_hi_path=str(root / 'cycle_dev.h5'), test_cycle_hi_path=str(root / 'cycle_test.h5'))
            config['training']['batch_size'] = 8
            config['model'].update(resample_length=16, embedding_dim=8, encoder_width=4)
            source = root / 'frame_projections.yaml'
            source.write_text(yaml.safe_dump(config))
            output, probe = root / 'frame_train', root / 'frame_probe'
            for args in [
                ['experiments.baselines.train_frame_projections', '--config', str(source),
                 '--run-dir', str(output), '--smoke'],
                ['experiments.probe.evaluate_linear_probe', '--config', str(output / 'config.yaml'),
                 '--checkpoint', str(output / 'best.pt'), '--output-dir', str(probe)],
            ]:
                result = subprocess.run([sys.executable, '-m', *args, '--device', 'cpu'],
                                        cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            cp = torch.load(output / 'best.pt', map_location='cpu', weights_only=False)
            self.assertEqual((cp['epoch'], cp['stage'], cp['seed'], cp['selection']), (2, 'mapper', 42, 'last_epoch'))
            history = pd.read_csv(output / 'history.csv')
            self.assertEqual(history.optimizer_steps.tolist(), [1, 1])
            self.assertEqual(history.stage.tolist(), ['pretrain', 'mapper'])
            metrics = json.loads((probe / 'probe_metrics.json').read_text())
            self.assertEqual(set(metrics), {'metadata', 'representation'})
            predictions = pd.read_csv(probe / 'probe_predictions.csv')
            self.assertEqual(set(predictions), {'split', 'probe_split', 'unit', 'cycle',
                                                'hi_gt', 'predicted_hi_representation'})
            self.assertEqual(predictions.probe_split.value_counts().to_dict(), {'fit': 96, 'val': 48, 'test': 48})
            features = pd.read_csv(probe / 'probe_features.csv', float_precision='round_trip')
            columns = [c for c in features if c.startswith('representation_')]
            self.assertEqual(len(columns), 24)
            params = json.loads((probe / 'probe_parameters.json').read_text())['representation']
            np.testing.assert_allclose(params['scaler_mean'], features.loc[features.probe_split == 'fit', columns].mean())
            model = build_model(config, config['model'])
            model.load_state_dict(cp['model_state_dict'])
            for split in ('train', 'test'):
                dataset = NCMAPSSDataset(str(raw), None, config['data'], split=split, val_fraction=0)
                reloaded = extract_representations(model, dataset, 'cpu', config['evaluation']['batch_size'])
                expected = features[features.split == ('dev' if split == 'train' else 'test')]
                np.testing.assert_array_equal(reloaded[['unit', 'cycle']], expected[['unit', 'cycle']])
                np.testing.assert_array_equal(reloaded[columns], expected[columns])
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, cp['model_state_dict'][name], rtol=0, atol=0)
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
