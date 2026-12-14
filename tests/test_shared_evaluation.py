"""Flight alignment, calibration, artifact protection and W-summary pairing."""
import csv
import hashlib
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch
import yaml

import evaluate
from experiments.ablation import run_knowledge_ablation as knowledge
from experiments.ablation import run_w_summary_ablation as pair
from utils.metrics import evaluate_all


class SharedEvaluation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_alignment_dev_calibration_and_export(self):
        datasets, expected, config = [], {}, {}
        for split, unit, scores in [('dev', 1, [6., 5., 4., 2.]), ('test', 2, [8., 6., 4., 0.])]:
            frame = pd.DataFrame(dict(unit=unit, cycle=[1, 2, 3, 4], score=scores,
                                      rul=[3., 2., 1., 0.], hi_gt=[1., .75, .5, .25]))
            path = self.root / f'{split}.h5'
            config['cycle_hi_path' if split == 'dev' else 'test_cycle_hi_path'] = str(path)
            frame[['unit', 'cycle', 'hi_gt']].rename(columns={'hi_gt': 'HI'}).iloc[::-1].to_hdf(path, key='df')
            datasets.append((split, SimpleNamespace(rul=frame[['unit', 'cycle', 'rul']].iloc[[1, 3, 0, 2]])))
            expected[split] = frame.assign(hi=(frame.score - 2) / 4, split=split)
        predictions = [f[['unit', 'cycle', 'score']].iloc[::-1] for f in expected.values()]
        with patch.object(evaluate, 'predict_cycles', side_effect=predictions):
            dev, test, scaling, metrics, references = evaluate.evaluate_splits(
                torch.nn.Identity(), datasets, config, 'unused', 'cpu', 2)
        scaler = MinMaxScaler().fit(np.array([[6.], [5.], [4.], [2.]]))
        for key in ('data_min_', 'data_max_', 'data_range_', 'scale_', 'min_'):
            self.assertEqual(scaling[key], getattr(scaler, key).tolist())
        self.assertEqual(scaling['fit_keys'], [[1, i] for i in range(1, 5)])
        self.assertEqual(scaling['n_samples_seen_'], 4)
        self.assertEqual(test.hi.tolist(), [1.5, 1., .5, -.5])
        for split, frame in [('dev', dev), ('test', test)]:
            pd.testing.assert_frame_equal(frame, expected[split], check_exact=True)
            self.assertEqual(metrics[split], evaluate_all(expected[split], random_state=42))
            self.assertEqual(references[split]['path'], str(self.root / f'{split}.h5'))
        metadata = dict(scaling=scaling, reference_HI=references)
        evaluate.write_evaluation_results(self.root, dev, test, metadata, metrics, save_plots=False)
        self.assertFalse(list(self.root.glob('*.png')))
        columns = ['split', 'unit', 'cycle', 'score', 'hi', 'hi_gt', 'rul']
        pd.testing.assert_frame_equal(pd.read_csv(self.root / 'scores.csv'),
                                      pd.concat(expected.values(), ignore_index=True)[columns], check_exact=True)
        self.assertEqual(json.loads((self.root / 'metrics.json').read_text()), dict(metadata=metadata, **metrics))

    def test_knowledge_output_and_cache_guards(self):
        path = self.root / 'best.pt'
        config = dict(data=dict(h5_path=str(path)), run_metadata=dict(processed_data='original'))
        path.touch()
        with patch.object(knowledge, 'load_ablation_checkpoint', return_value=(None, config, {})), \
                patch.object(knowledge, 'NCMAPSSDataset', return_value=SimpleNamespace(processed_path='other')), \
                patch.object(evaluate, 'predict_cycles') as predict:
            with self.assertRaisesRegex(ValueError, 'preprocessing source'):
                knowledge.evaluate_ablation(path, 'cpu')
            artifact = self.root / 'scores.csv'
            artifact.write_text('previous')
            with self.assertRaises(FileExistsError):
                knowledge.evaluate_ablation(path, 'cpu')
            self.assertEqual(artifact.read_text(), 'previous')
            predict.assert_not_called()

    def test_one_epoch_pair_and_audit(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        if torch.cuda.is_available():
            self.addCleanup(torch.cuda.set_rng_state_all, torch.cuda.get_rng_state_all())
        self.addCleanup(torch.set_deterministic_debug_mode, torch.get_deterministic_debug_mode())
        for key in ('benchmark', 'deterministic'):
            self.addCleanup(setattr, torch.backends.cudnn, key, getattr(torch.backends.cudnn, key))
        config = yaml.safe_load(knowledge.BASE_CONFIG.read_text())
        config['model'].update(c_hidden=4, n_backbone_layers=1, n_decoder_layers=1)
        config['training']['total_epochs'] = 1
        raw = self.root / 'synthetic.h5'
        config['data'].update(h5_path=str(raw), processed_dir=str(self.root / 'cache'), downsample_factor=2,
                              cycle_hi_path=str(self.root / 'cycle_dev.h5'),
                              test_cycle_hi_path=str(self.root / 'cycle_test.h5'))
        rng = np.random.default_rng(71)
        with h5py.File(raw, 'w') as source:
            for split, units in [('dev', range(1, 7)), ('test', range(7, 9))]:
                a = np.asarray([[u, c, u % 3 + 1, 1] for u in units for c in range(1, 9)
                                for _ in range(19 + c)], dtype=float)
                source[f'A_{split}'] = a
                source[f'X_s_{split}'] = rng.normal(size=(len(a), 14))
                source[f'W_{split}'] = rng.normal(size=(len(a), 4))
                source[f'Y_{split}'] = (9 - a[:, 1])[:, None]
                pd.DataFrame([dict(unit=u, cycle=c, HI=1 - c / 9) for u in units
                              for c in range(1, 9)]).to_hdf(self.root / f'cycle_{split}.h5', key='df')
        history = self.root / 'config/history'
        history.mkdir(parents=True)
        (history / 'exp_tuning_mono_weight.yaml').write_text(yaml.safe_dump(config))
        config['experiment'] = dict(seed=42, paired_w_summary_ablation=True)
        for switch, prefix in [(True, ''), (False, 'no_')]:
            config['model']['decoder_use_W_summary'] = switch
            (history / f'exp_tuning_mono_weight_{prefix}w_summary_seed42.yaml').write_text(yaml.safe_dump(config))
        output = self.root / 'pair'
        with patch.object(pair, 'PROJECT_ROOT', self.root):
            pair.run_pair(output, 'cpu')
        audits, results = [], {}
        for role in ('true', 'false'):
            run = output / role
            self.assertFalse(list(run.glob('hi_curves_*.png')))
            meta = yaml.safe_load((run / 'config.yaml').read_text())['run_metadata']
            self.assertEqual(meta['paired_audit']['common_epochs_compared'], 1)
            self.assertTrue(meta['paired_audit']['batch_rng_and_lr_sequences_identical'])
            with (run / 'history.csv').open() as file:
                row, = csv.DictReader(file)
            audits.append([meta['initial_state_sha256'], meta['rng_at_training_start'],
                           row['batch_sha256'], row['rng_before_training'], row['rng_after_training'],
                           row['rng_after_validation'], row['lr']])
            results[role] = json.loads((run / 'metrics.json').read_text())
            saved = results[role]['metadata']
            self.assertEqual(saved['decoder_use_W_summary'], role == 'true')
            self.assertEqual(saved['training_run_metadata']['seed'], 42)
            self.assertEqual(saved['checkpoint']['sha256'], hashlib.sha256((run / 'best.pt').read_bytes()).hexdigest())
            self.assertEqual(saved['n_cycles'], {'dev': 48, 'test': 16})
            with self.assertRaises(FileExistsError):
                evaluate.run_evaluation(str(run / 'config.yaml'), str(run / 'best.pt'), str(run), 'cpu')
        self.assertEqual(audits[0], audits[1])
        with (output / 'comparison.csv').open() as file:
            reader = csv.DictReader(file)
            self.assertEqual(reader.fieldnames, ['split', 'metric', 'true', 'false', 'false_minus_true'])
            rows = list(reader)
        self.assertEqual(len(rows), 14)
        for row in rows:
            on, off = [results[role][row['split']][row['metric']] for role in ('true', 'false')]
            self.assertEqual([float(row[k]) for k in ('true', 'false', 'false_minus_true')], [on, off, off-on])
