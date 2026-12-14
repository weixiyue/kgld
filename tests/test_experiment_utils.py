"""Training bookkeeping must not consume the RNG or advance a sampler."""
import csv
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
import yaml

from dataset import NCMAPSSDataset, UnitStratifiedSampler
from models.kgld import KGLD
from train import rng_digest, seed_kgld_cli, state_digest
from utils.experiment import (append_history, create_run_dir, load_training_config,
                              resolve_run_dir, runtime_metadata, save_config)


class ExperimentUtils(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / 'example.yaml'
        self.config = dict(data=dict(val_split=.2), model=dict(in_features=14, c_hidden=4,
                           n_backbone_layers=1, n_decoder_layers=1), training={})

    def test_read_config(self):
        self.path.write_text(yaml.safe_dump(self.config))
        self.assertEqual(load_training_config(self.path), self.config)
        for invalid in [[], None, {}, dict(self.config, model=[]), dict(self.config, data=None),
                        dict(self.config, training='invalid')]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.path.write_text(yaml.safe_dump(invalid))
                load_training_config(self.path)

    def test_snapshot_and_exclusive_creation(self):
        self.assertEqual(resolve_run_dir(self.path, None), Path('runs/example'))
        output = resolve_run_dir(self.path, self.root / 'group/run')
        self.assertFalse(output.exists())
        create_run_dir(output, self.config)
        self.config['run_metadata'] = dict(seed=None, custom='kept')
        self.config['model']['window_size'] = 64
        save_config(output, self.config)
        with self.assertRaises(FileExistsError):
            resolve_run_dir(self.path, output)
        with self.assertRaises(FileExistsError):
            create_run_dir(output, self.config)
        self.assertEqual(load_training_config(output / 'config.yaml'), self.config)
        self.assertEqual(self.config['run_dir'], str(output.resolve()))

    def test_history_order_precision_and_append(self):
        for epoch in (1, 2):
            append_history(self.root, dict(epoch=epoch, loss=.1234567890123456, audit='a,b'),
                           first=epoch == 1, echo=False)
        with (self.root / 'history.csv').open(newline='') as file:
            self.assertEqual(list(csv.reader(file)), [
                ['epoch', 'loss', 'audit'], ['1', '0.1234567890123456', 'a,b'],
                ['2', '0.1234567890123456', 'a,b']])

    def test_metadata_and_unseeded_cli_leave_rng_untouched(self):
        train = SimpleNamespace(samples=[(3, 1), (1, 1), (3, 2)], processed_path=Path('train.h5'))
        val = SimpleNamespace(samples=[(2, 1)])
        sampler = UnitStratifiedSampler(train, k=2, m=1)
        before = rng_digest()
        self.config['training'].update(split_seed=42, sampler_seed=42)
        self.assertIsNone(seed_kgld_cli(self.config))
        metadata = runtime_metadata(train, val, 'cpu')
        self.assertEqual(rng_digest(), before)
        self.assertEqual(sampler.epoch_counter, 0)
        self.assertEqual(metadata['train_units'], [1, 3])
        self.assertEqual(metadata['val_units'], [2])
        self.assertEqual(metadata['processed_data'], 'train.h5')

    def test_explicit_seed_and_independent_split(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        if torch.cuda.is_available():
            self.addCleanup(torch.cuda.set_rng_state_all, torch.cuda.get_rng_state_all())
        weights, splits = [], []
        for seed in (0, 71, 0):
            self.config['experiment'] = dict(seed=seed)
            self.assertEqual(seed_kgld_cli(self.config), seed)
            weights.append(state_digest(KGLD(self.config['model']).state_dict()))
            splits.append(NCMAPSSDataset._split_units(list(range(10)), .2, 42))
        self.assertEqual(weights[0], weights[2])
        self.assertNotEqual(weights[0], weights[1])
        self.assertEqual(splits[0], splits[1])
        self.assertEqual(seed_kgld_cli(dict(training=dict(seed=7))), 7)
        with self.assertRaisesRegex(ValueError, 'disagree'):
            seed_kgld_cli(dict(training=dict(seed=7), experiment=dict(seed=8)))
        for seed in (True, '42', -1, 2**32):
            with self.assertRaises(ValueError):
                seed_kgld_cli(dict(training={}, experiment=dict(seed=seed)))
