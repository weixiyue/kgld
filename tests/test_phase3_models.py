"""Numerical and entry-point checks for DS03 H-CDE and UIHAE."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import h5py
import numpy as np
import pandas as pd
import torch
import yaml

from dataset import ShortWindowDataset, WithinUnitPairBatches, flight_trajectories, window_end_times
from evaluate import load_evaluation_model, predict_cycles, read_evaluation_checkpoint, run_evaluation
from experiments.baselines.train_hcde import run as train_hcde
from experiments.baselines.train_uihae import run as train_uihae
from experiments.probe.evaluate_linear_probe import run as run_probe
from models.hcde import HCDE, hermite_step
from models.uihae import GatedFusion, within_unit_correlation

ROOT = Path(__file__).resolve().parents[1]


class Phase3Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_cde_hermite_step_and_time_causality(self):
        # Integrating a constant matrix against any cubic path gives F times its increment.
        state = torch.tensor([[1., 2.]], dtype=torch.float64)
        delta = torch.tensor([[1., -2.]], dtype=torch.float64)
        matrix = torch.tensor([[2., 1.], [-1., 3.]], dtype=torch.float64)
        actual = hermite_step(lambda _, slope: slope @ matrix.T, state, delta, -2 * delta)
        torch.testing.assert_close(actual, state + delta @ matrix.T, rtol=0, atol=1e-14)

        torch.manual_seed(23)
        settings = dict(hidden_dim=12, slow_dim=3, fast_dim=4, path_dim=5, fast_length=5,
                        condition_dim=4, in_features=2, cycle_scale=100., gamma=10.)
        model = HCDE(settings).double()
        data = SimpleNamespace(
            samples=[(2, 1), (1, 2), (1, 1), (2, 2), (1, 3)],
            x=torch.randn(5, 9, 2, dtype=torch.float64),
            W_seq=torch.randn(5, 9, 4, dtype=torch.float64),
            mask=torch.ones(5, 9, dtype=torch.bool),
        )
        data.mask[:, [0, 3]] = False

        def pack(indices):
            unit = FlightTensors(samples=[data.samples[i] for i in indices], x=data.x[indices],
                                   W_seq=data.W_seq[indices], mask=data.mask[indices])
            return flight_trajectories(unit, model.fast_length)

        keys, *packed = pack(list(range(5)))
        self.assertEqual(keys, [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2)])
        forecast, slow, fast = model(*packed)
        data.x[~data.mask] = torch.nan
        data.W_seq[~data.mask] = torch.nan
        _, *poisoned = pack(list(range(5)))
        for actual, expected in zip(model(*poisoned), (forecast, slow, fast), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        _, *unit_two = pack([0, 3])
        for actual, expected in zip(model(*unit_two), (forecast[3:], slow[3:], fast[3:]), strict=True):
            torch.testing.assert_close(actual, expected)
        data.x[4] += 50
        data.W_seq[4] -= 30
        _, *later = pack(list(range(5)))
        for actual, expected in zip(model(*later), (forecast, slow, fast), strict=True):
            torch.testing.assert_close(actual[[0, 1, 3, 4]], expected[[0, 1, 3, 4]])
        # Changing only the last control knot cannot change predictions made at earlier knots.
        controls = packed[-1].clone()
        controls[:, -1] += 50
        torch.testing.assert_close(model(*packed[:-1], controls)[0], forecast, rtol=0, atol=0)
        forecast.square().mean().backward()
        for parameter in model.parameters():
            self.assertTrue(parameter.grad.isfinite().all())
        self.assertGreater(float(model.slow_field.network[0].weight.grad.norm()), 0)
        reload = HCDE(settings).double()
        reload.load_state_dict(model.state_dict())
        for actual, expected in zip(reload(*packed), (forecast, slow, fast), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_uihae_gate_pearson_and_window_pairing(self):
        gate = GatedFusion(4, 2).double()
        z = torch.randn(2, dtype=torch.float64)
        w = torch.randn(2, 4, 4, dtype=torch.float64)
        with torch.no_grad():
            gate.condition_gate.weight.zero_()
            gate.health_gate.weight.zero_()
            gate.health_gate.bias.zero_()
            gate.condition_gate.bias.fill_(100)
            torch.testing.assert_close(gate(z, w), (
                gate.health_candidate(z[:, None, None]) + gate.condition_candidate(w)).tanh())
            gate.condition_gate.bias.fill_(-100)
            torch.testing.assert_close(gate(z, w), gate.condition_skip(w))

        z = torch.tensor([1., 3., 5., 8., 2., 9., 9.], dtype=torch.float64, requires_grad=True)
        time = torch.tensor([10., 12., 13., 0., 1., 2., 8.], dtype=torch.float64)
        membership = torch.tensor([1, 1, 1, 2, 2, 3, 3]) == torch.arange(1, 4)[:, None]
        loss, active, constant = within_unit_correlation(z, time, membership)
        expected = np.corrcoef(z.detach().numpy()[:3], time.numpy()[:3])[0, 1] / 3
        self.assertAlmostEqual(loss.item(), expected, places=14)
        self.assertEqual((active.item(), constant.item()), (1, 1))
        loss.backward()
        self.assertTrue(z.grad.isfinite().all())
        torch.testing.assert_close(z.grad[3:], torch.zeros(4, dtype=z.dtype))

        windows = SimpleNamespace(samples=np.array([[u, i, 0] for u, n in [(1, 5), (2, 8), (3, 3)]
                                                    for i in range(n)]))
        batches = list(WithinUnitPairBatches(windows, 6, 42))
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(16)))
        self.assertTrue(all(len(batch) <= 6 and min(np.unique(windows.samples[batch, 0],
                                                             return_counts=True)[1]) >= 2 for batch in batches))

    def test_synthetic_unlabelled_training_reload_and_window_means(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / 'raw.h5'
            rng = np.random.default_rng(6)
            split_units = {'dev': (1, 2, 3), 'test': (4, 5)}
            with h5py.File(raw, 'w') as file:
                for name, units in split_units.items():
                    a = np.array([[u, c, 1, 1] for u in units for c in range(1, 4)
                                  for _ in range(49 + 3 * c)], dtype=float)
                    file[f'A_{name}'] = a
                    file[f'X_s_{name}'] = rng.normal(size=(len(a), 14))
                    file[f'W_{name}'] = rng.normal(size=(len(a), 4))
                    file[f'Y_{name}'] = (4 - a[:, 1])[:, None]
            for model_name, train in [('hcde', train_hcde), ('uihae', train_uihae)]:
                config = yaml.safe_load((ROOT / f'config/baselines/{model_name}.yaml').read_text())
                config['data'].update(h5_path=str(raw), processed_dir=str(root / 'processed'),
                                      downsample_factor=1, cycle_hi_path=str(root / f'{model_name}_dev.h5'),
                                      test_cycle_hi_path=str(root / f'{model_name}_test.h5'))
                config['training']['batch_size'] = 12
                path = root / f'{model_name}.yaml'
                path.write_text(yaml.safe_dump(config))
                trained = train(str(path), str(root / model_name), 'cpu', smoke=True)
                for name, units in split_units.items():
                    pd.DataFrame([(u, c, 1 - c / 4) for u in units for c in range(1, 4)],
                                 columns=['unit', 'cycle', 'HI']).to_hdf(
                                     root / f'{model_name}_{name}.h5', key='df')
                snapshot = str(trained / 'config.yaml')
                if model_name == 'hcde':
                    probe = run_probe(snapshot, None, str(root / 'probe'), 'cpu', ridge=True)
                    metrics = json.loads((probe / 'probe_metrics.json').read_text())
                    self.assertEqual(metrics['representation']['test']['n_samples'], 6)
                    self.assertNotIn('hi', metrics)
                    continue
                evaluation = run_evaluation(snapshot, output_dir=str(root / 'hi'), device='cpu', save_plots=False)
                scores = pd.read_csv(evaluation / 'scores.csv')
                self.assertEqual(len(scores), 15)
                raw_config, flat, checkpoint, _, _ = read_evaluation_checkpoint(snapshot, device='cpu')
                data = ShortWindowDataset(str(raw), config=flat, split='test')
                times = window_end_times(data)
                first, second = np.flatnonzero(data.index[:, 0] == 0), np.flatnonzero(data.index[:, 0] == 1)
                self.assertEqual(times[second[0]] - times[first[0]], len(data.flights_x[0]))
                model = load_evaluation_model(raw_config, flat, checkpoint, data).eval()
                with torch.no_grad():
                    x = torch.stack([data[i][0] for i in first])
                    w = torch.stack([data[i][3] for i in first])
                    recon, z = model(x, w)
                    changed, same_z = model(x, w + 20)
                    torch.testing.assert_close(z, same_z, rtol=0, atol=0)
                    self.assertFalse(torch.equal(recon, changed))
                score = predict_cycles(model, data, batch_size=2).score.iloc[0]
                self.assertAlmostEqual(score, z.double().mean().item(), places=6)
                self.assertAlmostEqual(score, scores[scores.split.eq('test')].score.iloc[0], places=6)


class FlightTensors(SimpleNamespace):
    def __len__(self):
        return len(self.samples)
