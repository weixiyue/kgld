"""Package entry points and configuration paths used by current experiments."""
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import yaml

from experiments.ablation import run_knowledge_ablation, run_loss_ablation, run_w_summary_ablation
from experiments.comparison import run_comparison
from utils.experiment import load_training_config


ROOT = Path(__file__).resolve().parents[1]


class ProjectStructure(unittest.TestCase):
    def test_entry_points_import_and_help(self):
        modules = ['train', 'evaluate', 'utils.preprocess']
        for path in sorted((ROOT / 'experiments').glob('*/*.py')):
            if path.name.startswith(('train_', 'run_', 'evaluate_', 'visualize_', 'plot_', 'reevaluate_')):
                modules.append('.'.join(path.relative_to(ROOT).with_suffix('').parts))
        for name in modules:
            with self.subTest(module=name):
                entry = import_module(name)
                output = StringIO()
                with patch.object(sys, 'argv', [name, '--help']), redirect_stdout(output), \
                        self.assertRaises(SystemExit) as exit_status:
                    entry.main()
                self.assertEqual(exit_status.exception.code, 0)
                self.assertIn('--help', output.getvalue())

    def test_ablation_and_comparison_roots(self):
        baseline = ROOT / 'config/kgld.yaml'
        for module in (run_knowledge_ablation, run_loss_ablation):
            self.assertEqual(module.BASE_CONFIG, baseline)
        self.assertEqual(load_training_config(baseline)['model_type'], 'kgld')
        self.assertEqual(run_w_summary_ablation.PROJECT_ROOT, ROOT)
        history = run_w_summary_ablation.PROJECT_ROOT / 'config/history'
        reference = load_training_config(history / 'exp_tuning_mono_weight.yaml')
        reference['experiment'] = dict(seed=42, paired_w_summary_ablation=True)
        for prefix, enabled in [('', True), ('no_', False)]:
            reference['model']['decoder_use_W_summary'] = enabled
            actual = load_training_config(history / f'exp_tuning_mono_weight_{prefix}w_summary_seed42.yaml')
            self.assertEqual(actual, reference)
        self.assertEqual(run_comparison.ROOT, ROOT)
        manifest = yaml.safe_load((ROOT / run_comparison.DEFAULT_CONFIG).read_text())
        self.assertTrue(manifest['runs'])

    def test_baseline_training_configs(self):
        folder = ROOT / 'config/baselines'
        for name, model_type in [('proposal_cnn_c', 'proposal_cnn'),
                                 ('residual_a_short_window', 'residual'),
                                 ('residual_b_short_window', 'residual')]:
            with self.subTest(name=name):
                config = load_training_config(folder / f'{name}.yaml')
                self.assertEqual(config['model_type'], model_type)
