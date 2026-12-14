"""Manifest comparison tests using temporary artifacts and a mocked evaluator."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from experiments.comparison.run_comparison import load_manifest, run_comparison
from experiments.comparison.reevaluate_runs import TABLE_COLUMNS


class Comparison(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        root = patch('experiments.comparison.run_comparison.ROOT', self.root)
        root.start()
        self.addCleanup(root.stop)
        self.config = self.root / 'config/main.yaml'
        self.config.parent.mkdir()
        self.runs = [
            dict(name='../Z|first', path='z/same'),
            dict(name='Broken', path='bad'),
            dict(name='A', path=str(self.root / 'a/same')),
        ]
        for run in self.runs:
            source = self.root / run['path']
            source.mkdir(parents=True)
            for filename in ('best.pt', 'config.yaml'):
                (source / filename).write_text('original')
        self.data = dict(experiment_name='trial', output_dir='results', runs=self.runs)
        self.save()

    def save(self):
        self.config.write_text(yaml.safe_dump(self.data))

    def test_manifest_order_and_paths(self):
        manifest = load_manifest('config/main.yaml')
        self.assertEqual(manifest['output_dir'], str(self.root / 'results'))
        self.assertEqual(manifest['runs'], [
            dict(name=r['name'], path=str(self.root / r['path'])) for r in self.runs])

    def test_invalid_manifest(self):
        for item in [dict(name='A', path='other'), dict(name='X', path='z/../a/same'),
                     dict(name='X'), dict(path='other'), dict(name=' ', path='other')]:
            with self.subTest(item=item):
                self.data['runs'] = self.runs + [item]
                self.save()
                with self.assertRaises(ValueError):
                    load_manifest(self.config)
        self.data['runs'] = self.runs
        for key in self.data:
            self.config.write_text(yaml.safe_dump({k: v for k, v in self.data.items() if k != key}))
            with self.assertRaises(ValueError):
                load_manifest(self.config)
        self.config.write_text('runs: [')
        with self.assertRaises(yaml.YAMLError):
            load_manifest(self.config)

    def test_output_guards(self):
        (self.root / 'alias').symlink_to(self.root / 'bad')
        with self.assertRaises(FileExistsError):
            run_comparison(self.config, output_dir='config')
        for path in ('bad/out', 'alias/out'):
            with self.assertRaises(ValueError):
                run_comparison(self.config, output_dir=path)
        self.assertFalse((self.root / 'bad/out').exists())

    def test_dry_run_and_skips(self):
        (self.root / 'z/same/best.pt').unlink()
        (self.root / 'bad/config.yaml').unlink()
        before = set(self.root.rglob('*'))
        with patch('experiments.comparison.reevaluate_runs.run_evaluation') as evaluate, patch('torch.load') as load:
            summary = run_comparison(self.config, dry_run=True)
            evaluate.assert_not_called()
            load.assert_not_called()
            self.assertEqual(before, set(self.root.rglob('*')))
            self.assertEqual(summary['counts']['pending'], 1)
            evaluate.side_effect = self.fake_evaluate
            summary = run_comparison(self.config)
            evaluate.assert_called_once()
        self.assertEqual(summary['counts']['skipped'], 2)
        self.assertIn('best.pt', summary['runs'][0]['reason'])
        self.assertIn('config.yaml', summary['runs'][1]['reason'])

    @staticmethod
    def fake_evaluate(*, config_path, checkpoint_path, output_dir, device):
        if Path(config_path).parent.name == 'bad':
            raise ValueError('bad weights')
        dest = Path(output_dir)
        dest.mkdir(parents=True)
        metadata = dict(protocol_version='v1', checkpoint=dict(sha256='abc', epoch=8))
        metrics = dict(metadata=metadata, dev=dict(mae=99), test=dict(mae=0.1234567890123))
        (dest / 'metrics.json').write_text(json.dumps(metrics))
        return dest

    def test_exports_and_failure_isolation(self):
        output = self.root / 'override'
        with patch('experiments.comparison.reevaluate_runs.run_evaluation', side_effect=self.fake_evaluate) as evaluate:
            summary = run_comparison(self.config, output_dir=output)
        self.assertEqual([call.kwargs['checkpoint_path'] for call in evaluate.call_args_list],
                         [str(self.root / r['path'] / 'best.pt') for r in self.runs])
        self.assertEqual(summary, json.loads((output / 'summary.json').read_text()))
        self.assertEqual(summary['counts'], dict(success=2, failed=1, skipped=0, pending=0))
        first, failed, last = summary['runs']
        self.assertIn('bad weights', failed['traceback'])
        self.assertEqual(first['checkpoint_metadata'], dict(sha256='abc', epoch=8))
        self.assertEqual(first['protocol_version'], 'v1')
        self.assertNotEqual(first['output'], last['output'])
        for record in (first, last):
            dest = Path(record['output'])
            self.assertEqual(dest.parent, output / 'evaluations')
            self.assertTrue((dest / 'metrics.json').is_file())
        snapshot = yaml.safe_load((output / 'manifest.yaml').read_text())
        self.assertEqual(snapshot, dict(load_manifest(self.config), output_dir=str(output)))
        with (output / 'main_results.csv').open(newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            self.assertEqual(reader.fieldnames, TABLE_COLUMNS)
            rows = list(reader)
        self.assertEqual([r['方法'] for r in rows], ['../Z|first', 'A'])
        self.assertEqual([r['运行名称'] for r in rows], ['z/same', 'a/same'])
        self.assertEqual(float(rows[0]['MAE↓']), 0.1234567890123)
        markdown = (output / 'main_results.md').read_text()
        self.assertIn(r'../Z\|first', markdown)
        self.assertIn('0.123457', markdown)
        self.assertNotIn('Broken', markdown)
        for run in self.runs:
            source = self.root / run['path']
            self.assertEqual(sorted(p.read_text() for p in source.iterdir()), ['original'] * 2)


if __name__ == '__main__':
    unittest.main()
