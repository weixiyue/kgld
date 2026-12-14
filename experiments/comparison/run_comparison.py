"""Compare only the saved training runs listed in an ordered YAML manifest."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

import yaml

from experiments.comparison.reevaluate_runs import evaluate_records

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = 'config/comparison/main.yaml'


def required_text(mapping: dict, key: str) -> str:
    if not isinstance(mapping, dict) or not isinstance(mapping.get(key), str) or not mapping[key].strip():
        raise ValueError(f'expected a nonempty string for {key}')
    return mapping[key].strip()


def load_manifest(config_path: str | Path, output_dir: str | Path | None = None) -> dict:
    """Validate the manifest and resolve all paths against the project root."""
    config = yaml.safe_load((ROOT / config_path).read_text(encoding='utf-8'))
    experiment = required_text(config, 'experiment_name')
    target = required_text(config, 'output_dir')
    if output_dir is not None:
        target = required_text({'output_dir': str(output_dir)}, 'output_dir')
    path = ROOT / target
    output = path.resolve()
    if path.is_symlink() or output.exists():
        raise FileExistsError(f'output directory already exists: {path}')
    for parent in output.parents:
        if parent.exists() and not parent.is_dir():
            raise NotADirectoryError(parent)

    if not isinstance(config.get('runs'), list) or not config['runs']:
        raise ValueError('runs must be a nonempty list')
    runs = []
    names, sources = set(), set()
    for item in config['runs']:
        name = required_text(item, 'name')
        source = (ROOT / required_text(item, 'path')).resolve()
        if name in names:
            raise ValueError(f'duplicate name: {name}')
        if source in sources:
            raise ValueError(f'duplicate source: {source}')
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError(f'output and source must be separate: {source}')
        names.add(name)
        sources.add(source)
        runs.append(dict(name=name, path=str(source)))
    return dict(experiment_name=experiment, runs=runs, output_dir=str(output))


def comparison_records(manifest: dict) -> list[dict]:
    """Check artifacts and allocate distinct, single-component evaluation paths."""
    records = []
    used = set()
    for item in manifest['runs']:
        source = Path(item['path'])
        base = re.sub(r'[^A-Za-z0-9_.-]+', '_', source.name).strip('.')[:200] or 'run'
        directory = base
        suffix = 2
        while directory.casefold() in used:
            directory = f'{base}_{suffix}'
            suffix += 1
        used.add(directory.casefold())
        missing = [f for f in ('config.yaml', 'best.pt') if not (source / f).is_file()]
        records.append(dict(
            method=item['name'], source=str(source), checkpoint=str(source / 'best.pt'),
            run=directory, run_label=str(source.relative_to(ROOT) if source.is_relative_to(ROOT) else source),
            output=str(Path(manifest['output_dir']) / 'evaluations' / directory),
            status='skipped' if missing else 'pending',
            reason='missing ' + ', '.join(missing) if missing else None,
        ))
    return records


def run_comparison(config_path: str | Path = DEFAULT_CONFIG, device: str = 'cpu', *,
                   dry_run: bool = False, output_dir: str | Path | None = None) -> dict:
    config_path = (ROOT / config_path).resolve()
    manifest = load_manifest(config_path, output_dir)
    output = Path(manifest['output_dir'])
    records = comparison_records(manifest)
    print(f'Output: {output}', flush=True)
    summary = evaluate_records(
        records, output, device, dry_run=dry_run,
        experiment_name=manifest['experiment_name'], source_config=str(config_path),
    )
    if not dry_run:
        (output / 'manifest.yaml').write_text(
            yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding='utf-8')
    if summary['counts']['failed'] or summary['counts']['skipped']:
        print('Warning: incomplete results due to failed or skipped runs.')
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--output-dir')
    args = parser.parse_args()
    run_comparison(args.config, args.device, dry_run=args.dry_run, output_dir=args.output_dir)


if __name__ == '__main__':
    main()
