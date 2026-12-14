"""Draw test metrics in manifest order without evaluating any model."""
import argparse
from pathlib import Path
import warnings

import yaml

from .artifacts import read_json
from .style import DPI, output_arguments
from .tables import draw_table, read_table, table_arguments


def run(input_dir, output_dir, metrics=None, dpi=DPI, overwrite=False):
    folder = Path(input_dir)
    files = [folder / 'main_results.csv']
    frame = read_table(files[0], ('方法', '模型', 'method', 'model'))
    manifest, summary = folder / 'manifest.yaml', folder / 'summary.json'
    incomplete = False
    hashes = {}
    sources = {}
    if manifest.is_file():
        files.append(manifest)
        runs = yaml.safe_load(manifest.read_text(encoding='utf-8'))['runs']
        order = [r['name'] for r in runs]
        if len(set(order)) != len(order) or set(frame.index) - set(order):
            raise ValueError('method names inconsistent with manifest')
        incomplete = len(order) != len(frame)
        frame = frame.loc[[m for m in order if m in frame.index]]
        sources = {r['name']: r['path'] for r in runs if 'path' in r}
    if summary.is_file():
        files.append(summary)
        report = read_json(summary)
        counts = report.get('counts', report)
        incomplete |= bool(counts.get('failed') or counts.get('skipped'))
        for run in report.get('runs', []):
            if run.get('status') in ('failed', 'skipped'):
                incomplete = True
                continue
            digest = (run.get('checkpoint_metadata') or {}).get('sha256')
            if digest and run['method'] in frame.index:
                hashes[run['method']] = digest
    if incomplete:
        warnings.warn('Incomplete comparison: missing, failed or skipped runs')
    for column in ('运行名称', 'run', 'run_name'):
        if column in frame and not sources:
            sources = frame[column].dropna().to_dict()
    draw_table(frame, metrics, output_dir, 'main_comparison', sources=files, dpi=dpi,
               overwrite=overwrite, source_run=sources or str(folder.resolve()),
               checkpoint_sha256=hashes, incomplete=incomplete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', required=True)
    table_arguments(parser)
    output_arguments(parser)
    run(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
