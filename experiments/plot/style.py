"""Scoped Matplotlib settings and provenance for paper figures."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import matplotlib as mpl
from matplotlib import font_manager

SINGLE, DOUBLE = 3.5, 7.2
DPI = 300
SCATTER_SIZE = 13
COLORS = ['#0072B2', '#D55E00', '#009E73']  # Fc 1, 2, 3
CONTINUOUS = 'viridis'
REFERENCE = '#333333'
METHOD_COLORS = {
    'KGLD': '#D55E00', 'VAE': '#8064A2', 'cVAE': '#8C564B', 'OCALD': '#007C83',
    'Proposal-C': '#0072B2', 'Residual-A': '#009E73', 'Residual-B': '#CC79A7',
    'no_hsic': '#0072B2', 'no_pairwise': '#009E73', 'no_spearman': '#B46393',
    'w/o conditional prior': '#0072B2', 'w/o FiLM': '#009E73',
    'w/o conditional prior and FiLM': '#B46393',
}
PALETTE = ['#2563A2', '#A4547B', '#207762', '#7B56A1', '#996515', '#406B87']
SERIF = ['Times New Roman', 'STIXGeneral', 'Liberation Serif', 'DejaVu Serif']
CHINESE = ['Droid Sans Fallback', 'Noto Serif CJK SC', 'Noto Sans CJK SC', 'Source Han Serif SC', 'SimSun',
           'Microsoft YaHei', 'PingFang SC', 'Noto Serif CJK JP', 'Noto Sans CJK JP']


def method_color(name: str) -> str:
    base = name.split(' (')[0]
    if base in METHOD_COLORS:
        return METHOD_COLORS[base]
    return PALETTE[int(hashlib.sha256(name.encode()).hexdigest(), 16) % len(PALETTE)]


def paper_style(**overrides):
    """Use installed fonts only. Math is rendered by Matplotlib."""
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    family = next(name for name in SERIF if name in fonts)
    cjk = next((name for name in CHINESE if name in fonts), None)
    settings = {
        'font.family': [family, cjk] if cjk else [family], 'mathtext.fontset': 'stix',
        'text.usetex': False, 'font.size': 10, 'axes.labelsize': 11, 'axes.titlesize': 11,
        'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
        'axes.linewidth': .7, 'lines.linewidth': 1.5, 'axes.axisbelow': True,
        'grid.color': '#e5e5e5', 'grid.linewidth': .5, 'grid.linestyle': '-',
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'figure.constrained_layout.wspace': .04, 'figure.constrained_layout.hspace': .06,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    }
    return mpl.rc_context({**settings, **overrides})


def panel(index: int, title: str) -> str:
    label = chr(97 + index) if index < 26 else str(index + 1)
    return f'({label}) {title}'


def output_arguments(parser) -> None:
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--dpi', type=int, default=DPI)
    parser.add_argument('--overwrite', action='store_true')


def save_figure(fig, output: Path, name: str, *, sources=None, dpi=DPI, overwrite=False,
                **details) -> None:
    """Only replace this figure's files. Legacy analysis calls keep their own metadata."""
    import matplotlib.pyplot as plt

    try:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name):
            raise ValueError(f'unsafe figure name: {name!r}')
        if dpi <= 0:
            raise ValueError('dpi must be positive')
        output = Path(output)
        images = [f'{name}.png', f'{name}.pdf']
        paths = [output / file for file in images]
        if sources is not None:
            paths.append(output / f'{name}.meta.json')
        for path in paths:
            if path.is_symlink() or (path.exists() and (not overwrite or not path.is_file())):
                raise FileExistsError(path)
        if sources is not None:
            files = [Path(p).resolve() for p in sources]
            if any(path.exists() for path in paths) and output.resolve() in {f.parent for f in files}:
                raise ValueError('cannot overwrite figures in a source directory')
            if any(path.resolve() in files for path in paths):
                raise ValueError('output would replace a source file')
            info = dict(figure_name=name, source_files=list(map(str, files)),
                        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                        dpi=dpi, figure_size=fig.get_size_inches().tolist(),
                        font=mpl.rcParams['font.family'][0], font_families=mpl.rcParams['font.family'],
                        matplotlib_version=mpl.__version__, files=images, **details)
        output.mkdir(parents=True, exist_ok=True)
        # Render both formats before replacing any existing files.
        with TemporaryDirectory(dir=output) as tmp:
            for file in images:
                fig.savefig(Path(tmp) / file, dpi=dpi, facecolor='white', bbox_inches='tight')
            if sources is not None:
                (Path(tmp) / paths[-1].name).write_text(
                    json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            for path in paths:
                (Path(tmp) / path.name).replace(path)
    finally:
        plt.close(fig)
