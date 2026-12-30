"""result.py lays out the figures of one MetaBeta result, which BayesVet draws cell by cell.

`MetaBeta` hands over finished arrays: the draws of `posterior_draws` and the replications of
`posterior_predictive`, in the data's units."""

import math
import re

import numpy as np
import pandas as pd
from bayesvet import plotting
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

_CELL_SIZE = 4  # inches, the size of BayesVet's own grids
_CELLS_PER_ROW = 3
_TITLE_SIZE = 16  # points; 'Corr(Intercept, Treatment_drug)' still fits its cell

# BayesVet's grids have 300 dpi: a pair plot of six parameters takes 1440 x 1460 pixels on screen
# at this resolution, and savefig keeps the 300 dpi
_PAIRS_DPI = 60


def plot_parameters(draws: pd.DataFrame, prior: pd.DataFrame | None, *, pairs: bool) -> Figure:
    """Each parameter's posterior over its prior, or each pair of parameters.  Both frames hold
    one column per parameter, in the same order."""
    names = [render_name(name) for name in draws]
    prior_draws = None if prior is None else prior.to_numpy()
    if pairs:
        figure, axes = plotting.pair_grid(draws.to_numpy())
        figure.set_dpi(_PAIRS_DPI)
        plotting.posterior_pairs(axes, draws.to_numpy(), prior_draws, names=names)
    else:
        figure, cells = _build_cells(names)
        plotting.posterior_density(cells, draws.to_numpy(), prior_draws)
    plotting.legend(figure)
    return figure


def plot_agreement(candidate: pd.DataFrame, reference: pd.DataFrame) -> Figure:
    """Each parameter's cumulative distribution in both frames, which hold one column per
    parameter, in the same order."""
    figure, cells = _build_cells([render_name(name) for name in candidate])
    plotting.marginal(cells, candidate.to_numpy(), reference.to_numpy())
    plotting.legend(figure)
    return figure


def plot_ppd(outcomes: list[np.ndarray], replications: list[np.ndarray], titles: list) -> Figure:
    """One cell per title: the outcomes (n,) over their replications (s, n)."""
    figure, cells = _build_cells([str(title).replace('$', r'\$') for title in titles])
    for ax, y, y_rep in zip(cells, outcomes, replications, strict=True):
        plotting.predictive_density(ax, y_rep, y)
    plotting.legend(figure)
    return figure


def _build_cells(titles: list[str]) -> tuple[Figure, list[Axes]]:
    """An empty figure with one square cell per title, three per row."""
    n = len(titles)
    rows, columns = math.ceil(n / _CELLS_PER_ROW), min(n, _CELLS_PER_ROW)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(_CELL_SIZE * columns, _CELL_SIZE * rows),
        layout='compressed',
        squeeze=False,
        subplot_kw={'box_aspect': 1},
    )
    cells = list(axes.flat)
    for ax in cells[n:]:
        ax.remove()
    for ax, title in zip(cells, titles):
        ax.set_title(title, fontsize=_TITLE_SIZE)
    return figure, cells[:n]


def render_name(name: str) -> str:
    """A parameter's name for matplotlib, with whatever follows an underscore as an upright
    subscript.  The terms of a product or a correlation render one by one, since a split of the
    whole name breaks 'A_x:B_y'."""
    if '_' not in name:
        return name.replace('$', r'\$')
    if name.startswith('σ_'):
        return rf'$\sigma_{{{_render_product(name[2:])}}}$'
    if pair := re.fullmatch(r'Corr\((.+), (.+)\)', name):
        first, second = map(_render_product, pair.groups())
        return rf'$\text{{Corr(}}{first}\text{{, }}{second}\text{{)}}$'
    return f'${_render_product(name)}$'


def _render_product(name: str) -> str:
    return r'\text{:}'.join(map(_render_term, name.split(':')))


def _render_term(term: str) -> str:
    """'Treatment_drug' -> '\\text{Treatment}_{\\text{drug}}'."""
    escaped = re.sub(r'([$\\{}])', r'\\\1', term)
    head, _, tail = escaped.partition('_')
    if head and tail:
        return rf'\text{{{head}}}_{{\text{{{tail}}}}}'
    return rf'\text{{{escaped}}}'
