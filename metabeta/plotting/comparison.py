"""comparison.py draws BayesVet's grid of inference methods from their evaluation summaries."""

from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from bayesvet import correctness, plotting
from metabeta.evaluation import scores
from metabeta.utils.evaluation import AggregatedMetrics, EvaluationSummary, dict_mean
from metabeta.utils.plot import param_colors, save_plot

# the parameter classes of each recovery panel, the random effects last
_RECOVERY_PANELS = {
    'Fixed Effects': ['ffx'],
    'Variances': ['sigma_rfx', 'sigma_eps'],
    'Correlations': ['corr_rfx'],
    'Random Effects': ['rfx'],
}

# keeps the text readable once the grid shrinks to a page's width
_FONT_SIZE = 14

# the most intervals between a recovery panel's x ticks (the labels of BayesVet's 6 can collide at
# this font size)
_RECOVERY_INTERVALS = 5

# the largest share of the grid's height that the legend takes
_LEGEND_SHARE = 0.9


def plot_comparison(
    summaries: list[EvaluationSummary],
    labels: list[str],
    n_samples: list[int],
    data: dict[str, torch.Tensor],
    rng: np.random.Generator,
    plot_dir: Path | None = None,
    plot_name: str = 'comparison',
    epoch: int | None = None,
    ending: str = 'pdf',
    show: bool = False,
    show_corr_rfx: bool = False,
    masks: list[np.ndarray] | None = None,
) -> Path | None:
    """One row per method: the recovery of each parameter class, the coverage and the calibration.

    They come from the ranks and posterior means of the method's summary and the ground truth in
    `data`, which sit on the same scale. `n_samples` holds the number of posterior draws behind
    each summary, which sets the calibration bands that `rng` simulates. `masks` picks each
    summary's datasets out of `data` where the methods cover different ones.
    """
    panels = {
        title: keys
        for title, keys in _RECOVERY_PANELS.items()
        if show_corr_rfx or title != 'Correlations'
    }
    truth = scores.truths(data)
    truths = [truth] * len(summaries)
    if masks is not None:
        truths = [{key: x[torch.from_numpy(mask)] for key, x in truth.items()} for mask in masks]
    # BayesVet sizes each text when it is added, so the context spans the whole figure
    with plt.rc_context({'font.size': _FONT_SIZE}):
        fig, axs = plotting.comparison(labels, [*panels, 'Coverage', 'Calibration'])
        for row, summary, s, truth in zip(axs, summaries, n_samples, truths, strict=True):
            ag = summary.aggregated
            # only a Gaussian outcome has a σ_ε
            shown = [[key for key in keys if key in ag.ranks] for keys in panels.values()]
            for ax, keys in zip(row, shown):
                _plot_recovery(ax, ag, truth, keys)
            plotted = [key for keys in shown for key in keys]
            ranks, names = scores.stack({key: ag.ranks[key] for key in plotted})
            _plot_coverage(row[-2], ag, ranks, names, plotted)
            _plot_calibration(row[-1], ranks, names, ag.ranks['rfx'].shape[-1], s, rng)
        _add_legend(fig)

    saved_path = None
    if plot_dir is not None:
        saved_path = save_plot(plot_dir, plot_name, epoch=epoch, ending=ending)
    if show:
        plt.show()
    plt.close(fig)
    return saved_path


def _plot_recovery(
    ax: Axes, ag: AggregatedMetrics, truth: dict[str, torch.Tensor], keys: list[str]
) -> None:
    estimates, names = scores.stack({key: ag.estimates[key] for key in keys})
    targets, _ = scores.stack({key: truth[key] for key in keys})
    plotting.recovery_from_scores(
        ax,
        estimates,
        targets,
        names,
        param_colors(names),
        annotations={
            'r': dict_mean({key: ag.corr[key] for key in keys}),
            'NRMSE': dict_mean({key: ag.nrmse[key] for key in keys}),
        },
        corner='lower right',
    )
    ax.locator_params(axis='x', nbins=_RECOVERY_INTERVALS)  # BayesVet's y ticks follow


def _plot_coverage(
    ax: Axes, ag: AggregatedMetrics, ranks: np.ndarray, names: list[str], keys: list[str]
) -> None:
    levels = correctness.REPORTED_LEVELS
    plotting.coverage_from_scores(
        ax,
        correctness.coverage(ranks, levels),
        levels,
        names,
        param_colors(names),
        annotations={
            'ECE': dict_mean({key: ag.ece[key] for key in keys}),
            'EACE': dict_mean({key: ag.eace[key] for key in keys}),
        },
        corner='lower right',
    )


def _plot_calibration(
    ax: Axes,
    ranks: np.ndarray,  # (rows, P), the random effects in the last q columns
    names: list[str],
    q: int,
    s: int,
    rng: np.random.Generator,
) -> None:
    # one band for the global parameters and one for the random effects (more would hide the
    # lines), and the underscore keeps both out of the legend
    band_labels = ['_global'] * (len(names) - q) + ['_local'] * q
    bands = correctness.simultaneous_bands(ranks, s, rng)
    plotting.posterior_pit_from_scores(ax, bands, names, param_colors(names), band_labels)


def _add_legend(fig: Figure) -> None:
    """Names the parameters right of the grid, in smaller text if they would stand taller than it
    (e.g. 27 parameters beside one row)."""
    size = fig.get_size_inches()
    plotting.legend(fig, position='right')
    (legend,) = fig.legends
    height = legend.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi  # inches
    shrink = _LEGEND_SHARE * size[1] / height
    if shrink < 1:
        # BayesVet has grown the figure by the tall legend, so start over from the grid
        legend.remove()
        fig.set_size_inches(size)
        with plt.rc_context({'legend.fontsize': shrink * legend.prop.get_size_in_points()}):
            plotting.legend(fig, position='right')
