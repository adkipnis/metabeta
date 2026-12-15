from pathlib import Path
import torch
from matplotlib import pyplot as plt

from metabeta.utils.evaluation import (
    EvaluationSummary,
    dict_mean,
)
from metabeta.utils.plot import DPI, legend_proxy, save_plot
from metabeta.utils.results import get_names, get_corr_rfx_names, Proposal
from metabeta.plotting.recovery import _prepare_recovery_data, _plot_recovery_grouped
from metabeta.plotting.coverage import _plot_coverage
from metabeta.plotting.sbc import _plot_sbc_row

_COL_TITLES = [
    'Fixed Effects',
    'Variances',
    'Random Effects',
    'Empirical Coverage',
    'Δ Uniform ECDF',
]
_COL_TITLES_CORR = [
    'Fixed Effects',
    'Variances',
    'Correlations',
    'Random Effects',
    'Empirical Coverage',
    'Δ Uniform ECDF',
]
# translucent enough to show dense structure, opaque enough to match the legend swatch
_RECOVERY_ALPHA = 0.45
_LINE_ALPHA = 0.85
_RIGHT_LEGEND_FONTSIZE = 30
# tuned against _PLOT_RIGHT_MARGIN; legend ends near 0.96, inside the figure
_RIGHT_LEGEND_X = 0.890
_PLOT_RIGHT_MARGIN = 0.89
# vertical gap between rows (inches) after trimming the surplus height left by the square axes
_ROW_GAP_IN = 0.35


def _trim_row_gaps(fig, axs, rect, gap_in: float = _ROW_GAP_IN, passes: int = 2) -> None:
    """Shrink the figure height so the square rows sit ``gap_in`` apart.

    The axes are square (box_aspect=1) but the columns end up narrower than their nominal slot,
    so tight_layout spreads the surplus height as whitespace between rows. Measure the gap it
    produced, remove the excess from the figure height, and lay out again.
    """
    if axs.shape[0] < 2:
        return
    for _ in range(passes):
        fig_h = fig.get_size_inches()[1]
        pos = [ax.get_position() for ax in axs[:, 0]]
        gaps = [(pos[i].y0 - pos[i + 1].y1) * fig_h for i in range(len(pos) - 1)]
        excess = sum(max(g - gap_in, 0.0) for g in gaps)
        if excess < 1e-2:
            return
        fig.set_size_inches(fig.get_size_inches()[0], fig_h - excess)
        fig.tight_layout(rect=rect)


def _right_legend_handles(axs) -> dict[str, object]:
    handles_by_label: dict[str, object] = {}
    for ax in axs.flat:
        handles, axis_labels = ax.get_legend_handles_labels()
        for handle, axis_label in zip(handles, axis_labels):
            if (
                axis_label.startswith('_')
                or axis_label.startswith('95% CB')
                or axis_label in handles_by_label
            ):
                continue
            # opaque stand-in: plotted artists are translucent, washing out the swatches
            handles_by_label[axis_label] = legend_proxy(handle, axis_label)
    return handles_by_label


def plot_comparison(
    summaries: list[EvaluationSummary],
    proposals: list[Proposal],
    labels: list[str],
    data: dict[str, torch.Tensor],
    plot_dir: Path | None = None,
    plot_name: str = 'comparison',
    epoch: int | None = None,
    show: bool = False,
    show_corr_rfx: bool = False,
    legend_right: bool = False,
) -> Path | None:
    col_titles = _COL_TITLES_CORR if show_corr_rfx else _COL_TITLES
    n_rec = 4 if show_corr_rfx else 3
    ncols = n_rec + 2
    nrows = len(summaries)
    fig, axs = plt.subplots(nrows, ncols, figsize=(6 * ncols, 6 * nrows), dpi=DPI, squeeze=False)

    for i, (summary, proposal, label) in enumerate(zip(summaries, proposals, labels)):
        upper = i == 0
        lower = i == nrows - 1

        # cols 0-(n_rec-1): recovery scatter
        targets, estimates, masks, names, metrics = _prepare_recovery_data(
            summary, data, show_corr_rfx=show_corr_rfx
        )
        _plot_recovery_grouped(
            axs[i, :n_rec],  # type: ignore
            targets=targets,
            estimates=estimates,
            masks=masks,
            metrics=metrics,
            names=names,
            titles=col_titles[:n_rec],
            ylabel=label,
            upper=upper,
            lower=lower,
            alpha=_RECOVERY_ALPHA,
            show_legend=False if legend_right else None,
        )

        # col n_rec: coverage
        names_cov = (
            get_names('ffx', proposal.d)
            + get_names('sigmas', proposal.q, has_sigma_eps=proposal.has_sigma_eps)
            + (get_corr_rfx_names(proposal.q) if show_corr_rfx and proposal.d_corr > 0 else [])
            + get_names('rfx', proposal.q)
        )
        stats_cov = {
            'ECE': 100 * dict_mean(summary.aggregated.ece),
            'EACE': 100 * dict_mean(summary.aggregated.eace),
        }
        _plot_coverage(
            axs[i, n_rec],
            summary.aggregated.coverage,
            names_cov,
            stats_cov,
            title=col_titles[n_rec] if upper else None,
            show_legend=False,
            show_x=lower,
            show_corr_rfx=show_corr_rfx,
            line_alpha=_LINE_ALPHA,
        )
        axs[i, n_rec].set_ylabel('')

        # col n_rec+1: SBC
        _plot_sbc_row(
            axs[i, n_rec + 1],
            proposal,
            data,
            diff=True,
            title=col_titles[n_rec + 1] if upper else None,
            show_legend=False,
            show_band_legend=upper,
            show_x=lower,
            show_corr_rfx=show_corr_rfx,
            draw_legend=True,
            line_alpha=_LINE_ALPHA,
        )
        axs[i, n_rec + 1].set_ylabel('')

    for ax in axs.flat:
        ax.set_box_aspect(1)
    if legend_right:
        handles_by_label = _right_legend_handles(axs)
        if handles_by_label:
            fig.legend(
                handles_by_label.values(),
                handles_by_label.keys(),
                loc='center left',
                bbox_to_anchor=(_RIGHT_LEGEND_X, 0.5),
                fontsize=_RIGHT_LEGEND_FONTSIZE,
                markerscale=2.5,
            )
        rect = (0.0, 0.0, _PLOT_RIGHT_MARGIN, 1.0)
    else:
        rect = (0.0, 0.0, 1.0, 1.0)
    fig.tight_layout(rect=rect)
    _trim_row_gaps(fig, axs, rect)

    saved_path = None
    if plot_dir is not None:
        save_plot(plot_dir, plot_name, epoch=epoch, ending='pdf')
        saved_path = save_plot(plot_dir, plot_name, epoch=epoch, ending='png')
    if show:
        plt.show()
    plt.close(fig)
    return saved_path
