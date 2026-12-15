from pathlib import Path
import torch
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from metabeta.evaluation.sbc import get_fractional_ranks, simultaneous_bands
from metabeta.utils.plot import DPI, param_colors, save_plot, niceify
from metabeta.utils.results import (
    get_all_names,
    get_corr_rfx_names,
    get_masks,
    Proposal,
    join_sigmas,
)


def _plot_sbc_ecdf(
    ax: Axes,
    ranks: torch.Tensor,
    names: list[str],
    colors: list[str],
    mask: torch.Tensor | None,
    diff: bool,
    title: str | None = 'Uniform ECDF',
    show_legend: bool = True,
    show_x: bool = True,
    line_alpha: float = 1.0,
) -> None:
    assert len(names) == ranks.shape[-1], 'shape mismatch'
    assert len(colors) == len(names), 'shape mismatch'
    for i, name in enumerate(names):
        if mask is not None:
            mask_i = mask[..., i]
            x = ranks[mask_i, i].sort()[0]
        else:
            x = ranks.view(-1, ranks.shape[-1])[:, i].sort()[0]
        if x.numel() == 0:
            continue
        x = x.detach().cpu().numpy()
        x = np.pad(x, (1, 1), constant_values=(0, 1))
        y = np.linspace(0, 1, num=x.shape[-1])
        if diff:
            y = y - x
        ax.plot(x, y, label=name, lw=3, color=colors[i], alpha=line_alpha)
    xlim = (0, 1)
    ylim = (0, 0) if diff else xlim
    ax.plot(xlim, ylim, '--', lw=2, zorder=1, color='grey', alpha=0.2)
    ax.set_axisbelow(True)
    ax.grid(True)
    ax.set_xlim(xlim[0] - 0.02, xlim[1] + 0.02)

    # niceify
    prefix = r'$\Delta$ ' if diff else ''
    info = {
        'title': title,
        'ylabel': f'{prefix}Uniform ECDF',
        'xlabel': 'SBC Fractional Rank',
        'show_title': True,
        'show_legend': show_legend,
        'show_x': show_x,
    }
    niceify(ax, info)


def _n_eff(mask: torch.Tensor | None, n_datasets: int) -> int:
    if mask is None:
        return n_datasets
    dims = tuple(range(mask.dim() - 1))
    counts = mask.sum(dims)
    active_counts = counts[counts > 0]
    if active_counts.numel() == 0:
        return 0
    return int(active_counts.min())


def _plot_sbc_row(
    ax: Axes,
    proposal: Proposal,
    data: dict[str, torch.Tensor],
    diff: bool,
    title: str | None,
    show_legend: bool,
    show_x: bool,
    show_corr_rfx: bool = False,
    show_band_legend: bool = False,
    smooth: bool = False,
    draw_legend: bool = True,
    line_alpha: float = 1.0,
) -> None:
    ranks = get_fractional_ranks(proposal, data)
    ranks['sigmas'] = join_sigmas(ranks)
    has_eps = proposal.has_sigma_eps
    names = get_all_names(proposal.d, proposal.q, has_sigma_eps=has_eps)
    masks = get_masks(data, has_sigma_eps=has_eps)

    n_datasets = len(data['X'])

    # Global parameters: ffx, sigmas, corr_rfx
    n_eff_global = n_datasets
    for k in ('ffx', 'sigmas'):
        _plot_sbc_ecdf(
            ax,
            ranks[k],
            names[k],
            param_colors(names[k]),
            masks[k],
            diff=diff,
            title=title,
            show_legend=show_legend,
            show_x=show_x,
            line_alpha=line_alpha,
        )
        n_eff_global = min(n_eff_global, _n_eff(masks[k], n_datasets))
    if show_corr_rfx and 'corr_rfx' in ranks:
        _plot_sbc_ecdf(
            ax,
            ranks['corr_rfx'],
            get_corr_rfx_names(proposal.q),
            param_colors(get_corr_rfx_names(proposal.q)),
            mask=None,
            diff=diff,
            title=title,
            show_legend=show_legend,
            show_x=show_x,
            line_alpha=line_alpha,
        )
        # corr_rfx only present for q > 1 datasets; no per-entry mask
        n_eff_global = min(n_eff_global, n_datasets)
    p, low, high = simultaneous_bands(n_eff=n_eff_global, diff=diff, smooth=smooth)
    global_label = '95% CB (global)' if show_band_legend else '_nolegend_'
    ax.fill_between(p, low, high, color='grey', alpha=0.15, label=global_label)

    # Local parameters: rfx
    _plot_sbc_ecdf(
        ax,
        ranks['rfx'],
        names['rfx'],
        param_colors(names['rfx']),
        masks['rfx'],
        diff=diff,
        title=title,
        show_legend=show_legend,
        show_x=show_x,
        line_alpha=line_alpha,
    )
    n_eff_local = _n_eff(masks['rfx'], n_datasets)
    p, low, high = simultaneous_bands(n_eff=n_eff_local, diff=diff, smooth=smooth)
    local_label = '95% CB (local)' if show_band_legend else '_nolegend_'
    ax.fill_between(p, low, high, color='steelblue', alpha=0.20, label=local_label)

    if draw_legend and (show_legend or show_band_legend):
        handles, labels = ax.get_legend_handles_labels()
        if not show_legend:
            # keep only band patches
            handles = [h for h, l in zip(handles, labels) if l.startswith('95%')]
            labels = [l for l in labels if l.startswith('95%')]
        ax.legend(handles=handles, labels=labels, fontsize=18, markerscale=2.5, loc='upper left')


def plot_sbc(
    proposals: Proposal | list[Proposal],
    data: dict[str, torch.Tensor],
    labels: list[str] | None = None,
    diff: bool = False,
    plot_dir: Path | None = None,
    epoch: int | None = None,
    show: bool = False,
    show_corr_rfx: bool = False,
    show_band_legend: bool = False,
    smooth: bool = False,
) -> Path | None:
    if not isinstance(proposals, list):
        proposals = [proposals]
    if labels is None:
        labels = [''] * len(proposals)
    nrows = len(proposals)
    fig, axs = plt.subplots(nrows, 1, figsize=(6, 6 * nrows), dpi=DPI, squeeze=False)
    axs = axs.flatten()

    for i, (proposal, label) in enumerate(zip(proposals, labels)):
        _plot_sbc_row(
            axs[i],
            proposal,
            data,
            diff=diff,
            title=label,
            show_legend=(i == 0),
            show_x=(i == nrows - 1),
            show_corr_rfx=show_corr_rfx,
            show_band_legend=show_band_legend,
            smooth=smooth,
        )
        axs[i].set_box_aspect(1)

    fig.tight_layout()

    # store
    saved_path = None
    if plot_dir is not None:
        saved_path = save_plot(plot_dir, 'sbc', epoch=epoch)
    if show:
        plt.show()
    plt.close(fig)
    return saved_path
