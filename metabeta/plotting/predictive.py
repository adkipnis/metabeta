from typing import Sequence
from pathlib import Path
import numpy as np
from scipy.stats import gaussian_kde
import torch
from torch import distributions as D
from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from metabeta.evaluation.predictive import (
    posterior_predictive_sample,
    ppc_icc,
    ppc_within_group_sd,
    ppc_between_group_sd,
    interval_check,
)
from metabeta.utils.plot import DPI, niceify, save_plot


def to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def _pp_density(
    ax: Axes,
    y_obs_tensor: torch.Tensor,  # (m, n)
    y_rep_tensor: torch.Tensor,  # (m, n, s)
    mask_n_tensor: torch.Tensor,  # (m, n)
    n_use: int = 64,  # number of samples to use for y_rep KDEs
    color: str = 'darkgreen',
    prior_color: str = 'steelblue',
    left: bool = True,
    y_prior_tensor: torch.Tensor | None = None,  # (m, n, s)
) -> None:
    assert n_use <= y_rep_tensor.shape[-1], 'not enough samples'
    mask_n = to_numpy(mask_n_tensor)
    y_obs = to_numpy(y_obs_tensor)[mask_n]
    y_rep = to_numpy(y_rep_tensor)[mask_n]

    # shared grid from observed + replicated support (prior is clipped to this range)
    pooled = np.concatenate([y_obs, y_rep.reshape(-1)])
    lo, hi = np.nanmin(pooled), np.nanmax(pooled)
    span = max(hi - lo, 1e-6)
    pad = 0.08 * span
    x = np.linspace(lo - pad, hi + pad, 256)

    # prior predictive KDEs (drawn first so posterior/observed appear on top)
    if y_prior_tensor is not None:
        assert n_use <= y_prior_tensor.shape[-1], 'not enough prior samples'
        y_prior = to_numpy(y_prior_tensor)[mask_n]
        s_prior = y_prior.shape[1]
        idx_prior = np.linspace(0, s_prior - 1, num=n_use, dtype=int)
        prior_kdes = [gaussian_kde(y_prior[..., j])(x) for j in idx_prior]
        prior_kdes_np = np.stack(prior_kdes, axis=0)
        p_lo, p_md, p_hi = np.quantile(prior_kdes_np, [0.025, 0.50, 0.975], axis=0)
        ax.fill_between(x, p_lo, p_hi, color=prior_color, alpha=0.15, label=r'$y_{prior}$ (95%)')
        ax.plot(
            x,
            p_md,
            color=prior_color,
            lw=1.5,
            alpha=0.70,
            label=r'$y_{prior}$ (median)',
        )

    # observed KDE
    obs_kde = gaussian_kde(y_obs)(x)

    # replicated KDEs (subset)
    s = y_rep.shape[1]
    idx = np.linspace(0, s - 1, num=n_use, dtype=int)
    rep_kdes = [gaussian_kde(y_rep[..., j])(x) for j in idx]
    rep_kdes_np = np.stack(rep_kdes, axis=0)
    q_lo, q_md, q_hi = np.quantile(rep_kdes_np, [0.025, 0.50, 0.975], axis=0)

    # plot PPC density envelope + observed
    ax.fill_between(x, q_lo, q_hi, color=color, alpha=0.20, label=r'$y_{rep}$ (95%)')
    ax.plot(x, q_md, color=color, lw=2.0, alpha=0.95, label=r'$y_{rep}$ (median)')
    ax.plot(x, obs_kde, color='black', lw=2.5, label=r'$y_{obs}$')

    # clamp y-axis to posterior + observed range, ignoring any prior inflation
    y_top = max(q_hi.max(), obs_kde.max()) * 1.05
    ax.set_ylim(bottom=0, top=y_top)

    info = {
        'xlabel': r'$y$',
        'ylabel': 'KDE',
        'despine': True,
        'show_legend': left,
        'legend_loc': 'best',
        'show_y': left,
        'ticks_ls': 0,
    }
    niceify(ax, info)


def plot_ppd(
    pp: D.Distribution,
    data: dict[str, torch.Tensor],
    plot_dir: Path | None = None,
    epoch: int | None = None,
    indices: Sequence[int] = [0, 1, 2],
    pp_prior: D.Distribution | None = None,
) -> None:
    y_obs = data['y']
    assert max(indices) < len(y_obs), 'dataset indices out of bounds'
    y_rep = posterior_predictive_sample(pp, data)
    y_prior_rep = posterior_predictive_sample(pp_prior, data) if pp_prior is not None else None
    mask_n = data['mask_n']
    # the default dpi on screen: save_plot applies DPI to files
    fig, axs = plt.subplots(figsize=(6 * len(indices), 6), ncols=len(indices))
    # subplots(ncols=1) returns a bare Axes, not an array
    if len(indices) == 1:
        axs = [axs]
    first = True

    # plot posterior predictive densities for {indices} datasets
    for plot_idx, i in enumerate(indices):
        y_prior_i = y_prior_rep[i] if y_prior_rep is not None else None
        _pp_density(
            axs[plot_idx], y_obs[i], y_rep[i], mask_n[i], left=first, y_prior_tensor=y_prior_i
        )
        first = False

    # format
    for ax in axs:
        ax.set_box_aspect(1)
    fig.tight_layout()

    # store
    if plot_dir is not None:
        save_plot(plot_dir, 'posterior_predictive_densities', epoch=epoch)
    plt.show()
    plt.close(fig)


def _PPCintervals(
    ax: Axes,
    t_obs_tensor: torch.Tensor,  # (b, m, n)
    res: dict[str, torch.Tensor],
    ylabel: str,
    legend: bool = True,
) -> None:
    # prepare
    t_obs = to_numpy(t_obs_tensor)
    lo = to_numpy(res['lo'])
    hi = to_numpy(res['hi'])
    outside = to_numpy(res['outside'])
    stats = {'Outside': res['outside_rate'].item() * 100}

    # plot ordered T_obs and PPI
    order = np.argsort(t_obs)
    x = np.arange(len(t_obs))
    ax.scatter(
        x,
        t_obs[order],
        label=r'$T_{obs}$',
        c=np.where(outside[order], 'crimson', 'black'),
        s=14,
        zorder=3,
    )
    ax.vlines(
        x,
        lo[order],
        hi[order],
        label=r'$T_{rep}$ (95%)',
        color='0.6',
        lw=1.5,
        alpha=0.9,
    )

    info = {
        'xlabel': 'Dataset Index (sorted)',
        'ylabel': ylabel,
        'despine': True,
        'stats': stats,
        'stats_suffix': '%',
        'show_legend': legend,
    }
    niceify(ax, info)


def plot_ppc(
    pp: D.Distribution,
    data: dict[str, torch.Tensor],
    plot_dir: Path | None = None,
    epoch: int | None = None,
) -> None:
    y_obs = data['y'].unsqueeze(-1)
    y_rep = posterior_predictive_sample(pp, data)
    fig, axs = plt.subplots(figsize=(6 * 3, 6), ncols=3, dpi=DPI)

    # within group SD
    sd_within_rep = ppc_within_group_sd(y_rep, data)
    sd_within_obs = ppc_within_group_sd(y_obs, data).squeeze(-1)
    sd_within_res = interval_check(sd_within_obs, sd_within_rep)
    _PPCintervals(axs[0], sd_within_obs, sd_within_res, 'Within Group SD', legend=True)

    # between group SD
    sd_between_rep = ppc_between_group_sd(y_rep, data)
    sd_between_obs = ppc_between_group_sd(y_obs, data).squeeze(-1)
    sd_between_res = interval_check(sd_between_obs, sd_between_rep)
    _PPCintervals(axs[1], sd_between_obs, sd_between_res, 'Between Group SD', legend=False)

    # ICC
    icc_rep = ppc_icc(sd_between_rep, sd_within_rep)
    icc_obs = ppc_icc(sd_between_obs, sd_within_obs)
    icc_res = interval_check(icc_obs, icc_rep)
    _PPCintervals(axs[2], icc_obs, icc_res, 'Intra-Class Correlation', legend=False)

    # format
    for ax in axs.flat:
        ax.set_box_aspect(1)
    fig.tight_layout()

    # store
    if plot_dir is not None:
        save_plot(plot_dir, 'posterior_predictive_checks', epoch=epoch)
    plt.show()
    plt.close(fig)
