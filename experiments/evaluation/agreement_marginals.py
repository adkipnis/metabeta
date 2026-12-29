"""
experiments/evaluation/agreement_marginals.py - Marginal posterior overlays: MB (IMH-refined) vs NUTS.

For chosen datasets from the pre-generated real-data test batches (outputs/data/
{size}-{fam}-real/test.npz with the NUTS reference fits in test.nuts2.npz), overlays the marginal
posteriors of the IMH-refined MB posterior and NUTS for one fixed effect, one sigma, one
random-effect correlation, and one random effect per dataset (one row each), with BayesVet's
`marginal`.

Within each dataset, the displayed parameter of each type is the one with the smallest
Wasserstein-1 distance (W1, in NUTS SDs) to the NUTS marginal, unless overridden via
--ffx_override. Proposals are read from the sample caches written by posterior_eval
(load_or_sample_mb / load_or_refine), so reruns are cheap; on a cache miss, MB sampling and IMH
refinement run live.

The default datasets are the strongest-agreement examples found on the small-*-real test sets
(NUTS-converged): cane (small-b-real, #67; best correlation agreement) and
respiratory (small-n-real, #262; best overall agreement among q=2 datasets).

Usage (from repo root):
    uv run python experiments/evaluation/agreement_marginals.py
    uv run python experiments/evaluation/agreement_marginals.py \\
        --datasets small-b-real:67 small-n-real:262 --ffx_override small-b-real:67:0
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt

from bayesvet import plotting
from bayesvet.agreement import w1_distance
from metabeta.utils.dataloader import Collection, collate_grouped, subset_batch
from metabeta.utils.evaluation import nuts_converged, subset_proposal
from metabeta.utils.fits import REFERENCE_TAG
from metabeta.utils.posterior_eval import (
    fit2proposal,
    load_model,
    load_or_refine,
    load_or_sample_mb,
    posthoc_defaults,
)
from metabeta.utils.preprocessing import rescale_data
from metabeta.utils.sampling import set_seed
from metabeta.utils.device import set_device
from metabeta.utils.logger import setup_logging
from metabeta.utils.plot import VECTOR_RASTER_DPI
from metabeta.utils.regularization import corr_to_lower
from metabeta.utils.results import Proposal, get_corr_rfx_names, get_masks, get_names
from metabeta.utils.experiments import CHECKPOINT_DIR, DATA_DIR, RESULTS_DIR

logger = logging.getLogger(__name__)

# reference checkpoints per real-data test set (as in the paper's real-data evaluation)
CKPTS = {
    'small-n-real': 'data=small-n-mixed_model=large_seed=13',
    'small-b-real': 'data=small-b-mixed_model=large_seed=6',
    'small-p-real': 'data=small-p-mixed_model=large_seed=4',
    'medium-n-real': 'data=medium-n-mixed_model=large_seed=14',
    'medium-b-real': 'data=medium-b-mixed_model=large_seed=3',
    'medium-p-real': 'data=medium-p-mixed_model=large_seed=11',
}

FAMILY = {'n': 'normal', 'b': 'bernoulli', 'p': 'poisson'}


# ---------------------------------------------------------------------------
# CLI


def setup() -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser(
        description='Marginal posterior overlays: MB (IMH-refined) vs NUTS on real datasets',
    )
    parser.add_argument('--datasets',     type=str, nargs='+',
                        default=['small-b-real:67', 'small-n-real:262'],
                        help='Datasets to plot as data_id:index pairs (index into the full '
                             'test file); one row per dataset')
    parser.add_argument('--ffx_override', type=str, nargs='*',
                        default=['small-b-real:67:0'],
                        help='Override the auto (min-W1) fixed-effect panel as '
                             'data_id:index:ffx_column triples')
    parser.add_argument('--n_samples',    type=int, default=1000)
    parser.add_argument('--batch_size',   type=int, default=8)
    parser.add_argument('--seed',         type=int, default=0)
    parser.add_argument('--prefix',       type=str, default='latest')
    parser.add_argument('--device',       type=str, default='cpu')
    parser.add_argument('--outdir',       type=str, default=str(RESULTS_DIR))
    parser.add_argument('--transparent',  action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--verbosity',    type=int, default=1)
    # fmt: on
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Proposal loading (cached) and panel selection


def load_proposals(
    data_id: str,
    prefix: str,
    n_samples: int,
    batch_size: int,
    seed: int,
    refine: bool = True,
    device_name: str = 'cpu',
) -> tuple[dict[str, torch.Tensor], Proposal, Proposal, np.ndarray]:
    """Rebuild the NUTS-converged test batch and load the MB (IMH-refined) and NUTS proposals.

    Returns (batch, p_mb, p_nuts, idx_full) where idx_full maps positions in the converged
    subset back to indices into the full test file. With ``refine`` (default), the MB proposal
    is IMH-refined with the family preset; otherwise the raw MB flow posterior is returned.
    """
    if data_id not in CKPTS:
        raise KeyError(f'no reference checkpoint known for {data_id}')
    data_path = DATA_DIR / data_id / 'test.npz'
    ckpt_dir = CHECKPOINT_DIR / CKPTS[data_id]
    device = set_device(device_name)
    model, model_cfg = load_model(ckpt_dir, prefix, device)

    col = Collection(
        data_path,
        permute=False,
        max_d=model_cfg.max_d,
        max_q=model_cfg.max_q,
        fits=(REFERENCE_TAG,),
    )
    B_total = len(col)
    batch = collate_grouped([col[i] for i in range(B_total)])

    conv_mask = nuts_converged(batch, REFERENCE_TAG)
    batch = subset_batch(batch, conv_mask)
    idx_full = np.arange(B_total)[conv_mask]

    p_mb, _ = load_or_sample_mb(
        model,
        batch,
        data_path,
        ckpt_dir,
        prefix,
        n_samples,
        batch_size,
        seed,
        device,
        conv_mask,
        warmup=False,
    )
    p_nuts = fit2proposal(batch, REFERENCE_TAG)
    p_mb.rescale(batch['sd_y'])
    p_nuts.rescale(batch['sd_y'])
    batch = rescale_data(batch)

    if not refine:
        return batch, p_mb, p_nuts, idx_full

    lf = model_cfg.likelihood_family
    method = posthoc_defaults(lf)[0]
    p_ref, _ = load_or_refine(
        method,
        p_mb,
        batch,
        data_path,
        ckpt_dir,
        prefix,
        n_samples,
        seed,
        lf,
        True,
        conv_mask,
        batch_size,
        device=device,
    )
    return batch, p_ref, p_nuts, idx_full


def class_draws(
    p: Proposal, batch: dict[str, torch.Tensor], rfx: bool = True
) -> dict[str, np.ndarray]:
    """The draws per parameter type as BayesVet takes them: (b, s, p), NaN where a dataset lacks
    the parameter. The random effects of all groups share the last axis, group by group."""
    masks = get_masks(batch, p.has_sigma_eps)
    draws = {'ffx': (p.ffx, masks['ffx']), 'sigma': (p.sigmas, masks['sigmas'])}
    if p.q >= 2:
        pairs = masks['sigma_rfx'][:, :, None] & masks['sigma_rfx'][:, None, :]
        draws['corr'] = (corr_to_lower(p.corr_rfx), corr_to_lower(pairs))
    if rfx:
        draws['rfx'] = (p.rfx.transpose(1, 2).flatten(2), masks['rfx'].flatten(1))
    return {
        key: x.masked_fill(~mask[:, None, :], float('nan')).double().numpy()
        for key, (x, mask) in draws.items()
    }


def pick_parameters(
    p_mb: Proposal,
    p_nuts: Proposal,
    batch: dict[str, torch.Tensor],
    b: int,
    ffx_override: int | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Best-agreeing (min W1) fixed effect, sigma, correlation and random effect of dataset b.

    Returns their names and their MB and NUTS draws, (s, 4) each.
    """
    if batch['mask_q'][b].sum() < 2:
        raise ValueError(f'dataset {b} has no correlation, which needs q >= 2')
    one = np.arange(len(batch['mask_q'])) == b
    data = subset_batch(batch, one)
    mb, nuts = (class_draws(subset_proposal(p, one), data) for p in (p_mb, p_nuts))

    m, q = data['mask_mq'].shape[1:]
    names = {
        'ffx': get_names('ffx', p_mb.d),
        'sigma': get_names('sigmas', q, p_mb.has_sigma_eps),
        'corr': get_corr_rfx_names(q),
        'rfx': [rf'$\alpha_{{{j}}}^{{({k})}}$' for k in range(m) for j in range(q)],
    }
    best = {key: int(np.nanargmin(w1_distance(mb[key], nuts[key])[0])) for key in names}
    if ffx_override is not None:
        best['ffx'] = ffx_override
    return (
        [names[key][j] for key, j in best.items()],
        np.stack([mb[key][0, :, j] for key, j in best.items()], axis=1),
        np.stack([nuts[key][0, :, j] for key, j in best.items()], axis=1),
    )


# ---------------------------------------------------------------------------
# Plot


def plot_agreement(
    chosen: list[tuple[str, int]],
    ffx_overrides: dict[tuple[str, int], int],
    cfg: argparse.Namespace,
    outdir: Path,
) -> None:
    cache: dict[str, tuple] = {}
    labels, picked = [], []
    for data_id, idx in chosen:
        if data_id not in cache:
            cache[data_id] = load_proposals(
                data_id,
                cfg.prefix,
                cfg.n_samples,
                cfg.batch_size,
                cfg.seed,
                device_name=cfg.device,
            )
        batch, p_mb, p_nuts, idx_full = cache[data_id]
        conv_pos = np.flatnonzero(idx_full == idx)
        if len(conv_pos) == 0:
            raise ValueError(f'{data_id} #{idx} is not in the NUTS-converged subset')
        b = int(conv_pos[0])

        with np.load(DATA_DIR / data_id / 'test.npz', allow_pickle=True) as raw:
            src = str(np.asarray(raw['source'][idx]).item()).split('__')[0]
        labels.append(f"{src}\n({FAMILY[data_id.split('-')[1]]}, #{idx})")
        picked.append(pick_parameters(p_mb, p_nuts, batch, b, ffx_overrides.get((data_id, idx))))

    fig, axs = plotting.comparison(labels, [''] * 4)
    title_size = axs[0, 0].title.get_fontsize()
    for row, (names, mb, nuts) in zip(axs, picked):
        plotting.marginal(row, mb, nuts)
        for ax, name in zip(row, names):
            ax.set_title(name, fontsize=title_size)
    plotting.legend(fig, position='right')
    for text, label in zip(fig.legends[0].get_texts(), ('MB', 'NUTS'), strict=True):
        text.set_text(label)  # BayesVet names them Candidate and Reference

    out = outdir / 'agreement_marginals.pdf'
    fig.savefig(
        out,
        bbox_inches='tight',
        pad_inches=0.15,
        dpi=VECTOR_RASTER_DPI,
        transparent=cfg.transparent,
    )
    logger.info('Saved plot to %s', out)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main


def main() -> None:
    cfg = setup()
    setup_logging(cfg.verbosity)
    set_seed(cfg.seed)

    chosen: list[tuple[str, int]] = []
    for spec in cfg.datasets:
        data_id, idx = spec.rsplit(':', 1)
        chosen.append((data_id, int(idx)))

    ffx_overrides: dict[tuple[str, int], int] = {}
    for spec in cfg.ffx_override or []:
        data_id, idx, j = spec.rsplit(':', 2)
        ffx_overrides[(data_id, int(idx))] = int(j)

    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    plot_agreement(chosen, ffx_overrides, cfg, outdir)


if __name__ == '__main__':
    main()
