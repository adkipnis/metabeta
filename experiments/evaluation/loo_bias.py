"""
experiments/evaluation/loo_bias.py

Answers: does excluding non-converged NUTS datasets change the LOO-NLL comparison?

Key bias mechanism: NUTS divergences cause the posterior to be too concentrated
(sampler skips high-curvature tails), making NUTS LOO-NLL artificially low.
The convergence filter removes these datasets. If the MB-NUTS gap changes
significantly between all and converged datasets, the exclusion is load-bearing.

Outputs per subset (all / converged):
  - N datasets included
  - Median MB and NUTS LOO-NLL
  - Median and IQR of gap (MB − NUTS)  [positive = MB worse]
  - Pareto-k diagnostics: per dataset, the share of outcomes with k̂ > 0.7 (unreliable LOO)

Also shows gap binned by div_rate quartile (all datasets, no exclusion).

Usage (from repo root):
  uv run python experiments/evaluation/loo_bias.py \\
      --checkpoint metabeta/outputs/checkpoints/<run>
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from tabulate import tabulate
from tqdm import tqdm

from metabeta.utils.logger import setup_logging
from metabeta.utils.device import set_device
from metabeta.utils.sampling import set_seed
from metabeta.utils.config import assimilate_config, load_data_config
from metabeta.utils.templates import load_config_from_checkpoint
from metabeta.utils.dataloader import Dataloader, to_device
from metabeta.utils.evaluation import nuts_converged
from metabeta.utils.results import Proposal, concat_proposals_batch
from metabeta.models.approximator import Approximator
from metabeta.evaluation import scores
from metabeta.evaluation.predictive import get_posterior_predictive
from metabeta.utils.experiments import data_file_path, load_approximator

logger = logging.getLogger('loo_bias')


# ---------------------------------------------------------------------------
# Setup / loading
# ---------------------------------------------------------------------------


def setup() -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser(
        description='LOO-NLL bias analysis: all vs NUTS-converged datasets',
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument('--checkpoint',    type=str, required=True)
    parser.add_argument('--prefix',        type=str, default='best')
    parser.add_argument('--data_id_valid', type=str)
    parser.add_argument('--n_samples',     type=int, default=512)
    parser.add_argument('--nuts_subsample',type=int, default=1000,
                        help='Subsample NUTS draws to this count for LOO (saves memory)')
    parser.add_argument('--chunk',         type=int, default=16,
                        help='Datasets per chunk for LOO computation')
    parser.add_argument('--device',        type=str, default='cpu')
    parser.add_argument('--verbosity',     type=int, default=1)
    parser.add_argument('--seed',          type=int, default=42)
    # fmt: on
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    cfg_dict = load_config_from_checkpoint(checkpoint_path)
    cfg_dict['_checkpoint_dir'] = str(checkpoint_path)
    cfg_dict['_checkpoint_prefix'] = getattr(args, 'prefix', 'best')
    cfg_dict.setdefault('rescale', True)

    for k in (
        'n_samples',
        'nuts_subsample',
        'chunk',
        'device',
        'verbosity',
        'seed',
        'data_id_valid',
    ):
        if hasattr(args, k):
            cfg_dict[k] = getattr(args, k)

    return argparse.Namespace(**cfg_dict)


def _data_path(cfg) -> Path:
    data_cfg_train = load_data_config(cfg.data_id)
    assimilate_config(cfg, data_cfg_train)
    data_id = load_data_config(cfg.data_id_valid)['data_id']
    return data_file_path(data_id, 'test')


def _load_model(cfg, device) -> Approximator:
    model = load_approximator(cfg, device, cfg._checkpoint_dir, cfg._checkpoint_prefix)
    logger.info('Loaded checkpoint: %s/%s.pt', cfg._checkpoint_dir, cfg._checkpoint_prefix)
    return model


@torch.inference_mode()
def _sample_mb(model, dl: Dataloader, n_samples: int, device, rescale: bool) -> Proposal:
    proposals = []
    for batch in tqdm(dl, desc='  MB sampling'):
        batch = to_device(batch, device)
        p = model.estimate(batch, n_samples=n_samples)
        if rescale:
            p.rescale(batch['sd_y'])
        p.to('cpu')
        proposals.append(p)
    return concat_proposals_batch(proposals)


def _nuts_proposal(batch: dict, rescale: bool, subsample: int | None = None) -> Proposal:
    """Build Proposal from stored NUTS samples, optionally subsampling draws."""
    ffx = batch['nuts2_ffx']        # (B, S, d)
    sigma_rfx = batch['nuts2_sigma_rfx']  # (B, S, q)
    has_se = 'nuts2_sigma_eps' in batch
    sigma_eps = batch['nuts2_sigma_eps'].unsqueeze(-1) if has_se else None  # (B, S, 1)

    if subsample is not None and ffx.shape[1] > subsample:
        idx = torch.randperm(ffx.shape[1])[:subsample]
        ffx = ffx[:, idx]
        sigma_rfx = sigma_rfx[:, idx]
        if sigma_eps is not None:
            sigma_eps = sigma_eps[:, idx]
        rfx = batch['nuts2_rfx'][:, :, idx, :]  # (B, m, S, q)
    else:
        rfx = batch['nuts2_rfx']

    parts_g = [ffx, sigma_rfx] + ([sigma_eps] if has_se else [])
    global_samples = torch.cat(parts_g, dim=-1)
    proposed = {
        'global': {'samples': global_samples, 'log_prob': torch.zeros(global_samples.shape[:2])},
        'local': {'samples': rfx, 'log_prob': torch.zeros(rfx.shape[:-1])},
    }
    p = Proposal(proposed, has_sigma_eps=has_se, corr_rfx=batch.get('nuts2_corr_rfx'))
    if rescale:
        p.rescale(batch['sd_y'])
    return p


# ---------------------------------------------------------------------------
# Per-dataset LOO-NLL computation
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_loo_nll(
    proposal: Proposal,
    batch: dict,
    likelihood_family: int,
    chunk: int,
) -> tuple[np.ndarray, np.ndarray]:
    """PSIS-LOO NLL per dataset and its share of outcomes with k̂ > 0.7, both (B,)."""
    B = proposal.ffx.shape[0]
    loos, ks = [], []

    for start in tqdm(range(0, B, chunk), desc='  LOO', leave=False):
        end = min(start + chunk, B)
        p_c = proposal.slice_b(start, end)
        d_c = {k: v[start:end] for k, v in batch.items() if torch.is_tensor(v) and v.shape[0] == B}

        pp_c = get_posterior_predictive(p_c, d_c, likelihood_family)
        log_p = pp_c.log_prob(d_c['y'].unsqueeze(-1))   # (c, m, n, s)
        loo_c, k_c = scores.loo(log_p, d_c['mask_n'])

        loos.append(loo_c.numpy())
        ks.append(k_c.numpy())   # (c,) share of outcomes with k̂ > 0.7

    return np.concatenate(loos), np.concatenate(ks)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _summary_row(label: str, mb: np.ndarray, nuts: np.ndarray, mask: np.ndarray) -> dict:
    if mask.sum() == 0:
        return {'Mode': label, 'N': 0}
    gap = mb[mask] - nuts[mask]
    return {
        'Mode': label,
        'N': int(mask.sum()),
        'MB  LOO (med)': f'{np.median(mb[mask]):.4f}',
        'NUTS LOO (med)': f'{np.median(nuts[mask]):.4f}',
        'Gap med (MB−NUTS)': f'{np.median(gap):+.4f}',
        'Gap IQR': f'[{np.percentile(gap,25):+.3f}, {np.percentile(gap,75):+.3f}]',
    }


def print_mode_comparison(
    mb_loo: np.ndarray,
    nuts_loo: np.ndarray,
    mb_k: np.ndarray,
    nuts_k: np.ndarray,
    batch: dict,
) -> None:
    all_mask = np.ones(len(mb_loo), dtype=bool)
    conv_mask = nuts_converged(batch, 'nuts2')
    # Filter only on NUTS k: ensures the reference (NUTS LOO) is reliable.
    # MB k is intentionally NOT used as a filter - filtering on MB k would discard
    # datasets where MB's LOO estimate is unreliable, hiding potential MB failures.
    nuts_k_mask = nuts_k == 0

    rows = [
        _summary_row('all (no filter)', mb_loo, nuts_loo, all_mask),
        _summary_row('converged', mb_loo, nuts_loo, conv_mask),
        _summary_row('converged + NUTS k̂ <= 0.7', mb_loo, nuts_loo, conv_mask & nuts_k_mask),
    ]
    print('\n=== MB vs NUTS LOO-NLL by subset (positive gap = MB worse) ===')
    print(tabulate(rows, headers='keys', tablefmt='simple'))
    print(
        f'  datasets with k̂ > 0.7 (all):       MB {np.mean(mb_k > 0):.2f}, NUTS {np.mean(nuts_k > 0):.2f}'
    )
    print(
        f'  datasets with k̂ > 0.7 (converged): MB {np.mean(mb_k[conv_mask] > 0):.2f}, NUTS {np.mean(nuts_k[conv_mask] > 0):.2f}'
    )
    print(f'  (NUTS k filter only - MB k retained to avoid cherry-picking)\n')


def print_div_rate_bins(
    mb_loo: np.ndarray,
    nuts_loo: np.ndarray,
    batch: dict,
) -> None:
    div_arr = batch['nuts2_divergences'].numpy()
    n_draws = int(batch['nuts2_draws'].item()) if 'nuts2_draws' in batch else 1000
    div_rate = div_arr.sum(-1) / (div_arr.shape[-1] * n_draws)
    gap = mb_loo - nuts_loo

    thresholds = np.quantile(div_rate, [0, 0.25, 0.5, 0.75, 1.0])
    rows = []
    for i in range(4):
        lo, hi = thresholds[i], thresholds[i + 1]
        m = (div_rate >= lo) & (div_rate <= hi)
        g = gap[m]
        rows.append(
            {
                'div_rate bin': f'[{lo:.4f}, {hi:.4f}]',
                'n': int(m.sum()),
                'NUTS LOO (med)': f'{np.median(nuts_loo[m]):.4f}',
                'Gap med (MB−NUTS)': f'{np.median(g):+.4f}',
            }
        )
    print('=== LOO-NLL gap binned by div_rate (all datasets) ===')
    print(tabulate(rows, headers='keys', tablefmt='simple'))
    print()


def print_k_diagnostics(mb_k: np.ndarray, nuts_k: np.ndarray) -> None:
    print('=== Pareto-k diagnostics (median share of outcomes with k̂ > 0.7) ===')
    print(f'  MB:   {np.median(mb_k):.3f}')
    print(f'  NUTS: {np.median(nuts_k):.3f}')
    print('  (k̂ > 0.7 -> LOO estimate unreliable for that outcome)\n')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    cfg = setup()
    setup_logging(cfg.verbosity)
    set_seed(cfg.seed)

    device = set_device(cfg.device)
    data_path = _data_path(cfg)
    # sortish=False: preserve npz order for nuts_converged alignment
    dl = Dataloader(data_path, batch_size=8, sortish=False, fits=('nuts2',))
    model = _load_model(cfg, device)

    full_batch = dl.full_batch()
    rescale = cfg.rescale

    logger.info('Computing MB samples...')
    proposal_mb = _sample_mb(model, dl, cfg.n_samples, device, rescale)

    logger.info('Building NUTS proposal (subsample=%d)...', cfg.nuts_subsample)
    proposal_nuts = _nuts_proposal(full_batch, rescale, subsample=cfg.nuts_subsample)

    logger.info('Computing MB LOO-NLL...')
    mb_loo, mb_k = compute_loo_nll(proposal_mb, full_batch, cfg.likelihood_family, chunk=cfg.chunk)

    logger.info('Computing NUTS LOO-NLL...')
    nuts_loo, nuts_k = compute_loo_nll(
        proposal_nuts, full_batch, cfg.likelihood_family, chunk=cfg.chunk
    )

    print_mode_comparison(mb_loo, nuts_loo, mb_k, nuts_k, full_batch)
    print_div_rate_bins(mb_loo, nuts_loo, full_batch)
    print_k_diagnostics(mb_k, nuts_k)


if __name__ == '__main__':
    main()
