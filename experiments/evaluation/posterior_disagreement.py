"""
experiments/evaluation/posterior_disagreement.py

Per-dataset MB vs NUTS disagreement analysis on the full test set (no convergence pre-filter).

Outputs:
  1. Top-N most disagreeing datasets with NUTS diagnostics and dataset properties
  2. Spearman correlations: disagreement ~ NUTS quality + dataset properties
     (full set and NUTS-converged subset separately)
  3. Summary binned by div_rate quartile and by d / q

Usage (from repo root):
  uv run python experiments/evaluation/posterior_disagreement.py \\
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
from metabeta.utils.experiments import data_file_path, load_approximator

logger = logging.getLogger('posterior_disagreement')


# ---------------------------------------------------------------------------
# Setup / loading
# ---------------------------------------------------------------------------


def setup() -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser(
        description='Per-dataset MB vs NUTS disagreement analysis',
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument('--checkpoint',    type=str, required=True)
    parser.add_argument('--prefix',        type=str, default='best')
    parser.add_argument('--data_id_valid', type=str)
    parser.add_argument('--n_samples',     type=int, default=512)
    parser.add_argument('--batch_size',    type=int, default=8)
    parser.add_argument('--top_n',         type=int, default=20)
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

    for k in ('n_samples', 'batch_size', 'device', 'verbosity', 'seed', 'data_id_valid', 'top_n'):
        if hasattr(args, k):
            cfg_dict[k] = getattr(args, k)

    return argparse.Namespace(**cfg_dict)


def _data_path(cfg) -> Path:
    data_cfg_train = load_data_config(cfg.data_id)
    assimilate_config(cfg, data_cfg_train)
    data_id = load_data_config(cfg.data_id_valid)['data_id']
    return data_file_path(data_id, 'test')


def _load_test_data(path: Path, batch_size: int) -> Dataloader:
    # sortish=False to preserve npz order (needed to align with raw npz fields)
    return Dataloader(path, batch_size=batch_size, sortish=False, fits=('nuts2',))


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


def _nuts_proposal(batch: dict, rescale: bool) -> Proposal:
    ffx, sigma_rfx = batch['nuts2_ffx'], batch['nuts2_sigma_rfx']
    has_se = 'nuts2_sigma_eps' in batch
    parts_g = [ffx, sigma_rfx] + ([batch['nuts2_sigma_eps'].unsqueeze(-1)] if has_se else [])
    global_samples = torch.cat(parts_g, dim=-1)
    rfx = batch['nuts2_rfx']
    proposed = {
        'global': {'samples': global_samples, 'log_prob': torch.zeros(global_samples.shape[:2])},
        'local': {'samples': rfx, 'log_prob': torch.zeros(rfx.shape[:-1])},
    }
    p = Proposal(proposed, has_sigma_eps=has_se, corr_rfx=batch.get('nuts2_corr_rfx'))
    if rescale:
        p.rescale(batch['sd_y'])
    return p


# ---------------------------------------------------------------------------
# Per-dataset disagreement metrics
# ---------------------------------------------------------------------------


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 5:
        return float('nan')
    x, y = x[valid], y[valid]
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.linalg.norm(rx) * np.linalg.norm(ry)
    return float(np.dot(rx, ry) / denom) if denom > 0 else float('nan')


def per_dataset_stats(
    p_mb: Proposal,
    p_nuts: Proposal,
    batch: dict,
    d_arr: np.ndarray,
    q_arr: np.ndarray,
    r2_arr: np.ndarray,
) -> list[dict]:
    B = p_mb.ffx.shape[0]
    m_arr = batch['m'].numpy()
    n_arr = batch['n'].numpy()

    # NUTS quality
    div_np = batch['nuts2_divergences'].numpy()        # (B, chains)
    n_draws = int(batch['nuts2_draws'].item()) if 'nuts2_draws' in batch else 1000
    div_rate = div_np.sum(-1) / (div_np.shape[-1] * n_draws)

    def _param_stat(key, fn):
        a = batch[key].numpy().copy().astype(float)
        a[a <= 0] = np.nan
        return fn(a, axis=-1)

    max_rhat = _param_stat('nuts2_rhat', np.nanmax)
    min_ess = _param_stat('nuts2_ess', np.nanmin)
    td_sat = batch['nuts2_max_treedepth'].numpy().mean(-1)

    conv_mask = nuts_converged(batch, 'nuts2')

    rows = []
    for b in range(B):
        d_b = int(d_arr[b])
        q_b = int(q_arr[b])
        m_b = int(m_arr[b])

        # Global params: (S, d_b+q_b+1)
        g_mb = torch.cat(
            [
                p_mb.ffx[b, :, :d_b],
                p_mb.sigma_rfx[b, :, :q_b],
                p_mb.sigma_eps[b].unsqueeze(-1),
            ],
            dim=-1,
        )
        g_nuts = torch.cat(
            [
                p_nuts.ffx[b, :, :d_b],
                p_nuts.sigma_rfx[b, :, :q_b],
                p_nuts.sigma_eps[b].unsqueeze(-1),
            ],
            dim=-1,
        )

        mu_mb = g_mb.mean(0).numpy()
        mu_nuts = g_nuts.mean(0).numpy()
        std_mb = g_mb.std(0).numpy().clip(1e-8)
        std_nuts = g_nuts.std(0).numpy().clip(1e-8)

        mean_diff_g = float(np.mean(np.abs(mu_mb - mu_nuts) / std_nuts))
        med_lw_g = float(np.median(np.log(std_mb / std_nuts)))   # log width ratio

        # RFX: (m_b, S, q_b)
        rfx_mb = p_mb.rfx[b, :m_b, :, :q_b].numpy()
        rfx_nuts = p_nuts.rfx[b, :m_b, :, :q_b].numpy()
        mu_rfx_mb = rfx_mb.mean(1).reshape(-1)
        mu_rfx_nuts = rfx_nuts.mean(1).reshape(-1)
        std_rfx_nuts = rfx_nuts.std(1).reshape(-1).clip(1e-8)
        std_rfx_mb = rfx_mb.std(1).reshape(-1).clip(1e-8)

        mean_diff_rfx = float(np.mean(np.abs(mu_rfx_mb - mu_rfx_nuts) / std_rfx_nuts))
        med_lw_rfx = float(np.median(np.log(std_rfx_mb / std_rfx_nuts)))

        rows.append(
            {
                'idx': b,
                'mean_diff_g': mean_diff_g,
                'med_lw_g': med_lw_g,
                'mean_diff_rfx': mean_diff_rfx,
                'med_lw_rfx': med_lw_rfx,
                'div_rate': float(div_rate[b]),
                'max_rhat': float(max_rhat[b]),
                'min_ess': float(min_ess[b]),
                'td_sat': float(td_sat[b]),
                'converged': bool(conv_mask[b]),
                'd': d_b,
                'q': q_b,
                'm': m_b,
                'n': int(n_arr[b]),
                'r2': float(r2_arr[b]),
            }
        )

    return rows


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def print_top_disagreements(rows: list[dict], n: int) -> None:
    top = sorted(rows, key=lambda r: r['mean_diff_g'], reverse=True)[:n]
    headers = [
        'idx',
        'diff_g',
        'lw_g',
        'diff_rfx',
        'div_rate',
        'rhat',
        'ess',
        'td',
        'd',
        'q',
        'm',
        'n',
        'r2',
        'conv',
    ]
    disp = []
    for r in top:
        disp.append(
            [
                r['idx'],
                f"{r['mean_diff_g']:.3f}",
                f"{r['med_lw_g']:+.3f}",
                f"{r['mean_diff_rfx']:.3f}",
                f"{r['div_rate']:.4f}",
                f"{r['max_rhat']:.3f}",
                f"{r['min_ess']:.0f}",
                f"{r['td_sat']:.3f}",
                r['d'],
                r['q'],
                r['m'],
                r['n'],
                f"{r['r2']:.2f}",
                'Y' if r['converged'] else 'N',
            ]
        )
    print(f'\n=== Top {n} datasets by global disagreement (mean |μ_MB−μ_NUTS|/σ_NUTS) ===')
    print(tabulate(disp, headers=headers, tablefmt='simple'))
    print('  lw_g = median log(σ_MB/σ_NUTS); positive = MB wider\n')


def print_correlations(rows: list[dict]) -> None:
    predictors = [
        ('div_rate', 'NUTS divergence rate'),
        ('max_rhat', 'NUTS max R-hat'),
        ('min_ess', 'NUTS min ESS (neg assoc expected)'),
        ('td_sat', 'NUTS treedepth saturation'),
        ('d', 'd (fixed effects)'),
        ('q', 'q (rfx dims)'),
        ('m', 'm (groups)'),
        ('n', 'n (total obs)'),
        ('r2', 'R² (simulated)'),
    ]

    def _table(subset, label):
        y = np.array([r['mean_diff_g'] for r in subset])
        tbl = []
        for key, desc in predictors:
            x = np.array([r[key] for r in subset])
            tbl.append(
                {'Predictor': key, 'Description': desc, 'Spearman r': f'{_spearman(x, y):+.3f}'}
            )
        print(f'\n=== Spearman r with mean_diff_g - {label} (n={len(subset)}) ===')
        print(tabulate(tbl, headers='keys', tablefmt='simple'))

    _table(rows, 'all datasets')
    _table([r for r in rows if r['converged']], 'NUTS-converged subset')
    print()


def print_binned_summary(rows: list[dict]) -> None:
    def _med(vals):
        v = [x for x in vals if np.isfinite(x)]
        return f'{np.median(v):.4f}' if v else 'nan'

    # By NUTS convergence
    conv = [r['mean_diff_g'] for r in rows if r['converged']]
    noconv = [r['mean_diff_g'] for r in rows if not r['converged']]
    print('=== Disagreement by NUTS convergence ===')
    print(
        tabulate(
            [
                {'Group': f'converged     (n={len(conv)})', 'median diff_g': _med(conv)},
                {'Group': f'not converged (n={len(noconv)})', 'median diff_g': _med(noconv)},
            ],
            headers='keys',
            tablefmt='simple',
        )
    )
    print()

    # By div_rate quartile
    all_dr = np.array([r['div_rate'] for r in rows])
    thresholds = np.quantile(all_dr, [0, 0.25, 0.5, 0.75, 1.0])
    bin_rows = []
    for i in range(4):
        lo, hi = thresholds[i], thresholds[i + 1]
        subset = [r['mean_diff_g'] for r in rows if lo <= r['div_rate'] <= hi]
        bin_rows.append(
            {
                'div_rate bin': f'[{lo:.4f}, {hi:.4f}]',
                'n': len(subset),
                'median diff_g': _med(subset),
            }
        )
    print('=== Disagreement by div_rate quartile ===')
    print(tabulate(bin_rows, headers='keys', tablefmt='simple'))
    print()

    # By d and q
    for dim, label in [('d', 'fixed effects'), ('q', 'rfx dims')]:
        vals = sorted(set(r[dim] for r in rows))
        tbl = [
            {
                'd' if dim == 'd' else 'q': v,
                'n': sum(1 for r in rows if r[dim] == v),
                'median diff_g': _med([r['mean_diff_g'] for r in rows if r[dim] == v]),
            }
            for v in vals
        ]
        print(f'=== Disagreement by {dim} ({label}) ===')
        print(tabulate(tbl, headers='keys', tablefmt='simple'))
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    cfg = setup()
    setup_logging(cfg.verbosity)
    set_seed(cfg.seed)

    device = set_device(cfg.device)
    data_path = _data_path(cfg)
    dl = _load_test_data(data_path, cfg.batch_size)
    model = _load_model(cfg, device)

    # Extra fields not loaded by Dataloader - read directly in npz order (sortish=False)
    raw = np.load(data_path, allow_pickle=True)
    d_arr = raw['d'].astype(int)
    q_arr = raw['q'].astype(int)
    r2_arr = raw['r_squared'].astype(float) if 'r_squared' in raw else np.full(len(d_arr), np.nan)

    full_batch = dl.full_batch()
    proposal_mb = _sample_mb(model, dl, cfg.n_samples, device, cfg.rescale)
    proposal_nuts = _nuts_proposal(full_batch, cfg.rescale)

    rows = per_dataset_stats(proposal_mb, proposal_nuts, full_batch, d_arr, q_arr, r2_arr)

    print_top_disagreements(rows, cfg.top_n)
    print_correlations(rows)
    print_binned_summary(rows)


if __name__ == '__main__':
    main()
