"""Pre-compute and cache analytical fit summaries (NUTS / ADVI / Laplace).

Run once after fitting is complete, before submitting training jobs.
All training runs on the same validation dataset will then load the cache
immediately instead of recomputing it (and racing to write it) on startup.

Fits live in one file per method, ``{partition}.{method}.npz`` next to ``{partition}.npz``
(see ``metabeta.utils.fits``); methods without a fit file are skipped.

Usage (from repo root):
    uv run python metabeta/evaluation/cache.py --data_id small-n-sampled --partition valid
    uv run python metabeta/evaluation/cache.py --data_id small-n-sampled --partition test
"""

import argparse
import logging
from pathlib import Path

import torch
from tqdm import tqdm

from metabeta.utils.config import load_data_config
from metabeta.utils.dataloader import Dataloader
from metabeta.utils.evaluation import AggregatedMetrics, EvaluationSummary, PerDatasetMetrics
from metabeta.utils.fits import FIT_TAGS, fit_path
from metabeta.utils.results import Proposal
from metabeta.utils.preprocessing import rescale_data
from metabeta.utils.regularization import corr_to_lower
from metabeta.evaluation.point import get_correlation, get_rmse
from metabeta.evaluation.intervals import get_coverage_errors
from metabeta.evaluation.summary import (
    _average_over_alpha,
    _rfx_joint_ranks,
    _rfx_ranks_to_calibration,
    get_summary,
    summary_table,
)

logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
logger = logging.getLogger(__name__)

DIR = Path(__file__).resolve().parent

# Datasets per mini-batch. Sortish sampling keeps max(m) and max(n_i) tight
# within each batch, so NUTS rfx tensors stay in the (batch, m_batch, s, q)
# regime rather than exploding to (all_datasets, m_global_max, s, q).
_BATCH_SIZE = 16


# fmt: off
def setup() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Cache analytical fit summaries.')
    parser.add_argument('--data_id', type=str, required=True,
                        help='Dataset ID (e.g. small-n-sampled)')
    parser.add_argument('--partition', choices=['valid', 'test'], required=True,
                        help='Partition to cache: valid or test')
    parser.add_argument('--force', action='store_true',
                        help='Recompute even if a valid cache already exists')
    parser.add_argument('--methods', type=str, default='nuts,advi1,pathfinder1,laplace',
                        help=f'Comma-separated fit tags to cache, any of {",".join(FIT_TAGS)} (default: the four competitors)')
    return parser.parse_args()
# fmt: on


def _parse_methods(methods: str) -> tuple[str, ...]:
    valid = set(FIT_TAGS)
    parsed = tuple(method.strip().lower() for method in methods.split(',') if method.strip())
    unknown = sorted(set(parsed) - valid)
    if unknown:
        raise ValueError(f'unknown cache method(s): {unknown}; valid: {sorted(valid)}')
    if not parsed:
        raise ValueError('at least one cache method is required')
    return parsed


def _build_proposal(
    batch: dict,
    method: str,
    d_corr: int,
) -> Proposal:
    samples_g = [batch[f'{method}_ffx'], batch[f'{method}_sigma_rfx']]
    has_sigma_eps = f'{method}_sigma_eps' in batch
    if has_sigma_eps:
        samples_g.append(batch[f'{method}_sigma_eps'].unsqueeze(-1))
    corr = batch.get(f'{method}_corr_rfx')
    if d_corr > 0 and corr is not None:
        samples_g.append(corr_to_lower(corr))
    elif d_corr > 0:
        logger.warning('%s: corr_rfx missing, padding zeros for d_corr=%d', method, d_corr)
        samples_g.append(samples_g[0].new_zeros(*samples_g[0].shape[:-1], d_corr))
    proposal = Proposal(
        {
            'global': {'samples': torch.cat(samples_g, dim=-1)},
            'local': {'samples': batch[f'{method}_rfx']},
        },
        has_sigma_eps=has_sigma_eps,
        d_corr=d_corr,
    )
    if f'{method}_duration' in batch:
        proposal.tpd = batch[f'{method}_duration'].mean().item()
    return proposal


def _fit_batch_mask(batch: dict[str, torch.Tensor], method: str) -> torch.Tensor:
    failed_key = f'{method}_failed'
    if failed_key not in batch:
        return torch.ones(batch['y'].shape[0], dtype=torch.bool, device=batch['y'].device)
    return ~batch[failed_key].bool()


def _subset_batch(batch: dict[str, torch.Tensor], mask: torch.Tensor) -> dict[str, torch.Tensor]:
    batch_size = batch['y'].shape[0]
    return {
        key: value[mask] if torch.is_tensor(value) and value.shape[:1] == (batch_size,) else value
        for key, value in batch.items()
    }


def _small_data(data: dict) -> dict:
    """Extract only the parameter + mask tensors needed for corr/nrmse (no X/y/Z)."""
    keep = (
        'ffx',
        'rfx',
        'sigma_rfx',
        'sigma_eps',
        'corr_rfx',
        'mask_d',
        'mask_q',
        'mask_m',
        'mask_mq',
        'mask_corr',
        'ns',
    )
    return {k: data[k] for k in keep if k in data}


def _pad_m(t: torch.Tensor, target_m: int) -> torch.Tensor:
    """Pad the m-dimension of t to target_m.

    Convention: m is the last dim for 2-D tensors (b, m) and the second-to-last
    for 3-D tensors (b, m, q).
    """
    m_dim = -1 if t.dim() == 2 else -2
    pad = target_m - t.shape[m_dim]
    if pad == 0:
        return t
    pad_shape = list(t.shape)
    pad_shape[m_dim] = pad
    return torch.cat([t, t.new_zeros(pad_shape)], dim=m_dim)


def _cat_small_data(small_data_list: list[dict]) -> dict:
    """Concatenate per-batch small-data dicts, padding m-dim tensors to global max_m."""
    m_dim_keys = {'rfx', 'mask_m', 'mask_mq', 'ns'}
    global_m = max(sd['rfx'].shape[-2] for sd in small_data_list if 'rfx' in sd)
    out = {}
    for key in small_data_list[0]:
        parts = [sd[key] for sd in small_data_list]
        if key in m_dim_keys:
            parts = [_pad_m(p, global_m) for p in parts]
        out[key] = torch.cat(parts, dim=0)
    return out


def _cat_estimates(estimates_list: list[dict]) -> dict:
    """Concatenate per-batch estimates dicts, padding rfx to global max_m."""
    global_m = max(e['rfx'].shape[-2] for e in estimates_list if 'rfx' in e)
    out = {}
    for key in estimates_list[0]:
        parts = [e[key] for e in estimates_list]
        if key == 'rfx':
            parts = [_pad_m(p, global_m) for p in parts]
        out[key] = torch.cat(parts, dim=0)
    return out


def _active_count(small_data: dict, key: str, batch_size: int) -> torch.Tensor:
    """Per-dimension active count used by get_atomic_coverage for the given parameter key."""
    if key == 'ffx':
        return small_data['mask_d'].float().sum(0)          # (d,)
    elif key == 'sigma_rfx':
        return small_data['mask_q'].float().sum(0)          # (q,)
    elif key == 'rfx':
        return small_data['mask_mq'].float().sum((0, 1))    # (q,)  group_weighted
    elif key == 'corr_rfx':
        return small_data['mask_corr'].float().sum(0)       # (d_corr,)
    else:
        return torch.tensor([float(batch_size)])            # sigma_eps: all active


def _merge_coverage(
    coverage_list: list[dict],
    small_data_list: list[dict],
    batch_sizes: list[int],
) -> dict:
    """Merge per-batch coverage dicts, weighting by per-dimension active count."""
    alphas = list(coverage_list[0].keys())
    out: dict = {}
    for alpha in alphas:
        out[alpha] = {}
        for key in coverage_list[0][alpha]:
            nums, dens = [], []
            for cov_d, sd, b in zip(coverage_list, small_data_list, batch_sizes):
                cov = cov_d[alpha][key]
                n = _active_count(sd, key, b)
                nums.append(n * torch.nan_to_num(cov, nan=0.0))
                dens.append(n)
            total_n = sum(dens)
            total_num = sum(nums)
            out[alpha][key] = torch.where(
                total_n > 0,
                total_num / total_n.clamp_min(1.0),
                torch.zeros_like(total_num),
            )
    return out


def _merge_summaries(
    partials: list[EvaluationSummary],
    small_data_list: list[dict],
    batch_sizes: list[int],
    dataset_indices: list[torch.Tensor],
    likelihood_family: int,
    all_rfx_ranks: list[float],
) -> EvaluationSummary:
    total = sum(batch_sizes)
    order_idx = torch.cat(dataset_indices).long()
    if order_idx.numel() != total:
        raise ValueError('dataset index count does not match merged summary size')
    restore_idx = torch.argsort(order_idx)

    # --- per-dataset fields: concatenate ---
    def _cat1(fn):
        parts = [fn(p.per_dataset) for p in partials]
        return None if parts[0] is None else torch.cat(parts)[restore_idx]

    def _cat2(fn):
        parts = [fn(p.per_dataset) for p in partials]
        return None if parts[0] is None else torch.cat(parts, dim=-1)[:, restore_idx]

    per_dataset = PerDatasetMetrics(
        posterior_nll=torch.cat([p.per_dataset.posterior_nll for p in partials])[restore_idx],
        loo_nll=_cat1(lambda p: p.loo_nll),
        loo_pareto_k=_cat1(lambda p: p.loo_pareto_k),
        pp_fit=_cat1(lambda p: p.pp_fit),
        pp_cov_coverage=_cat2(lambda p: p.pp_cov_coverage),
        pp_cov_width=_cat2(lambda p: p.pp_cov_width),
        sample_efficiency=_cat1(lambda p: p.sample_efficiency),
        pareto_k=_cat1(lambda p: p.pareto_k),
        prior_nll=_cat1(lambda p: p.prior_nll),
    )

    # --- aggregated: recompute corr/nrmse from pooled data; average the rest ---
    all_estimates = _cat_estimates([p.aggregated.estimates for p in partials])
    all_small = _cat_small_data(small_data_list)
    all_estimates = {key: value[restore_idx] for key, value in all_estimates.items()}
    all_small = {
        key: value[restore_idx] if torch.is_tensor(value) and value.shape[0] == total else value
        for key, value in all_small.items()
    }
    corr = get_correlation(all_estimates, all_small)
    nrmse = get_rmse(all_estimates, all_small, normalize=True)

    coverage = _merge_coverage(
        [p.aggregated.coverage for p in partials], small_data_list, batch_sizes
    )
    coverage_error = get_coverage_errors(coverage, log_ratio=False)
    log_coverage_ratio = get_coverage_errors(coverage, log_ratio=True)

    rfx_joint_ece, rfx_joint_eace = (
        _rfx_ranks_to_calibration(all_rfx_ranks) if all_rfx_ranks else (None, None)
    )

    aggregated = AggregatedMetrics(
        corr=corr,
        nrmse=nrmse,
        coverage=coverage,
        ece=_average_over_alpha(coverage_error),
        eace=_average_over_alpha(coverage_error, absolute=True),
        lcr=_average_over_alpha(log_coverage_ratio),
        abs_lcr=_average_over_alpha(log_coverage_ratio, absolute=True),
        estimates=all_estimates,
        rfx_joint_ece=rfx_joint_ece,
        rfx_joint_eace=rfx_joint_eace,
    )

    tpd_pairs = [(batch_sizes[i], p.tpd) for i, p in enumerate(partials) if p.tpd is not None]
    tpd_total = sum(w for w, _ in tpd_pairs)
    tpd = sum(w * v for w, v in tpd_pairs) / tpd_total if tpd_pairs else None

    return EvaluationSummary(per_dataset=per_dataset, aggregated=aggregated, tpd=tpd)


def _cache(
    dl: Dataloader,
    method: str,
    cache_path: Path,
    likelihood_family: int,
    rescale: bool,
    d_corr: int,
    force: bool,
    fit_path: Path,
) -> None:
    if not force and cache_path.exists():
        if cache_path.stat().st_mtime >= fit_path.stat().st_mtime:
            logger.info('Cache is up to date: %s', cache_path)
            try:
                summary = EvaluationSummary.load(cache_path)
                print(f'\n{method} ({fit_path.stem}):\n{summary_table(summary, likelihood_family)}')
                return
            except Exception as e:
                logger.warning('Cache unreadable (%s), recomputing.', e)

    n_total = len(dl.dataset)
    partials: list[EvaluationSummary] = []
    small_data_list: list[dict] = []
    batch_sizes: list[int] = []
    dataset_indices: list[torch.Tensor] = []
    all_rfx_ranks: list[float] = []

    with tqdm(total=n_total, desc=method, unit='ds') as pbar:
        for batch in dl:
            b = batch['y'].shape[0]
            mask = _fit_batch_mask(batch, method)
            n_ok = int(mask.sum().item())
            if n_ok == 0:
                pbar.update(b)
                continue
            batch = _subset_batch(batch, mask)
            dataset_indices.append(batch['_idx'].cpu())

            proposal = _build_proposal(batch, method, d_corr)
            batch_for_summary = batch
            if rescale:
                proposal.rescale(batch['sd_y'])
                batch_for_summary = rescale_data(batch)

            partial = get_summary(proposal, batch_for_summary, likelihood_family=likelihood_family)
            all_rfx_ranks.extend(_rfx_joint_ranks(proposal, batch_for_summary))
            partials.append(partial)
            small_data_list.append(_small_data(batch_for_summary))
            batch_sizes.append(n_ok)

            del batch, proposal, batch_for_summary, partial
            pbar.update(b)

    if not partials:
        logger.warning('%s: no successful fits in %s, skipping.', method, fit_path.name)
        return

    print(f'  [{method}] merging ...')
    summary = _merge_summaries(
        partials, small_data_list, batch_sizes, dataset_indices, likelihood_family, all_rfx_ranks
    )
    summary.save(cache_path)
    logger.info('Saved: %s', cache_path)
    print(f'\n{method} ({fit_path.stem}):\n{summary_table(summary, likelihood_family)}')


def main() -> None:
    args = setup()
    data_cfg = load_data_config(args.data_id)

    data_dir = Path(DIR, '..', 'outputs', 'data', args.data_id)
    max_d = data_cfg['max_d']
    max_q = data_cfg['max_q']
    likelihood_family = data_cfg['likelihood_family']
    rescale = likelihood_family == 0
    d_corr = max_q * (max_q - 1) // 2 if max_q >= 2 else 0

    data_path = data_dir / f'{args.partition}.npz'
    for method in _parse_methods(args.methods):
        fit_file = fit_path(data_path, method)
        if not fit_file.exists():
            logger.info('%s: %s not found, skipping.', method, fit_file.name)
            continue
        logger.info('Loading %s with %s fits', data_path, method)
        dl = Dataloader(
            data_path,
            batch_size=_BATCH_SIZE,
            sortish=True,
            max_d=max_d,
            max_q=max_q,
            fits=(method,),
        )
        cache_path = data_dir / f'summary_{args.partition}_{method}.pt'
        _cache(dl, method, cache_path, likelihood_family, rescale, d_corr, args.force, fit_file)


if __name__ == '__main__':
    main()
