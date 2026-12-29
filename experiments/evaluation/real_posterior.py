"""
experiments/evaluation/real_posterior.py - Posterior comparison on real data: MB, ADVI and PF vs NUTS.

Evaluates a model checkpoint on the pre-generated real-data test batch at
outputs/data/{size}-{fam}-real/test.npz (reference and competitor fits in its siblings
test.nuts2.npz, test.advi1.npz and test.pathfinder1.npz), comparing the MB, ADVI and
Pathfinder (PF) posteriors against the NUTS reference (``nuts2``, the top of the budget
ladder).  Since there
are no ground-truth parameters, all metrics are relative to NUTS; only the datasets
on which the reference converged are included.

Optionally layers post-hoc refinements on the raw MB flow posterior (extra
``MB+<method>`` rows), using the same samplers as experiments/posthoc/ablation.py.
The SNIS/Laplace families keep their PSIS-smoothed IS weights and the comparison
metrics are weight-aware (IMH returns an equal-weight chain); see refine_proposal.
The method(s) come from ``--methods`` or, if omitted, the per-family default in
metabeta/configs/presets.yaml (imhMarginal+moves for Normal); pass ``--methods`` with no
values for raw MB only.

Metrics (median ± MAD over datasets; metabeta.evaluation.scores.agreement, from BayesVet):
  r          - Pearson r of posterior means (method vs NUTS), pooled active params
  σ-ratio    - per-dataset median(std_method / std_NUTS) across active params
  PIT dist.  - per-dataset median of BayesVet's PIT distance (NUTS draws' PITs under the
               method's marginal vs the uniform) across active params
  ΔNLL       - LOO-NLL(method) − LOO-NLL(NUTS), per dataset
  Δtime (s)  - tpd(method) − tpd(NUTS), seconds per dataset, timed as in the oracle runtime
               tables: NUTS is the escalating composite (``nuts``: cheapest converged level,
               wall time of every level tried), MB the batch-of-1 latency cached by
               runtimes.py (``--ds_type real``); the accuracy reference stays ``nuts2``

r, σ-ratio and PIT distance pool all active entries of a dataset, so with many groups the group
effects dominate them. ``real_<run>_<data_id>_per_dataset.npz`` keeps every per-dataset value,
pooled and per parameter block (ffx, sigma_rfx, sigma_eps, rfx), for subset analyses, and with
them rank-MAD and W1. Its
``NUTS-null/...`` entries hold the same scores of the reference against itself, half of its four
chains against the other half (scores.chain_split_null), the null that MB's scores are judged by,
and ``<method>/split/...`` each method's scores against the null's reference halves
(scores.split_agreement), which face a reference of the null's size.

Usage (from repo root):
    uv run python experiments/evaluation/real_posterior.py --checkpoint PATH
    uv run python experiments/evaluation/real_posterior.py --checkpoint PATH --prefix best --n_samples 512
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from tabulate import tabulate

from metabeta.evaluation import scores
from metabeta.evaluation.point import point_estimate
from metabeta.models.approximator import Approximator
from metabeta.utils.dataloader import Collection, collate_grouped, subset_batch
from metabeta.utils.evaluation import nuts_converged, subset_proposal
from metabeta.utils.fits import REFERENCE_TAG, load_fits
from metabeta.utils.results import Proposal
from metabeta.utils.device import set_device
from metabeta.utils.logger import setup_logging
from metabeta.utils.preprocessing import rescale_data
from metabeta.utils.sampling import set_seed
from metabeta.utils.experiments import DATA_DIR, RESULTS_DIR
from metabeta.utils.posterior_eval import (
    FAM_LETTER,
    SUPPORTED_METHODS,
    fit2proposal,
    fit_batch_mask,
    load_model,
    load_or_compute_summary,
    load_or_refine,
    load_or_sample_mb,
    posthoc_defaults,
    valid_methods,
)

# sibling experiment script (this directory is sys.path[0] at run time)
from runtimes import cache_path as latency_cache_path, load_cache as load_latency_cache

OUT_DIR = RESULTS_DIR
SECONDARY = (('ADVI', 'advi1'), ('PF', 'pathfinder1'))  # competitors scored against the reference
TIMING_TAG = 'nuts'  # NUTS wall time: the escalating composite, as in the oracle runtime tables

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI


def setup() -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser(
        description='Real-data posterior comparison: MB and ADVI vs NUTS',
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument('--checkpoint',       type=str, required=True)
    parser.add_argument('--prefix',           type=str, default='latest')
    parser.add_argument('--device',           type=str, default='cpu')
    parser.add_argument('--n_samples',        type=int, default=1000)
    parser.add_argument('--batch_size',       type=int, default=8)
    parser.add_argument('--summary_chunk_size', type=int, default=4,
                        help='Datasets per predictive/LOO summary chunk; lower to bound peak '
                             'memory (NUTS s=8000 tensors are large). Try 1-2 for large/huge.')
    parser.add_argument('--seed',             type=int, default=0)
    parser.add_argument('--outdir',           type=str, default=str(OUT_DIR))
    parser.add_argument('--verbosity',        type=int, default=1)
    parser.add_argument('--data_ids',         type=str, nargs='+', default=None,
                        help='Data IDs to evaluate (default: small/medium/large/huge-{fam}-real)')
    parser.add_argument('--decimals',         type=int, default=2,
                        help='Decimal places in table cells (default: 2)')
    parser.add_argument('--rescale',          action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--warmup',           action=argparse.BooleanOptionalAction, default=True,
                        help='Untimed 1-sample MB warm-up before timed sampling (default: true)')
    parser.add_argument('--latency',          action=argparse.BooleanOptionalAction, default=True,
                        help='MB times from the batch-of-1 latency cache of runtimes.py (default: '
                             'true; fails if a dataset is missing). --no-latency uses the batched '
                             'sampling time of this run instead.')
    parser.add_argument('--methods',          type=str, nargs='*', default=None,
                        choices=list(SUPPORTED_METHODS),
                        help='Post-hoc refinement methods to run on top of raw MB, evaluated '
                             'as extra rows vs NUTS. Default: the family preset in presets.yaml '
                             '(imhMarginal+moves for Normal). Pass an empty list to run raw MB only.')
    # fmt: on
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Per-dataset posterior comparison metrics


def _masks(
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Returns (mask_d, mask_q, group_mask) of shapes (B,max_d), (B,max_q), (B,max_m)."""
    return (
        batch.get('mask_d'),
        batch.get('mask_q'),
        batch['mask_n'].any(-1),
    )


def _wmean1d(x: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
    """Weighted mean of a (B, S) tensor over the sample axis (uniform if w is None)."""
    return x.mean(-1) if w is None else (x * w).sum(-1)


def _weighted_mean(p: Proposal) -> dict[str, torch.Tensor]:
    """Per-param posterior means for the whole batch, honouring p.weights.

    Reuses evaluation.point.point_estimate (softmax IS weights sum to 1; falls back to a
    plain mean when p.weights is None, so raw MB / ADVI / NUTS / IMH rows are unchanged).
    """
    w = p.weights
    out = {
        'ffx': point_estimate(p.ffx, w, 'mean'),  # (B, d)
        'sigma_rfx': point_estimate(p.sigma_rfx, w, 'mean'),  # (B, q)
        'rfx': point_estimate(p.rfx, w, 'mean'),  # (B, m, q)
    }
    if p.has_sigma_eps:
        out['sigma_eps'] = _wmean1d(p.sigma_eps, w)  # (B,)
    return out


def _weighted_std(p: Proposal) -> dict[str, torch.Tensor]:
    """Per-param posterior std for the whole batch, honouring p.weights.

    Reuses evaluation.point.point_estimate(..., 'std') (uniform -> population std, so raw
    MB / ADVI / NUTS / IMH rows are unchanged).
    """
    w = p.weights
    out = {
        'ffx': point_estimate(p.ffx, w, 'std'),
        'sigma_rfx': point_estimate(p.sigma_rfx, w, 'std'),
        'rfx': point_estimate(p.rfx, w, 'std'),
    }
    if p.has_sigma_eps:
        m1 = _wmean1d(p.sigma_eps, w)
        m2 = _wmean1d(p.sigma_eps.square(), w)
        out['sigma_eps'] = (m2 - m1.square()).clamp_min(0.0).sqrt()  # (B,)
    return out


# ---------------------------------------------------------------------------
# Row assembly


def _median_mad(arr: np.ndarray | None) -> tuple[float, float] | None:
    """Median and unscaled median absolute deviation, NaNs ignored."""
    if arr is None:
        return None
    a = arr[~np.isnan(arr)]
    if len(a) == 0:
        return (float('nan'), float('nan'))
    median = float(np.median(a))
    mad = float(np.median(np.abs(a - median)))
    return (median, mad)


def _mean_std(arr: np.ndarray | None) -> tuple[float, float] | None:
    """Mean and Bessel-corrected std, NaNs ignored."""
    if arr is None:
        return None
    a = arr[~np.isnan(arr)]
    if len(a) == 0:
        return (float('nan'), float('nan'))
    return (float(np.mean(a)), float(np.std(a, ddof=1)) if len(a) > 1 else 0.0)


# Statistic name -> function. All metrics here are one value per dataset with heavy tails,
# so the primary (paper) statistic is median ± MAD; mean ± std is written alongside.
STATS = {'median ± MAD': _median_mad, 'mean ± std': _mean_std}
PRIMARY_STAT = 'median ± MAD'


def _build_row(
    label: str,
    r: np.ndarray,
    sigma_ratio: np.ndarray,
    pit_distance: np.ndarray,
    delta_nll: np.ndarray,
    delta_tpd: np.ndarray | None,
) -> dict:
    values = {
        'r': r,
        'sigma_ratio': sigma_ratio,
        'pit_distance': pit_distance,
        'delta_nll': delta_nll,
        'delta_tpd': delta_tpd,
    }
    row: dict = {'method': label, 'stats': {}}
    for name, fn in STATS.items():
        row['stats'][name] = {k: fn(v) for k, v in values.items()}
    row.update(row['stats'][PRIMARY_STAT])
    return row


# ---------------------------------------------------------------------------
# Main evaluation


def load_latencies(
    data_path: Path,
    ckpt_dir: Path,
    prefix: str,
    n_samples: int,
    seed: int,
    device: torch.device,
    mask: np.ndarray,
    tag: str,
) -> torch.Tensor:
    """Batch-of-1 latencies of ``tag`` (runtimes.py cache) for the datasets in ``mask``."""
    path = latency_cache_path(data_path, ckpt_dir, prefix, n_samples, seed, device)
    cache = load_latency_cache(path, data_path, ckpt_dir, prefix)
    keys = [f'{tag}:{i}' for i in np.flatnonzero(mask)]
    missing = [k for k in keys if k not in cache]
    if missing:
        raise KeyError(
            f'{len(missing)} / {len(keys)} {tag!r} latencies missing from {path}; run '
            f'experiments/evaluation/runtimes.py --ds_type real --device {device.type} '
            f'--n_samples {n_samples} for this family, or pass --no-latency'
        )
    return torch.tensor([cache[k] for k in keys], dtype=torch.float64)


def evaluate_real(
    model: Approximator,
    data_path: Path,
    max_d: int,
    max_q: int,
    lf: int,
    n_samples: int,
    batch_size: int,
    device: torch.device,
    rescale: bool,
    ckpt_dir: Path,
    prefix: str,
    seed: int,
    methods: list[str],
    summary_chunk_size: int = 4,
    warmup: bool = True,
    latency: bool = True,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    """The table rows of MB, its refinements and the competitors against NUTS, and the per-dataset
    chain-split null of NUTS (see save_per_dataset)."""
    col = Collection(
        data_path,
        permute=False,
        max_d=max_d,
        max_q=max_q,
        fits=(REFERENCE_TAG, *dict(SECONDARY).values()),
    )
    B_total = len(col)
    batch = collate_grouped([col[i] for i in range(B_total)])
    # precomputed analytical stats (beta_est/BLUPs from precompute.py) let MB sampling reuse
    # the MAP statistics instead of recomputing glmm() live (matching evaluate.py)
    if 'stats' not in batch:
        logger.warning(
            'No precomputed stats for %s - MB sampling recomputes glmm() live (slower). '
            'Run metabeta/analytical/precompute.py for this data_id/partition.',
            data_path.parent.name,
        )

    # Restrict to the datasets on which the NUTS reference converged
    conv_mask = nuts_converged(batch, REFERENCE_TAG)
    n_conv = int(conv_mask.sum())
    logger.info('%s converged: %d / %d', REFERENCE_TAG, n_conv, B_total)
    if n_conv == 0:
        logger.warning('No converged datasets; aborting.')
        return [], {}
    batch = subset_batch(batch, conv_mask)

    B = batch['X'].shape[0]

    # Full-test-file masks used to key the per-method summary caches:
    #   MB/NUTS cover the converged subset; ADVI and PF additionally require a successful fit.
    conv_full = conv_mask

    # competitor subsets (some fits may have failed): label -> (mask, batch, full mask)
    secondary: dict[str, tuple[np.ndarray, dict | None, np.ndarray]] = {}
    for label, tag in SECONDARY:
        mask = fit_batch_mask(batch, tag)
        n_ok = int(mask.sum())
        logger.info('%s available: %d / %d', label, n_ok, B)
        full = conv_full.copy()
        full[conv_full] = mask
        secondary[label] = (mask, subset_batch(batch, mask) if n_ok > 0 else None, full)

    # Inference
    proposal_mb, mb_tpd_arr = load_or_sample_mb(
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
        warmup=warmup,
    )
    rs = f'rs{int(rescale)}'
    if latency:
        mb_tpd_arr = load_latencies(
            data_path, ckpt_dir, prefix, n_samples, seed, device, conv_mask, 'flow'
        )
    proposal_nuts = fit2proposal(batch, REFERENCE_TAG)
    proposals_sec = {
        label: fit2proposal(secondary[label][1], tag) if secondary[label][1] is not None else None
        for label, tag in SECONDARY
    }

    # Rescale all to original data space before metric computation
    if rescale:
        proposal_mb.rescale(batch['sd_y'])
        proposal_nuts.rescale(batch['sd_y'])
        for label, (mask, sub, full) in secondary.items():
            if sub is not None:
                proposals_sec[label].rescale(sub['sd_y'])
                secondary[label] = (mask, rescale_data(sub), full)
        batch = rescale_data(batch)

    # LOO-NLL via get_summary (cached); NRMSE/corr will be NaN since real data has no ground truth
    summary_mb = load_or_compute_summary(
        proposal_mb,
        batch,
        data_path,
        'mb',
        conv_full,
        lf,
        rescale,
        ckpt_dir=ckpt_dir,
        prefix=prefix,
        n_samples=n_samples,
        seed=seed,
        summary_chunk_size=summary_chunk_size,
    )
    summary_nuts = load_or_compute_summary(
        proposal_nuts,
        batch,
        data_path,
        REFERENCE_TAG,
        conv_full,
        lf,
        rescale,
        summary_chunk_size=summary_chunk_size,
    )
    summaries_sec = {
        label: load_or_compute_summary(
            proposals_sec[label],
            secondary[label][1],
            data_path,
            tag,
            secondary[label][2],
            lf,
            rescale,
            summary_chunk_size=summary_chunk_size,
        )
        if proposals_sec[label] is not None
        else None
        for label, tag in SECONDARY
    }

    # Post-hoc refinements layered on the raw MB posterior (evaluated vs the full NUTS ref).
    # (label, proposal, batch, tpd_arr, summary) tuples appended between MB and the competitors.
    refined_specs: list[tuple] = []
    for method in valid_methods(methods, lf):
        logger.info('Refining MB with %s', method)
        p_ref, refine_s = load_or_refine(
            method,
            proposal_mb,
            batch,
            data_path,
            ckpt_dir,
            prefix,
            n_samples,
            seed,
            lf,
            rescale,
            conv_mask,
            batch_size,
            device=device,
        )
        summary_ref = load_or_compute_summary(
            p_ref,
            batch,
            data_path,
            method,
            conv_full,
            lf,
            rescale,
            ckpt_dir=ckpt_dir,
            prefix=prefix,
            n_samples=n_samples,
            seed=seed,
            summary_chunk_size=summary_chunk_size,
        )
        if latency:
            # runtimes.py times the full default pipeline (global pass + refinement)
            tpd_ref = load_latencies(
                data_path,
                ckpt_dir,
                prefix,
                n_samples,
                seed,
                device,
                conv_mask,
                f'mb_{method}_{rs}',
            )
        else:
            # refinement runs on top of MB, so its cost adds to the MB per-dataset time
            tpd_ref = mb_tpd_arr + refine_s / B
        refined_specs.append((f'MB+{method}', p_ref, batch, tpd_ref, summary_ref))

    timing = load_fits(data_path, TIMING_TAG, keys=(f'{TIMING_TAG}_duration',))
    nuts_tpd_arr = torch.as_tensor(
        np.asarray(timing[f'{TIMING_TAG}_duration'], dtype=np.float64).reshape(-1)[conv_mask]
    )

    rows: list[dict] = []

    method_specs = (
        [('MB', proposal_mb, batch, mb_tpd_arr, summary_mb)]
        + refined_specs
        + [
            (
                label,
                proposals_sec[label],
                secondary[label][1],
                secondary[label][1].get(f'{tag}_duration')
                if secondary[label][1] is not None
                else None,
                summaries_sec[label],
            )
            for label, tag in SECONDARY
        ]
    )

    for label, p_method, batch_sub, tpd_arr, summary in method_specs:
        if p_method is None or summary is None:
            continue

        # NUTS references restricted to this method's subset (competitors may have failed fits)
        sub_mask = secondary[label][0] if label in secondary else None
        nuts_loo = summary_nuts.per_dataset.loo_nll
        if sub_mask is None:
            p_nuts_ref, nuts_nll, nuts_tpd = proposal_nuts, nuts_loo, nuts_tpd_arr
        else:
            mask_t = torch.from_numpy(sub_mask)
            p_nuts_ref = subset_proposal(proposal_nuts, sub_mask)
            nuts_nll = nuts_loo[mask_t]
            nuts_tpd = nuts_tpd_arr[mask_t]

        delta_tpd: np.ndarray | None = None
        if tpd_arr is not None:
            delta_tpd = (tpd_arr.float() - nuts_tpd.float()).numpy()

        agreement = scores.agreement(p_method, p_nuts_ref, batch_sub)
        split = scores.split_agreement(p_method, p_nuts_ref, batch_sub)
        pooled = agreement.pop('all')
        values = {
            'r': pooled['r'],
            'sigma_ratio': pooled['sigma_ratio'],
            'pit_distance': pooled['pit_distance'],
            'delta_nll': (summary.per_dataset.loo_nll - nuts_nll).float().numpy(),
        }
        row = _build_row(label=label, delta_tpd=delta_tpd, **values)
        # per-dataset values, keyed by the dataset's index in test.npz, for subset analyses
        row['per_dataset'] = {
            'index': np.flatnonzero(secondary[label][2] if label in secondary else conv_full),
            **values,
            'rank_mad': pooled['rank_mad'],
            'w1_distance': pooled['w1_distance'],
            **{f'{k}/{m}': v for k, metrics in agreement.items() for m, v in metrics.items()},
            **_split_keys(split),
        }
        rows.append(row)

    null = scores.chain_split_null(proposal_nuts, batch)
    pooled = null.pop('all')
    null_per_dataset = {
        'index': np.flatnonzero(conv_full),
        **pooled,
        **{f'{k}/{m}': v for k, metrics in null.items() for m, v in metrics.items()},
    }
    return rows, null_per_dataset


# ---------------------------------------------------------------------------
# Table output

METRICS = ['r', 'sigma_ratio', 'pit_distance', 'delta_nll', 'delta_tpd']

HEADERS_MD = ['method', 'r ↑', 'σ-ratio -> 1', 'PIT dist. ↓', 'ΔLOO-NLL ↓', 'Δtime ↓']

HEADERS_TEX = [
    r'$\mathrm{model}$',
    r'$r$',
    r'$\sigma\text{-ratio}$',
    r'$\mathrm{PIT\ dist.}$',
    r'$\Delta\mathrm{LOO\text{-}NLL}$',
    r'$\Delta\mathrm{time}$',
]


def _fmt_md(val: tuple[float, float] | float | None, dp: int = 2) -> str:
    if val is None:
        return 'NA'
    if isinstance(val, tuple):
        m, s = val
        return 'NA' if m != m else f'{m:.{dp}f} ± {s:.{dp}f}'
    return f'{val:.{dp}f}' if val == val else 'NA'


def _fmt_tex(val: tuple[float, float] | float | None, dp: int = 2) -> str:
    if val is None:
        return r'\textrm{NA}'
    if isinstance(val, tuple):
        m, s = val
        return r'\textrm{NA}' if m != m else f'${m:.{dp}f} \\pm {s:.{dp}f}$'
    return f'${val:.{dp}f}$' if val == val else r'\textrm{NA}'


def save_tables(
    rows_by_regime: dict[str, list[dict]],
    outdir: Path,
    run_name: str,
    prefix: str,
    dp: int = 2,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    # include the checkpoint prefix so latest/best runs of the same checkpoint don't clobber
    stem = f'{run_name}_{prefix}'

    fmt_md = lambda v: _fmt_md(v, dp)
    fmt_tex = lambda v: _fmt_tex(v, dp)

    def cell(row: dict, metric: str, stat: str):
        return row['stats'][stat][metric] if 'stats' in row else row[metric]

    # --- Markdown: one table per statistic, primary first, in a single file ---
    md_parts = [f'# Real-data evaluation: {stem}']
    for stat in STATS:
        md_rows = []
        for regime, rows in rows_by_regime.items():
            for r in rows:
                md_rows.append([regime, r['method']] + [fmt_md(cell(r, m, stat)) for m in METRICS])
        md_table = tabulate(
            md_rows,
            headers=['regime', 'method'] + HEADERS_MD[1:],
            tablefmt='pipe',
            stralign='right',
        )
        md_parts.append(f'## {stat} over datasets\n\n{md_table}')
    md_path = outdir / f'real_{stem}.md'
    md_path.write_text('\n\n'.join(md_parts) + '\n')
    logger.info('Saved Markdown -> %s', md_path)

    # --- LaTeX: the primary statistic under the plain name (what the paper inputs), the
    # other as a separate file so an \input never pulls in two tabulars ---
    header_cols = ' & '.join(HEADERS_TEX)
    for stat in STATS:
        lines: list[str] = [
            rf'% entries: {stat} over datasets',
            r'\begin{tabular}{cc|ccccc}',
            r'    \toprule',
            rf'    $\mathrm{{regime}}$ & {header_cols} \\',
            r'    \midrule',
        ]
        first = True
        for regime, rows in rows_by_regime.items():
            if not first:
                lines.append(r'    \midrule')
            first = False
            for j, row in enumerate(rows):
                regime_cell = rf'\texttt{{{regime}}}' if j == 0 else ''
                cells = ' & '.join(
                    [rf'\texttt{{{row["method"]}}}']
                    + [fmt_tex(cell(row, m, stat)) for m in METRICS]
                )
                lines.append(rf'      {regime_cell} & {cells} \\')
        lines += [r'    \bottomrule', r'\end{tabular}', '']
        suffix = '' if stat == PRIMARY_STAT else '_' + stat.split(' ')[0] + stat.split(' ')[-1]
        tex_path = outdir / f'real_{stem}{suffix}.tex'
        tex_path.write_text('\n'.join(lines))
        logger.info('Saved LaTeX -> %s', tex_path)


def _split_keys(split: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """scores.split_agreement's per-dataset scores as ``split/<metric>`` (all parameters) and
    ``split/<block>/<metric>``."""
    return {
        f'split/{m}' if k == 'all' else f'split/{k}/{m}': v
        for k, metrics in split.items()
        for m, v in metrics.items()
    }


def save_per_dataset(
    rows: list[dict], null: dict[str, np.ndarray], outdir: Path, stem: str, data_id: str
) -> None:
    """Per-dataset metrics of every method and of NUTS's chain-split null, pooled and per
    parameter block, as one npz.

    Keys are ``<method>/<metric>`` and ``<method>/<block>/<metric>``, the matched scores under
    ``<method>/split/``, and ``NUTS-null`` as the null's method; ``<method>/index`` holds the
    datasets' indices in test.npz.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f'real_{stem}_{data_id}_per_dataset.npz'
    arrays = {f'{r["method"]}/{k}': v for r in rows for k, v in r['per_dataset'].items()}
    arrays |= {f'NUTS-null/{k}': v for k, v in null.items()}
    np.savez(path, **arrays)
    logger.info('Saved per-dataset metrics -> %s', path)


# ---------------------------------------------------------------------------
# Main

DEFAULT_SIZES = ['small', 'medium', 'large', 'huge']


def main() -> None:
    cfg = setup()
    setup_logging(cfg.verbosity)
    set_seed(cfg.seed)
    device = set_device(cfg.device)

    ckpt_dir = Path(cfg.checkpoint)
    model, model_cfg = load_model(ckpt_dir, cfg.prefix, device)

    lf = model_cfg.likelihood_family
    fam = FAM_LETTER[lf]
    dp = getattr(cfg, 'decimals', 2)

    data_ids: list[str] = getattr(cfg, 'data_ids', None) or [
        f'{s}-{fam}-real' for s in DEFAULT_SIZES
    ]

    # --methods: explicit list (possibly empty for raw MB only) overrides the family preset.
    methods = cfg.methods if cfg.methods is not None else posthoc_defaults(lf)

    logger.info('Checkpoint: %s  (prefix=%s)', ckpt_dir.name, cfg.prefix)
    logger.info('max_d=%d  max_q=%d  family=%d', model_cfg.max_d, model_cfg.max_q, lf)
    logger.info('Evaluating: %s', data_ids)
    logger.info('Refinement methods: %s', methods or '(none - raw MB only)')

    rows_by_regime: dict[str, list[dict]] = {}
    for data_id in data_ids:
        data_path = DATA_DIR / data_id / 'test.npz'
        if not data_path.exists():
            logger.warning('Skipping %s: test.npz not found', data_id)
            continue
        regime = data_id.split('-')[0]
        logger.info('\n--- Regime: %s (%s) ---', regime, data_id)
        rows, null = evaluate_real(
            model=model,
            data_path=data_path,
            max_d=model_cfg.max_d,
            max_q=model_cfg.max_q,
            lf=lf,
            n_samples=cfg.n_samples,
            batch_size=cfg.batch_size,
            device=device,
            rescale=cfg.rescale,
            ckpt_dir=ckpt_dir,
            prefix=cfg.prefix,
            seed=cfg.seed,
            methods=methods,
            summary_chunk_size=cfg.summary_chunk_size,
            warmup=getattr(cfg, 'warmup', True),
            latency=getattr(cfg, 'latency', True),
        )
        if rows:
            rows_by_regime[regime] = rows
            save_per_dataset(rows, null, Path(cfg.outdir), f'{ckpt_dir.name}_{cfg.prefix}', data_id)

    if not rows_by_regime:
        logger.error('No regimes evaluated - check data_ids and checkpoint.')
        return

    # Console summary
    md_rows = []
    for regime, rows in rows_by_regime.items():
        for r in rows:
            md_rows.append([regime, r['method']] + [_fmt_md(r[m], dp) for m in METRICS])
    print(
        '\n' + tabulate(md_rows, headers=['regime', 'method'] + HEADERS_MD[1:], tablefmt='simple')
    )

    save_tables(rows_by_regime, Path(cfg.outdir), ckpt_dir.name, cfg.prefix, dp=dp)


if __name__ == '__main__':
    main()
