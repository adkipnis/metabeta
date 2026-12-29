"""MB<->NUTS agreement and posterior quality under likelihood misspecification.

Companion to experiments/simulation/likelihood_misspec.py, which regenerates test outcomes
under contaminated likelihoods (Normal->Student-t, Poisson->NegBin, Bernoulli->latent logit
noise) with increasing severity, while both metabeta and NUTS fit the original - now
misspecified - model with the stored priors.  This script produces the dose-response tables:

  1. MB<->NUTS agreement per severity (r, σ-ratio, PIT distance, ΔLOO-NLL; real_posterior.py
     metrics, median ± MAD over the NUTS-converged subset).  If MB's agreement with NUTS is
     stable across severities, MB's extra error under misspecification is attributable to the
     model, not the amortization.
  2. Quality vs the generating parameters per severity (NRMSE / EACE for global and
     local parameters, plus LOO-NLL) for MB, MB+IMH and NUTS.  Under contamination the
     generating parameters are no longer the fitted model's pseudo-true values, so absolute
     numbers degrade by design - the question is whether MB degrades in step with NUTS.

Simulator-clipped datasets (utils.evaluation.simulator_clipped) are left out; all metrics are
computed on the NUTS-converged subset of the rest (paired comparisons); % converged per
severity marks where the reference itself starts to fail.  Sizes are pooled per severity;
``--per_size`` adds per-size agreement breakdowns.  Each size uses its regime-matched
checkpoint (BEST_SEEDS from scripts/build_ckpt.py - one pretrained model per family × size).

Usage (from repo root):
    uv run python experiments/evaluation/likelihood_misspec.py --family n
    uv run python experiments/evaluation/likelihood_misspec.py --family n --sizes small --per_size
"""

import argparse
import logging
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from tabulate import tabulate

from metabeta.evaluation import scores
from metabeta.utils.dataloader import Collection, collate_grouped, subset_batch
from metabeta.utils.evaluation import nuts_converged, simulator_clipped, subset_proposal
from metabeta.utils.device import set_device
from metabeta.utils.logger import setup_logging
from metabeta.utils.preprocessing import rescale_data
from metabeta.utils.sampling import set_seed
from metabeta.utils.experiments import DATA_DIR, RESULTS_DIR, REPO_ROOT
from metabeta.utils.fits import fit_path
from metabeta.utils.results import Proposal
from metabeta.utils.posterior_eval import (
    IMH_METHODS,
    fit2proposal,
    imh_diagnostics,
    load_model,
    load_or_compute_summary,
    load_or_refine,
    load_or_sample_mb,
    posthoc_defaults,
    valid_methods,
)

# Reuse the checkpoint-seed mapping maintained for published joint checkpoints.
sys.path.insert(0, str(REPO_ROOT / 'scripts'))

from build_ckpt import BEST_SEEDS, _ckpt_dir  # noqa: E402

# sibling experiment scripts (this directory is sys.path[0] at run time)
from condition_number import LF_FROM_FAM, METHOD_LABELS, _fmt_ms
from real_posterior import _median_mad
from data_poverty import local_entries, global_entries, _eace, _nrmse, _nrmse_by_type

logger = logging.getLogger(__name__)

FAMILY_NAMES = {'n': 'normal', 'b': 'bernoulli', 'p': 'poisson'}

OUT_DIR = RESULTS_DIR
DEFAULT_SIZES = ['small', 'medium', 'large', 'huge']
NUTS_LABEL = 'NUTS'

# family letter -> ordered (ds_type tag, display label); severity 0 first.
CONDITIONS: dict[str, list[tuple[str, str]]] = {
    'n': [
        ('misbase', 'baseline'),
        ('student10', 't(ν=10)'),
        ('student5', 't(ν=5)'),
        ('student3', 't(ν=3)'),
    ],
    'p': [
        ('misbase', 'baseline'),
        ('negbin10', 'NB(φ=10)'),
        ('negbin3', 'NB(φ=3)'),
        ('negbin1', 'NB(φ=1)'),
    ],
    'b': [
        ('misbase', 'baseline'),
        ('latent05', 'σ_c=0.5'),
        ('latent10', 'σ_c=1'),
        ('latent20', 'σ_c=2'),
    ],
}

AGREE_METRICS = [
    ('r', 'r ↑'),
    ('sigma_ratio', 'σ-ratio ->1'),
    ('pit_distance', 'PIT dist. ↓'),
    ('delta_nll', 'ΔLOO-NLL ↓'),
]


# ---------------------------------------------------------------------------
# Per-condition collection


def collect_condition(
    cfg: argparse.Namespace,
    family: str,
    size: str,
    tag: str,
    device: torch.device,
    methods: list[str],
    extra: Callable[[dict, Proposal, dict], dict[str, np.ndarray]] | None = None,
) -> dict | None:
    """Per-dataset agreement arrays and quality entries for one condition dir.

    Proposals are computed on the full condition batch (NUTS fits exist for every dataset);
    the converged subset is applied downstream when aggregating, so all methods stay paired.
    ``extra(proposals, proposal_nuts, batch)`` adds per-dataset arrays of its own, computed
    on the same rescaled proposals.
    """
    data_id = f'{size}-{family}-{tag}'
    seed = BEST_SEEDS.get((FAMILY_NAMES[family], size))
    if seed is None:
        logger.warning(
            '%s: no BEST_SEEDS checkpoint for (%s, %s) - skipping', data_id, family, size
        )
        return None
    ckpt_dir = _ckpt_dir(FAMILY_NAMES[family], size, seed)
    data_path = DATA_DIR / data_id / 'test.npz'
    if not fit_path(data_path, 'nuts2').exists() or not ckpt_dir.exists():
        logger.warning('%s: data, NUTS fit or checkpoint missing - skipping', data_id)
        return None

    model, model_cfg = load_model(ckpt_dir, cfg.prefix, device)
    max_d, max_q, lf = model_cfg.max_d, model_cfg.max_q, model_cfg.likelihood_family

    col = Collection(data_path, permute=False, max_d=max_d, max_q=max_q, fits=('nuts2',))
    B = len(col)
    batch = collate_grouped([col[i] for i in range(B)])

    conv = nuts_converged(batch, 'nuts2')
    if conv is None:
        logger.warning('%s: no NUTS diagnostics; treating all as converged', data_id)
        conv = np.ones(B, dtype=bool)
    conv = conv.astype(bool)
    # where the simulator clipped (Poisson) the reference fits another likelihood: leave out
    keep = ~simulator_clipped(data_path)
    logger.info(
        '%s: %d datasets, %d simulator-clipped left out, %d NUTS-converged',
        data_id,
        B,
        int((~keep).sum()),
        int(conv[keep].sum()),
    )

    proposal_mb, _ = load_or_sample_mb(
        model,
        batch,
        data_path,
        ckpt_dir,
        cfg.prefix,
        cfg.n_samples,
        cfg.batch_size,
        cfg.seed,
        device,
        None,
    )
    proposal_nuts = fit2proposal(batch, 'nuts2')
    proposal_mb.rescale(batch['sd_y'])
    proposal_nuts.rescale(batch['sd_y'])
    batch = rescale_data(batch)

    nuts_loo = (
        load_or_compute_summary(
            proposal_nuts,
            batch,
            data_path,
            'nuts2',
            None,
            lf,
            True,
            summary_chunk_size=cfg.summary_chunk_size,
        )
        .per_dataset.loo_nll.float()
        .numpy()
    )

    def kept_entries(proposal) -> dict:
        p, b = subset_proposal(proposal, keep), subset_batch(batch, keep)
        return {
            'local': local_entries(p, b, conv[keep]),
            'global': global_entries(p, b, conv[keep], lf),
        }

    proposals = {'mb': proposal_mb}
    for m in methods:
        if m != 'mb':
            logger.info('%s: refining MB with %s', data_id, m)
            proposals[m], _ = load_or_refine(
                m,
                proposal_mb,
                batch,
                data_path,
                ckpt_dir,
                cfg.prefix,
                cfg.n_samples,
                cfg.seed,
                lf,
                True,
                None,
                cfg.batch_size,
                device=device,
            )
    # a method whose draws are not finite on a dataset has failed there: leave the dataset out
    # for every method, as the simulator-clipped ones, so the comparison stays paired
    finite = {m: _finite_draws(proposals[m]) for m in methods}
    failed = ~np.logical_and.reduce(list(finite.values()))
    if failed.any():
        logger.warning(
            '%s: non-finite draws (%s) on dataset(s) %s - left out',
            data_id,
            ', '.join(m for m in methods if not finite[m].all()),
            np.flatnonzero(failed).tolist(),
        )
        keep &= ~failed
    # NaN in every draw marks a dataset as absent for BayesVet, which raises on a single one
    scored = {m: _blank(p, failed) for m, p in proposals.items()}
    scored_nuts = _blank(proposal_nuts, failed)

    out = {
        'size': np.array([size] * B, dtype=object),
        'conv': conv,
        'nuts:loo': nuts_loo,
    }
    entries = {NUTS_LABEL: kept_entries(proposal_nuts)}
    null = scores.chain_split_null(scored_nuts, batch)['all']
    for metric in scores.AGREEMENT_METRICS:
        out[f'nuts-null:{metric}'] = null[metric]
    for m in methods:
        proposal = proposals[m]
        # the summary rejects non-finite draws: compute it on the finite datasets only, under a
        # mask-keyed cache, and leave NaN where the method failed
        mask = None if finite[m].all() else finite[m]
        summary = load_or_compute_summary(
            proposal if mask is None else subset_proposal(proposal, mask),
            batch if mask is None else subset_batch(batch, mask),
            data_path,
            m,
            mask,
            lf,
            True,
            ckpt_dir=ckpt_dir,
            prefix=cfg.prefix,
            n_samples=cfg.n_samples,
            seed=cfg.seed,
            summary_chunk_size=cfg.summary_chunk_size,
        )
        agreement = scores.agreement(scored[m], scored_nuts, batch)['all']
        split = scores.split_agreement(scored[m], scored_nuts, batch)['all']
        for metric in scores.AGREEMENT_METRICS:
            out[f'{m}:{metric}'] = agreement[metric]
            out[f'{m}:split:{metric}'] = split[metric]
        out[f'{m}:loo'] = np.full(B, np.nan, dtype=np.float32)
        out[f'{m}:loo'][finite[m]] = summary.per_dataset.loo_nll.float().numpy()
        out[f'{m}:delta_nll'] = out[f'{m}:loo'] - nuts_loo
        if m in IMH_METHODS:
            # the IMH chains' min ESS is the moves' gate statistic; '+moves' runs store it too
            imh = imh_diagnostics(proposal, m)
            out[f'{m}:accept'] = imh['accept_rate'].astype(np.float64)
            for k in ('ess_min', 'moved', 'flag'):
                out[f'{m}:{k}'] = imh[k]
        entries[METHOD_LABELS.get(m, m)] = kept_entries(proposal)
    if extra is not None:
        out.update(extra(scored, scored_nuts, batch))
    return {'agree': {k: v[keep] for k, v in out.items()}, 'entries': entries}


def _finite_draws(proposal) -> np.ndarray:
    """(b,) True where every global and local draw of the dataset is finite."""
    g = torch.isfinite(proposal.samples_g).flatten(1).all(1)
    l = torch.isfinite(proposal.samples_l).flatten(1).all(1)
    return (g & l).numpy()


def _blank(proposal: Proposal, rows: np.ndarray) -> Proposal:
    """The proposal with NaN in every draw of the datasets in the boolean mask ``rows`` (b,)."""
    if not rows.any():
        return proposal
    blank = subset_proposal(proposal, np.ones(len(rows), dtype=bool))  # a copy
    blank.samples_g[rows] = float('nan')
    blank.samples_l[rows] = float('nan')
    return blank


def align_sizes(per_cond: dict[str, list[dict]]) -> tuple[dict[str, list[dict]], list[str]]:
    """Restrict every condition to the sizes collected under *all* of them.

    Conditions are pooled across sizes and then read row against row, so a condition still
    missing a size - its NUTS fits are not in yet - would be compared against a baseline
    pooled over more (and larger) datasets, and the size composition rather than the
    perturbation would drive the difference.  A ragged campaign is a normal intermediate
    state, so warn and shrink instead of failing, and hand back the sizes actually used so
    the report header cannot claim coverage that is not there.
    """
    per_sizes = {tag: [r['agree']['size'][0] for r in per] for tag, per in per_cond.items()}
    common = set.intersection(*(set(s) for s in per_sizes.values()))
    for tag, sizes in per_sizes.items():
        missing = sorted(set(sizes) - common)
        if missing:
            logger.warning(
                '%s: dropping %s - not collected under every condition', tag, ', '.join(missing)
            )
    aligned = {
        tag: [r for r in per if r['agree']['size'][0] in common] for tag, per in per_cond.items()
    }
    aligned = {tag: per for tag, per in aligned.items() if per}
    order = [s for s in DEFAULT_SIZES if s in common]
    if order != [s for s in DEFAULT_SIZES if s in set().union(*per_sizes.values())]:
        logger.warning('Pooling over the common sizes only: %s', ', '.join(order))
    # equal sizes still leave room for a partially reintegrated dir, which the n column shows
    counts = {tag: sum(len(r['agree']['size']) for r in per) for tag, per in aligned.items()}
    if len(set(counts.values())) > 1:
        logger.warning('Datasets per condition differ (%s) - some fits are incomplete', counts)
    return aligned, order


def _pool_agree(per_size: list[dict]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([r['agree'][k] for r in per_size]) for k in per_size[0]['agree']}


def save_per_dataset(
    pooled_agree: dict[str, dict[str, np.ndarray]], outdir: Path, stem: str
) -> None:
    """Every condition's per-dataset values as one npz, keyed ``<condition>/<key>``: each
    method's agreement scores (``<method>:<metric>``), its scores against the reference halves of
    NUTS's chain-split null (``<method>:split:<metric>``), the null (``nuts-null:<metric>``),
    LOO-NLL and the IMH diagnostics; ``conv`` marks the NUTS-converged datasets."""
    arrays = {
        f'{tag}/{key}': values.astype(str) if values.dtype == object else values
        for tag, agree in pooled_agree.items()
        for key, values in agree.items()
    }
    path = outdir / f'{stem}_per_dataset.npz'
    np.savez(path, **arrays)
    logger.info('Saved per-dataset values to %s', path)


def _pool_entries(per_size: list[dict], label: str, kind: str) -> dict[str, np.ndarray]:
    parts = [r['entries'][label][kind] for r in per_size]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


# ---------------------------------------------------------------------------
# Tables


def agreement_rows(
    pooled: dict[str, dict[str, np.ndarray]],
    labels: dict[str, str],
    methods: list[str],
) -> list[dict]:
    """One row per (condition × method); condition-level stats on the first method row."""
    rows = []
    for tag, agree in pooled.items():
        conv = agree['conv']
        for j, m in enumerate(methods):
            row = {
                'condition': labels[tag],
                'method': METHOD_LABELS.get(m, m),
                'first': j == 0,
                'n': len(conv),
                'n_conv': int(conv.sum()),
                'pct_conv': 100.0 * conv.mean(),
            }
            for key, _ in AGREE_METRICS:
                row[key] = _median_mad(agree[f'{m}:{key}'][conv]) if conv.any() else None
            rows.append(row)
    return rows


def render_agreement_md(rows: list[dict], dp: int = 3) -> str:
    headers = ['condition', 'method', 'n', 'n_conv', '% NUTS-conv'] + [h for _, h in AGREE_METRICS]
    md = []
    for r in rows:
        lead = (
            [r['condition'], r['n'], r['n_conv'], f"{r['pct_conv']:.0f}"]
            if r['first']
            else [''] * 4
        )
        md.append([lead[0], r['method'], *lead[1:]] + [_fmt_ms(r[k], dp) for k, _ in AGREE_METRICS])
    return tabulate(md, headers=headers, tablefmt='pipe', stralign='right')


def render_agreement_tex(rows: list[dict], dp: int = 3) -> str:
    def cell(val):
        if val is None:
            return r'\textrm{NA}'
        m, s = val
        return r'\textrm{NA}' if m != m else f'${m:.{dp}f} \\pm {s:.{dp}f}$'

    header = (
        r'\mathrm{condition} & \mathrm{model} & $n$ & $n_{\mathrm{conv}}$ & \%\,\mathrm{NUTS} & '
        r'$r$ & $\sigma\text{-ratio}$ & $\mathrm{PIT\ dist.}$ & $\Delta\mathrm{LOO\text{-}NLL}$'
    )
    lines = [
        r'\begin{tabular}{llrrr|cccc}',
        r'    \toprule',
        f'    {header} \\\\',
        r'    \midrule',
    ]
    for i, r in enumerate(rows):
        if r['first'] and i != 0:
            lines.append(r'    \midrule')
        lead = (
            (rf"\texttt{{{r['condition']}}}", r['n'], r['n_conv'], f"{r['pct_conv']:.0f}")
            if r['first']
            else ('', '', '', '')
        )
        cells = ' & '.join(cell(r[k]) for k, _ in AGREE_METRICS)
        lines.append(
            rf"    {lead[0]} & \texttt{{{r['method']}}} & {lead[1]} & {lead[2]} & "
            rf'{lead[3]} & {cells} \\'
        )
    lines += [r'    \bottomrule', r'\end{tabular}', '']
    return '\n'.join(lines)


def quality_rows(
    entries: dict[str, dict[str, dict[str, np.ndarray]]],
    agree: dict[str, dict[str, np.ndarray]],
    labels: dict[str, str],
    methods: list[str],
) -> list[dict]:
    """Ground-truth quality per (condition × method), on the converged subset (paired)."""
    method_labels = [METHOD_LABELS.get(m, m) for m in methods] + [NUTS_LABEL]
    loo_keys = {METHOD_LABELS.get(m, m): f'{m}:loo' for m in methods}
    loo_keys[NUTS_LABEL] = 'nuts:loo'
    rows = []
    for tag, per_method in entries.items():
        conv = agree[tag]['conv']
        for j, label in enumerate(method_labels):
            loc = per_method[label]['local']
            glo = per_method[label]['global']
            sel_l = loc['conv'].astype(bool)
            sel_g = glo['conv'].astype(bool)
            loo = agree[tag][loo_keys[label]][conv]
            rows.append(
                {
                    'condition': labels[tag],
                    'method': label,
                    'first': j == 0,
                    'nrmse_g': _nrmse_by_type(glo, sel_g),
                    'eace_g': _eace(glo['rank'][sel_g]),
                    'nrmse_l': _nrmse(loc['mean'][sel_l], loc['gt'][sel_l]),
                    'eace_l': _eace(loc['rank'][sel_l]),
                    # median, not mean: the raw flow posterior occasionally produces draws with
                    # catastrophic predictive density (worst under the Poisson exp link, where a
                    # single dataset can reach ~10^2 nats), and a mean over datasets reports
                    # those outliers rather than typical fit.  The paired ΔLOO-NLL in the
                    # agreement table is already a median, so this also makes the two agree.
                    'loo': float(np.nanmedian(loo)) if len(loo) else float('nan'),
                }
            )
    return rows


# recovery -> coverage per parameter group, prediction last: the column order of the paper's
# oracle benchmark tables (r, NRMSE, ECE/EACE, LOO-NLL); cov90 is redundant next to EACE
QUALITY_COLS = [
    ('nrmse_g', 'NRMSE_g↓'),
    ('eace_g', 'EACE_g↓'),
    ('nrmse_l', 'NRMSE_l↓'),
    ('eace_l', 'EACE_l↓'),
    ('loo', 'LOO-NLL↓'),
]


def render_quality_md(rows: list[dict], dp: int = 3) -> str:
    fmt = lambda v: 'NA' if (v is None or v != v) else f'{v:.{dp}f}'
    headers = ['condition', 'method'] + [h for _, h in QUALITY_COLS]
    md = []
    for r in rows:
        lead = r['condition'] if r['first'] else ''
        md.append([lead, r['method']] + [fmt(r[k]) for k, _ in QUALITY_COLS])
    return tabulate(md, headers=headers, tablefmt='pipe', stralign='right')


def render_quality_tex(rows: list[dict], dp: int = 3) -> str:
    fmt = lambda v: r'\textrm{NA}' if (v is None or v != v) else f'${v:.{dp}f}$'
    header = (
        r'\mathrm{condition} & \mathrm{model} & \mathrm{NRMSE}_g & \mathrm{EACE}_g & '
        r'\mathrm{NRMSE}_l & \mathrm{EACE}_l & \mathrm{LOO\text{-}NLL}'
    )
    lines = [
        r'\begin{tabular}{ll|cc|cc|c}',
        r'    \toprule',
        f'    {header} \\\\',
        r'    \midrule',
    ]
    for i, r in enumerate(rows):
        if r['first'] and i != 0:
            lines.append(r'    \midrule')
        lead = rf"\texttt{{{r['condition']}}}" if r['first'] else ''
        cells = ' & '.join(fmt(r[k]) for k, _ in QUALITY_COLS)
        lines.append(rf"    {lead} & \texttt{{{r['method']}}} & {cells} \\")
    lines += [r'    \bottomrule', r'\end{tabular}', '']
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# CLI / main


def setup() -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser(
        description='MB<->NUTS agreement and posterior quality under likelihood misspecification.',
    )
    parser.add_argument('--family', type=str, default='n', choices=list(FAMILY_NAMES))
    parser.add_argument('--sizes', type=str, nargs='+', default=DEFAULT_SIZES, choices=DEFAULT_SIZES)
    parser.add_argument('--conditions', type=str, nargs='+', default=None,
                        help='ds_type tags to evaluate (default: all four per family)')
    parser.add_argument('--prefix', type=str, default='latest')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--n_samples', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--summary_chunk_size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--methods', type=str, nargs='*', default=None,
                        help='refinements added as extra rows (default: family preset); MB always included')
    parser.add_argument('--per_size', action='store_true',
                        help='additionally print per-size agreement tables (no pooling)')
    parser.add_argument('--outdir', type=str, default=str(OUT_DIR))
    parser.add_argument('--decimals', type=int, default=3)
    parser.add_argument('--verbosity', type=int, default=1)
    # fmt: on
    return parser.parse_args()


def main() -> None:
    cfg = setup()
    setup_logging(cfg.verbosity)
    set_seed(cfg.seed)
    device = set_device(cfg.device)
    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    family = cfg.family
    lf = LF_FROM_FAM[family]
    posthoc = cfg.methods if cfg.methods is not None else posthoc_defaults(lf)
    methods = ['mb'] + valid_methods(posthoc, lf)

    conditions = CONDITIONS[family]
    if cfg.conditions is not None:
        known = dict(conditions)
        unknown = [t for t in cfg.conditions if t not in known]
        if unknown:
            raise KeyError(f'unknown condition tags for family {family}: {unknown}')
        conditions = [(t, known[t]) for t in cfg.conditions]
    labels = dict(conditions)
    sizes = [s for s in cfg.sizes if BEST_SEEDS.get((FAMILY_NAMES[family], s)) is not None]

    per_cond: dict[str, list[dict]] = {}
    for tag, _ in conditions:
        collected = [
            r
            for r in (collect_condition(cfg, family, s, tag, device, methods) for s in sizes)
            if r is not None
        ]
        if collected:
            per_cond[tag] = collected
    if not per_cond:
        logger.error('No conditions evaluated.')
        return
    per_cond, sizes = align_sizes(per_cond)
    if not per_cond:
        logger.error('No size was collected under every condition - nothing comparable to pool.')
        return

    pooled_agree = {tag: _pool_agree(per) for tag, per in per_cond.items()}
    pooled_entries = {
        tag: {
            label: {kind: _pool_entries(per, label, kind) for kind in ('local', 'global')}
            for label in per[0]['entries']
        }
        for tag, per in per_cond.items()
    }

    rows_agree = agreement_rows(pooled_agree, labels, methods)
    agree_md = render_agreement_md(rows_agree, dp=cfg.decimals)
    print('\n=== MB<->NUTS agreement by misspecification severity (median ± MAD, converged) ===\n')
    print(agree_md)

    rows_quality = quality_rows(pooled_entries, pooled_agree, labels, methods)
    quality_md = render_quality_md(rows_quality, dp=cfg.decimals)
    print('\n=== Quality vs generating parameters by severity (converged subset) ===\n')
    print(quality_md)

    md = [
        f'# Likelihood misspecification ({family})\n',
        f'Sizes: {", ".join(sizes)}. Reference: NUTS. '
        f'All metrics on the NUTS-converged subset (paired).\n',
        '## MB<->NUTS agreement by severity (median ± MAD over converged datasets)\n',
        agree_md,
        '',
        '## Quality vs generating parameters by severity\n',
        'Global (ffx, σ_rfx' + (', σ_ε' if lf == 0 else '') + ') and local (rfx) parameters; '
        'NRMSE->0 recovery, EACE->0 calibrated, LOO-NLL median per dataset. Under contamination '
        "the generating parameters differ from the misspecified model's pseudo-true values, so "
        'absolute degradation is expected - the comparison is MB vs NUTS.\n',
        quality_md,
        '',
    ]

    if cfg.per_size:
        for size in sizes:
            sized = {
                tag: _pool_agree([r for r in per if r['agree']['size'][0] == size])
                for tag, per in per_cond.items()
                if any(r['agree']['size'][0] == size for r in per)
            }
            if not sized:
                continue
            tbl = render_agreement_md(agreement_rows(sized, labels, methods), dp=cfg.decimals)
            print(f'\n=== Agreement, {size} only ===\n')
            print(tbl)
            md += [f'## Agreement, {size} only\n', tbl, '']

    stem = f'likelihood_misspec_{family}'
    save_per_dataset(pooled_agree, outdir, stem)
    (outdir / f'{stem}.md').write_text('\n'.join(md) + '\n')
    (outdir / f'{stem}.tex').write_text(
        render_agreement_tex(rows_agree, dp=cfg.decimals)
        + '\n'
        + render_quality_tex(rows_quality, dp=cfg.decimals)
    )
    logger.info('Saved tables to %s', outdir / f'{stem}.md')


if __name__ == '__main__':
    main()
