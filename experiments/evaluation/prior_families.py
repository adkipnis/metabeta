"""Prior-family sensitivity: does the posterior actually respond to the family encoding?

metabeta is handed the prior *family* (Normal / Student-t for β; Half-Normal /
Half-Student-t / Exponential for the scales) as a categorical context feature alongside the
scale τ.  A model that ignored that feature would still look calibrated on average, so this
script tests it directly: hold the data and every other hyperparameter fixed, overwrite one
family index across the whole test set, resample, and compare the posterior spread.

The families are ordered by their prior SD in units of τ - the no-data limit of the effect:

    β         Normal 1.000  <  Student-t(ν=5) 1.291
    σ         Half-Normal 0.603  <  Half-Student-t(ν=5) 0.875  <  Exponential 1.000

so a responsive model should widen monotonically along each ordering, by a factor between 1
(data-dominated) and the prior ratio (prior-dominated).  Reported per group as median ± MAD
over active parameter entries, in the model's standardized space (τ's own units - the
posterior is deliberately *not* rescaled by sd_y, so SDs are directly comparable to τ).

Where in that interval the ratio lands is itself the prediction: the prior's pull decays as
the data become informative, so the pooled ratio averages over regimes that should differ.
The second table splits entries into quantile bins of the information available per parameter
- n/d for β, m/q for σ_rfx, n for σ_ε - where a correctly Bayesian model tracks the prior
ratio in the lowest bin and 1.0 in the highest.  Note this axis is *not* ``--sizes``: the size
regimes set effect-size capacity (max_d/max_q) and all share one dataset-shape profile, so m
and n vary within every size rather than between them.

Like prior_misspec.py, the precomputed analytical MAP/EB ``stats`` are dropped and recomputed
under the assumed family, since they depend on the prior too.  Posterior samples are cached
per family setting next to the data (``variant=fam-<group>-<family>``).

Sizes are pooled; each size uses its regime-matched checkpoint (BEST_SEEDS from
scripts/build_ckpt.py).  Non-Normal likelihoods have no σ_ε, so that group is skipped.

Usage (from repo root):
    uv run python experiments/evaluation/prior_families.py --family n
    uv run python experiments/evaluation/prior_families.py --family b --sizes small
"""

import argparse
import logging
import math
import sys
from pathlib import Path

import numpy as np
import torch
from tabulate import tabulate

from metabeta.utils.constants import FFX_FAMILIES, SIGMA_FAMILIES, STUDENT_DF, has_sigma_eps
from metabeta.utils.dataloader import Collection, collate_grouped
from metabeta.utils.device import set_device
from metabeta.utils.experiments import DATA_DIR, RESULTS_DIR, REPO_ROOT
from metabeta.utils.logger import setup_logging
from metabeta.utils.results import Proposal
from metabeta.utils.sampling import set_seed
from metabeta.utils.posterior_eval import load_model, load_or_sample_mb

# Reuse the checkpoint-seed mapping maintained for published joint checkpoints.
sys.path.insert(0, str(REPO_ROOT / 'scripts'))

from build_ckpt import BEST_SEEDS, _ckpt_dir  # noqa: E402

# sibling experiment scripts (this directory is sys.path[0] at run time)
from condition_number import LF_FROM_FAM, _fmt_ms
from real_posterior import _median_mad
from likelihood_misspec import FAMILY_NAMES
from prior_misspec import DEFAULT_SIZES

logger = logging.getLogger(__name__)

OUT_DIR = RESULTS_DIR

FAMILY_LABELS = {
    'normal': 'Normal',
    'student': 'Student-t',
    'halfnormal': 'Half-Normal',
    'halfstudent': 'Half-Student-t',
    'exponential': 'Exponential',
}

# (batch key holding the family index, posterior parameter it governs, ordered families)
GROUPS = [
    ('family_ffx', 'ffx', FFX_FAMILIES),
    ('family_sigma_rfx', 'sigma_rfx', SIGMA_FAMILIES),
    ('family_sigma_eps', 'sigma_eps', SIGMA_FAMILIES),
]
PARAM_LABELS = {'ffx': 'β', 'sigma_rfx': 'σ_rfx', 'sigma_eps': 'σ_ε'}

# Per group, what carries the information that pulls the posterior off its prior.  ``size`` is
# the effect-size regime (max_d/max_q), *not* the data volume - m and n come from a shape
# profile that is shared by every size - so the axis has to be built per dataset, and it is
# group-specific: β is informed by observations per fixed effect, σ_rfx by groups per random
# effect, σ_ε by the observations themselves.
INFO_LABELS = {'ffx': 'n/d', 'sigma_rfx': 'm/q', 'sigma_eps': 'n'}


# ---------------------------------------------------------------------------
# Prior SD in units of τ - the no-data ceiling on the family effect


def _half_student_sd(df: float) -> float:
    """SD of |T_df| for a unit-scale Student-t: sqrt(E[T²] − E|T|²)."""
    e_abs = (
        2.0
        * math.sqrt(df)
        * math.gamma((df + 1) / 2)
        / ((df - 1) * math.sqrt(math.pi) * math.gamma(df / 2))
    )
    return math.sqrt(df / (df - 2) - e_abs**2)


PRIOR_SD: dict[str, float] = {
    'normal': 1.0,
    'student': math.sqrt(STUDENT_DF / (STUDENT_DF - 2)),
    'halfnormal': math.sqrt(1.0 - 2.0 / math.pi),
    'halfstudent': _half_student_sd(STUDENT_DF),
    'exponential': 1.0,
}


# ---------------------------------------------------------------------------
# Per-size collection


def set_prior_family(
    batch: dict[str, torch.Tensor],
    key: str,
    index: int,
) -> dict[str, torch.Tensor]:
    """Shallow copy of ``batch`` with every dataset's ``key`` family index set to ``index``.

    ``stats`` is dropped for the same reason as in prior_misspec.perturb_prior: the analytical
    MAP/EB context is a function of the prior family, so it must be recomputed rather than
    inherited from the correct-family precomputation.
    """
    out = dict(batch)
    out.pop('stats', None)
    out[key] = torch.full_like(batch[key], index)
    return out


def _info_proxy(batch: dict[str, torch.Tensor], param_key: str) -> torch.Tensor:
    """Observations per parameter for one group, one value per dataset."""
    n = batch['n'].float()
    if param_key == 'sigma_eps':
        return n
    if param_key == 'ffx':
        d = batch['mask_d'].bool().sum(-1).clamp(min=1).float()
        return n / d
    q = batch['mask_q'].bool().sum(-1).clamp(min=1).float()
    return batch['m'].float() / q


def _entries(
    proposal: Proposal,
    batch: dict[str, torch.Tensor],
    param_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per active entry: posterior (sd, mean) and the dataset's info proxy, flattened.

    Draws are equal-weight (raw flow posterior, no post-hoc reweighting), so plain moments
    over the sample axis are exact.
    """
    if param_key == 'sigma_eps':
        samples = proposal.sigma_eps.unsqueeze(-1)   # (B, s, 1)
        mask = torch.ones(samples.shape[0], 1, dtype=torch.bool)
    else:
        samples = getattr(proposal, param_key)   # (B, s, d/q)
        mask = batch['mask_d' if param_key == 'ffx' else 'mask_q'].bool()
    sd = samples.std(dim=-2)[mask].numpy()
    mean = samples.mean(dim=-2)[mask].numpy()
    info = _info_proxy(batch, param_key).unsqueeze(-1).expand_as(mask)[mask].numpy()
    return sd, mean, info


def collect_size(
    cfg: argparse.Namespace,
    family: str,
    size: str,
    device: torch.device,
) -> dict | None:
    """Posterior spread per (parameter group × prior family) for one (family, size)."""
    data_id = f'{size}-{family}-sampled'
    seed = BEST_SEEDS.get((FAMILY_NAMES[family], size))
    if seed is None:
        logger.warning(
            '%s: no BEST_SEEDS checkpoint for (%s, %s) - skipping', data_id, family, size
        )
        return None
    ckpt_dir = _ckpt_dir(FAMILY_NAMES[family], size, seed)
    data_path = DATA_DIR / data_id / 'test.npz'
    if not data_path.exists() or not ckpt_dir.exists():
        logger.warning('%s: data or checkpoint missing - skipping', data_id)
        return None

    model, model_cfg = load_model(ckpt_dir, cfg.prefix, device)
    max_d, max_q, lf = model_cfg.max_d, model_cfg.max_q, model_cfg.likelihood_family

    col = Collection(data_path, permute=False, max_d=max_d, max_q=max_q)
    B = len(col)
    batch = collate_grouped([col[i] for i in range(B)])
    logger.info('%s: %d datasets', data_id, B)

    out: dict[str, dict] = {'sd': {}, 'mean': {}, 'info': {}}
    for family_key, param_key, families in active_groups(lf):
        out['sd'][param_key] = {}
        out['mean'][param_key] = {}
        for index, name in enumerate(families):
            logger.info('%s: %s = %s', data_id, family_key, name)
            batch_f = set_prior_family(batch, family_key, index)
            proposal, _ = load_or_sample_mb(
                model,
                batch_f,
                data_path,
                ckpt_dir,
                cfg.prefix,
                cfg.n_samples,
                cfg.batch_size,
                cfg.seed,
                device,
                None,
                variant=f'fam-{param_key}-{name}',
            )
            sd, mean, info = _entries(proposal, batch_f, param_key)
            out['sd'][param_key][name] = sd
            out['mean'][param_key][name] = mean
            out['info'][param_key] = info
            del batch_f, proposal
    return out


def active_groups(lf: int) -> list[tuple[str, str, tuple[str, ...]]]:
    """Parameter groups present for a likelihood family (σ_ε is Normal-only)."""
    return [g for g in GROUPS if g[1] != 'sigma_eps' or has_sigma_eps(lf)]


def pool_sizes(per_size: list[dict]) -> dict:
    """Concatenate per-entry arrays across sizes (param dims differ, so entries are flat)."""
    pooled: dict[str, dict] = {'sd': {}, 'mean': {}, 'info': {}}
    for param_key in per_size[0]['sd']:
        pooled['info'][param_key] = np.concatenate([r['info'][param_key] for r in per_size])
        for stat in ('sd', 'mean'):
            pooled[stat][param_key] = {
                name: np.concatenate([r[stat][param_key][name] for r in per_size])
                for name in per_size[0][stat][param_key]
            }
    return pooled


# ---------------------------------------------------------------------------
# Tables


def spread_rows(pooled: dict, lf: int) -> list[dict]:
    """One row per (parameter group × prior family), ratios against the narrowest family."""
    rows = []
    for _, param_key, families in active_groups(lf):
        ref_name = families[0]
        ref_sd = pooled['sd'][param_key][ref_name]
        ref_mean = pooled['mean'][param_key][ref_name]
        for j, name in enumerate(families):
            sd = pooled['sd'][param_key][name]
            mean = pooled['mean'][param_key][name]
            is_ref = j == 0
            ratio = sd / np.maximum(ref_sd, 1e-12)
            rows.append(
                {
                    'group': PARAM_LABELS[param_key],
                    'family': FAMILY_LABELS.get(name, name),
                    'first': is_ref,
                    'n_entries': len(sd),
                    'sd': _median_mad(sd),
                    'ratio': None if is_ref else _median_mad(ratio),
                    'pct_wider': None if is_ref else 100.0 * float((sd > ref_sd).mean()),
                    'dmean': None if is_ref else _median_mad(np.abs(mean - ref_mean)),
                    'prior_ratio': PRIOR_SD[name] / PRIOR_SD[ref_name],
                }
            )
    return rows


SPREAD_COLS = [
    ('sd', 'post. SD'),
    ('ratio', 'SD-ratio'),
    ('dmean', 'Δ|mean|'),
]


def render_spread_md(rows: list[dict], dp: int = 3) -> str:
    headers = ['group', 'prior family', 'entries'] + [h for _, h in SPREAD_COLS]
    headers += ['% wider', 'prior ratio']
    md = []
    for r in rows:
        lead = [r['group'], r['n_entries']] if r['first'] else ['', '']
        pct = 'ref' if r['pct_wider'] is None else f"{r['pct_wider']:.0f}"
        cells = ['ref' if r[k] is None else _fmt_ms(r[k], dp) for k, _ in SPREAD_COLS]
        md.append([lead[0], r['family'], lead[1]] + cells + [pct, f"{r['prior_ratio']:.{dp}f}"])
    # numparse would re-render the pre-formatted ratio column (1.000 -> 1)
    return tabulate(md, headers=headers, tablefmt='pipe', stralign='right', disable_numparse=True)


def render_spread_tex(rows: list[dict], dp: int = 3) -> str:
    def cell(val):
        if val is None:
            return r'\textrm{ref}'
        m, s = val
        return r'\textrm{NA}' if m != m else f'${m:.{dp}f} \\pm {s:.{dp}f}$'

    header = (
        r'\mathrm{group} & \mathrm{prior\ family} & \mathrm{entries} & \mathrm{SD} & '
        r'\mathrm{SD\text{-}ratio} & \Delta|\mathrm{mean}| & \%\,\mathrm{wider} & '
        r'\mathrm{prior\ ratio}'
    )
    lines = [
        r'\begin{tabular}{llr|ccc|rr}',
        r'    \toprule',
        f'    {header} \\\\',
        r'    \midrule',
    ]
    for i, r in enumerate(rows):
        if r['first'] and i != 0:
            lines.append(r'    \midrule')
        lead = (rf"\texttt{{{r['group']}}}", r['n_entries']) if r['first'] else ('', '')
        pct = r'\textrm{ref}' if r['pct_wider'] is None else f"{r['pct_wider']:.0f}"
        cells = ' & '.join(cell(r[k]) for k, _ in SPREAD_COLS)
        lines.append(
            rf"    {lead[0]} & \texttt{{{r['family']}}} & {lead[1]} & {cells} & "
            rf"{pct} & ${r['prior_ratio']:.{dp}f}$ \\"
        )
    lines += [r'    \bottomrule', r'\end{tabular}', '']
    return '\n'.join(lines)


def binned_rows(pooled: dict, lf: int, n_bins: int) -> list[dict]:
    """SD-ratio against the narrowest family, split into quantile bins of the info proxy.

    The prior's pull on the posterior should fall off as the data become informative, so the
    pooled ratio is an average over regimes where the effect is expected to differ.  Binning
    separates them: a responsive model should approach the prior ratio in the lowest bin and
    1.0 in the highest.  Quantile edges rather than fixed ones - the proxy spans orders of
    magnitude and its distribution differs per group, so equal-count bins keep each cell's
    median well determined.
    """
    rows = []
    for _, param_key, families in active_groups(lf):
        info = pooled['info'][param_key]
        edges = np.quantile(info, np.linspace(0.0, 1.0, n_bins + 1))
        edges[-1] = np.inf
        ref = families[0]
        sd_ref = pooled['sd'][param_key][ref]
        for name in families[1:]:
            sd = pooled['sd'][param_key][name]
            ratio = sd / np.maximum(sd_ref, 1e-12)
            for b in range(n_bins):
                sel = (info >= edges[b]) & (info < edges[b + 1])
                if not sel.any():
                    continue
                rows.append(
                    {
                        'group': PARAM_LABELS[param_key],
                        'param_key': param_key,
                        'axis': INFO_LABELS[param_key],
                        'family': FAMILY_LABELS.get(name, name),
                        'bin': b + 1,
                        'lo': float(info[sel].min()),
                        'hi': float(info[sel].max()),
                        'n_entries': int(sel.sum()),
                        'sd_ref': float(np.median(sd_ref[sel])),
                        'ratio': _median_mad(ratio[sel]),
                        'pct_wider': 100.0 * float((sd[sel] > sd_ref[sel]).mean()),
                        'prior_ratio': PRIOR_SD[name] / PRIOR_SD[ref],
                    }
                )
    return rows


def render_binned_md(rows: list[dict], dp: int = 3) -> str:
    headers = ['group', 'prior family', 'bin', 'range', 'entries', 'ref SD']
    headers += ['SD-ratio', '% wider', 'prior ratio']
    md, prev = [], None
    for r in rows:
        key = (r['group'], r['family'])
        lead = [r['group'], r['family']] if key != prev else ['', '']
        prev = key
        md.append(
            lead
            + [
                f"{r['axis']} Q{r['bin']}",
                f"{r['lo']:.1f}-{r['hi']:.1f}",
                r['n_entries'],
                f"{r['sd_ref']:.{dp}f}",
                _fmt_ms(r['ratio'], dp),
                f"{r['pct_wider']:.0f}",
                f"{r['prior_ratio']:.{dp}f}",
            ]
        )
    return tabulate(md, headers=headers, tablefmt='pipe', stralign='right', disable_numparse=True)


def render_binned_tex(rows: list[dict], dp: int = 3) -> str:
    header = (
        r'\mathrm{group} & \mathrm{prior\ family} & \mathrm{bin} & \mathrm{range} & '
        r'\mathrm{entries} & \mathrm{SD}_{\mathrm{ref}} & \mathrm{SD\text{-}ratio} & '
        r'\%\,\mathrm{wider} & \mathrm{prior\ ratio}'
    )
    lines = [
        r'\begin{tabular}{lllrr|crr}',
        r'    \toprule',
        f'    {header} \\\\',
        r'    \midrule',
    ]
    prev = None
    for r in rows:
        key = (r['group'], r['family'])
        if prev is not None and key != prev:
            lines.append(r'    \midrule')
        lead = (
            (rf"\texttt{{{r['group']}}}", rf"\texttt{{{r['family']}}}") if key != prev else ('', '')
        )
        prev = key
        m, s = r['ratio']
        ratio = r'\textrm{NA}' if m != m else f'${m:.{dp}f} \\pm {s:.{dp}f}$'
        lines.append(
            rf"    {lead[0]} & {lead[1]} & \texttt{{{r['axis']} Q{r['bin']}}} & "
            rf"${r['lo']:.1f}\text{{--}}{r['hi']:.1f}$ & {r['n_entries']} & "
            rf"${r['sd_ref']:.{dp}f}$ & {ratio} & {r['pct_wider']:.0f} & "
            rf"${r['prior_ratio']:.{dp}f}$ \\"
        )
    lines += [r'    \bottomrule', r'\end{tabular}', '']
    return '\n'.join(lines)


def trend_report(rows: list[dict]) -> list[str]:
    """Lowest- vs highest-information bin per (group, family): does the prior effect decay?

    This is the actual prediction under correct Bayesian behaviour - not merely that the
    posterior widens with the prior, but that it stops doing so once the data dominate.
    """
    out = []
    seen: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        seen.setdefault((r['group'], r['family']), []).append(r)
    for (group, family), group_rows in seen.items():
        lo = min(group_rows, key=lambda r: r['bin'])
        hi = max(group_rows, key=lambda r: r['bin'])
        ceiling = lo['prior_ratio']
        r_lo, r_hi = lo['ratio'][0], hi['ratio'][0]
        # fraction of the no-data ceiling that survives in each tail of the info axis
        frac_lo = (r_lo - 1.0) / (ceiling - 1.0) if ceiling > 1.0 else float('nan')
        frac_hi = (r_hi - 1.0) / (ceiling - 1.0) if ceiling > 1.0 else float('nan')
        verdict = 'DECAYS' if r_hi < r_lo else 'flat/rising'
        out.append(
            f'[{group}] {family}: {lo["axis"]} Q{lo["bin"]}={r_lo:.3f} '
            f'({frac_lo:.0%} of ceiling {ceiling:.3f}) -> Q{hi["bin"]}={r_hi:.3f} '
            f'({frac_hi:.0%}) [{verdict}]'
        )
    return out


def monotonicity_report(pooled: dict, lf: int) -> list[str]:
    """PASS/FAIL per consecutive family pair: does the wider prior widen the posterior?

    Uses the same statistic as the table's SD-ratio column - the median over entries of the
    *paired* ratio sd_b/sd_a - rather than a ratio of medians.  Each entry is the same
    parameter of the same dataset under two priors, so pairing is exact and the two readings
    must not be allowed to disagree in sign on near-tied families.
    """
    out = []
    for _, param_key, families in active_groups(lf):
        order = ' < '.join(FAMILY_LABELS.get(f, f) for f in families)
        out.append(f'[{PARAM_LABELS[param_key]}] prior spread ordering: {order}')
        for a, b in zip(families, families[1:]):
            sd_a = pooled['sd'][param_key][a]
            sd_b = pooled['sd'][param_key][b]
            ratio = float(np.median(sd_b / np.maximum(sd_a, 1e-12)))
            prior_ratio = PRIOR_SD[b] / PRIOR_SD[a]
            status = 'PASS' if ratio > 1.0 else 'FAIL'
            out.append(
                f'  {FAMILY_LABELS.get(a, a)} -> {FAMILY_LABELS.get(b, b)}: '
                f'SD-ratio={ratio:.3f} (prior {prior_ratio:.3f}) [{status}]'
            )
    return out


# ---------------------------------------------------------------------------
# CLI / main


def setup() -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser(description='Prior-family sensitivity of the MB posterior.')
    parser.add_argument('--family', type=str, default='n', choices=list(FAMILY_NAMES))
    parser.add_argument('--sizes', type=str, nargs='+', default=DEFAULT_SIZES, choices=DEFAULT_SIZES)
    parser.add_argument('--prefix', type=str, default='latest')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--n_samples', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n_bins', type=int, default=4,
                        help='quantile bins of the info axis (n/d, m/q, n); 0 disables the breakdown')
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

    sizes = [s for s in cfg.sizes if BEST_SEEDS.get((FAMILY_NAMES[family], s)) is not None]
    per_size = [r for r in (collect_size(cfg, family, s, device) for s in sizes) if r is not None]
    if not per_size:
        logger.error('No sizes evaluated.')
        return

    pooled = pool_sizes(per_size)
    rows = spread_rows(pooled, lf)
    spread_md = render_spread_md(rows, dp=cfg.decimals)
    report = monotonicity_report(pooled, lf)

    print('\n=== Posterior spread by prior family (median ± MAD over active entries) ===\n')
    print(spread_md)
    print()
    print('\n'.join(report))

    rows_binned = binned_rows(pooled, lf, cfg.n_bins) if cfg.n_bins > 0 else []
    binned_md, trend = '', []
    if rows_binned:
        binned_md = render_binned_md(rows_binned, dp=cfg.decimals)
        trend = trend_report(rows_binned)
        print('\n=== Prior-family effect by data information (quantile bins) ===\n')
        print(binned_md)
        print()
        print('\n'.join(trend))

    stem = f'prior_families_{family}'
    md = [
        f'# Prior-family sensitivity ({family})\n',
        f'Sizes: {", ".join(sizes)}. Data and all other hyperparameters held fixed; one family '
        'index overwritten across the test set per row. Posterior moments in standardized '
        "space (τ's units), draws equal-weight. Ratios are against the narrowest-prior family "
        'of each group; ``prior ratio`` is the no-data ceiling implied by the prior SDs.\n',
        spread_md,
        '',
        '## Monotonicity\n',
        '```',
        *report,
        '```',
        '',
    ]
    tex = render_spread_tex(rows, dp=cfg.decimals)
    if rows_binned:
        md += [
            '## Effect by data information\n',
            'Entries split into quantile bins of the information available per parameter - '
            'n/d for β, m/q for σ_rfx, n for σ_ε. The size regimes set effect-size capacity '
            '(max_d/max_q) and share one dataset-shape profile, so this axis varies within '
            'every size rather than between them. A correctly Bayesian model tracks the prior '
            'ratio in the lowest bin and 1.0 in the highest.\n',
            binned_md,
            '',
            '### Decay of the prior effect\n',
            '```',
            *trend,
            '```',
            '',
        ]
        tex += '\n' + render_binned_tex(rows_binned, dp=cfg.decimals)
    (outdir / f'{stem}.md').write_text('\n'.join(md) + '\n')
    (outdir / f'{stem}.tex').write_text(tex)
    logger.info('Saved tables to %s', outdir / f'{stem}.md')


if __name__ == '__main__':
    main()
