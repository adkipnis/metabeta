"""Post-hoc benchmark: all refinement methods on a common dataset subset.

Conditions (Normal)
-------------------
raw          : raw flow samples
is           : global IS with PSIS
isFull       : joint IS with PSIS - full=True adds the rfx prior and local log q to the
               weight, so it targets the exact joint posterior; expected to degenerate as
               the rfx dimension (m × q) grows, but is a valid candidate now that the
               2026-07-28 log-det fix makes log q_l trustworthy
isMarginal   : Rao-Blackwellised marginal SNIS (Normal only) - exact marginal weights with
               correlated Σ_rfx + LKJ prior, rfx redrawn from the exact conditional
isLaplace    : Laplace analog of isMarginal (Bernoulli/Poisson only) - nAGQ=1-style
               approximate marginal weights + Laplace-Gaussian conditional rfx redraw
isIS2        : isLaplace with the Laplace marginal replaced by its unbiased IS² estimate
               (IS2_N_INNER draws per group), so the weights target the exact posterior, as
               imhPM's chain does; MetaBeta.sample(refine='is') for GLMMs. Runs on --device.
               Added 2026-11-07.
rbAttach     : rfx attachment only (Bernoulli/Poisson only) - uniform weights, flow rfx
               replaced by Laplace conditional draws (zero weight bias)
imhMarginal  : IMH mode='marginal' (Normal, Rao-Blackwellised) or 'global' (other). Note:
               'global' still degrades calibration vs raw/is on non-Normal likelihoods (it
               never MH-corrects rfx - see metabeta/posthoc/metropolis.py's TODO); 'joint'
               was tried too and was worse (acceptance collapses with many groups). Neither
               is a real fix - see metropolis.py's "Findings" docstring section for the
               root-cause analysis (argmax chain init, inconsistent marginal target).
               NB: those findings predate the 2026-07-28 log-det fix (log q entered every
               IMH weight), so IMH is being re-evaluated in the post-fix ablation.
imhGlobal    : IMH mode='global' on Normal (same biased pseudo-target as 'is'); for
               non-Normal families this is already what imhMarginal falls back to, so the
               condition is Normal-only.
imhLaplace   : IMH mode='laplace' (Bernoulli/Poisson only) - Laplace-marginal weights
               (same pseudo-target as isLaplace) with a Laplace conditional rfx redraw
               after acceptance; the GLMM analog of Normal's imhMarginal. Added
               2026-07-29 for the large/huge regimes where isLaplace's PSIS guardrail
               falls back on 13-50% of datasets (rejection has no fallback mode).
imhPM        : pseudo-marginal IMH (Bernoulli/Poisson only; the GLMM default since
               2026-09-26) - imhLaplace with the Laplace marginal replaced by its unbiased IS²
               estimate (IS2_N_INNER draws per group, posthoc/laplace_glmm.py), so the chain
               targets the exact posterior; each kept state's rfx get one iterated-SIR move,
               so rejected steps do not repeat the rfx vector (without it the rfx were
               under-covered at large/huge acceptance 0.14-0.35). Added 2026-09-25.
imhMarginal+moves, imhPM+moves : imhMarginal (Normal) / imhPM (Bernoulli/Poisson) followed by
               pseudo-marginal random-walk moves on the datasets whose IMH min bulk ESS is below
               150 (posthoc/metropolis.py, LocalMoves; utils/posterior_eval.py, MOVES_RW), for flow
               under-coverage the IMH cannot fix (it only revisits pool members).
svgd         : SVGD with per-dim bandwidth + cosine LR decay - opt in with --include-svgd,
               off by default (too slow to be practically useful: ~40s/dataset, and gives
               a fraction of a nat of marginal-log-p improvement over the flow samples it starts
               from - see metabeta/outputs/results/ablation/*.md for reference numbers)
coldNuts     : NUTS results extracted from test.nuts.npz (pre-computed, no rerun) - only
               available with --split=test
warmNuts     : warm-started NUTS seeded by the MB-IMH posterior (imhMarginal for Normal,
               imhLaplace for GLMMs): the IMH draws provide chain start points and the
               initial mass matrix (see posthoc/warmnuts.py). Runs live per dataset -
               no precomputed fits needed - and caches each fit in
               {data_dir}/fits_warm_{run}/warm_imh_{split}__{idx}.npz, so reruns are
               free. Opt in with --include-warmnuts (slow on the first pass);
               --wn-refit ignores the cache.

Note: 'laplace'/'laplaceIS' and 'cd' (coordinate descent) conditions were removed
along with metabeta/posthoc/laplace.py and metabeta/posthoc/coordinate.py, which
were deprecated in 3c5b7af2. The 'isRM' resample-move condition (Normal only) was
cut 2026-08-08 before ever entering a campaign: its ~(1 + K)-sweep fresh-flow-draw
cost made it slower than simply running warm-started NUTS, which targets the exact
posterior; ResampleMoveSampler still lives in posthoc/importance.py.

By default this evaluates every (family, size) combination in BEST_SEEDS on the
*entire* validation split (valid.npz), capped by --n-datasets if given. IMH and
warmNuts are self-contained (settings below); only the opt-in svgd condition
imports its run function from benchmarks/ lazily, since that directory is
gitignored and absent on cluster clones.

Data loading uses Collection + collate_grouped so that per-dataset unpadded
dicts are available for NUTS-based methods.

Results are printed to stdout and also written as markdown to
metabeta/outputs/results/ablation/{family}_{size}.md (one file per model).
The 'Average' row of every table follows the paper convention (PAPER_AVERAGE_EXCLUDE):
it omits the rfx correlations, like the oracle tables; the paper's ablation tables are
built from these markdown files.

Run from repo root:
    uv run python experiments/posthoc/ablation.py
    uv run python experiments/posthoc/ablation.py --sizes small --families normal bernoulli
    uv run python experiments/posthoc/ablation.py --n-datasets 32 --include-svgd --include-warmnuts
"""

import argparse
import contextlib
import io
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from metabeta.utils.experiments import DATA_DIR, REPO_ROOT

# Make the opt-in benchmark wrapper (svgd) importable without installing
# benchmarks as a package; imported lazily in main() since benchmarks/ is gitignored
# and absent on cluster clones.
sys.path.insert(0, str(REPO_ROOT / 'benchmarks'))
# Reuse the checkpoint-seed mapping maintained for published joint checkpoints.
sys.path.insert(0, str(REPO_ROOT / 'scripts'))

from build_ckpt import BEST_SEEDS, _ckpt_dir                           # noqa: E402

from metabeta.evaluation.summary import get_summary, summary_table
from metabeta.models.approximator import Approximator
from metabeta.utils.evaluation import (
    SUMMARY_SUFFIX,
    EvaluationSummary,
    simulator_clipped,
    subset_proposal,
)
from metabeta.posthoc.importance import ImportanceSampler, weights_tag
from metabeta.posthoc.laplace_glmm import LaplaceImportanceSampler
from metabeta.posthoc.metropolis import IS2_N_INNER, MetropolisSampler, suggest_pool_size
from metabeta.posthoc.warmnuts import WarmNuts, _stack_proposals, needs_escalation
from metabeta.utils.config import ApproximatorConfig
from metabeta.utils.dataloader import Collection, collate_grouped, subset_batch, to_device
from metabeta.utils.fits import fit_path, load_fits
from metabeta.utils.results import Proposal, concat_proposals_batch
from metabeta.utils.constants import has_sigma_eps
from metabeta.utils.padding import unpad
from metabeta.utils.posterior_cache import load_proposal_cache, mask_tag
from metabeta.utils.posterior_eval import MOVES_RW
from metabeta.utils.preprocessing import rescale_data
from metabeta.utils.warmfit import cache_path, load_fit, save_fit

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
FAMILY_INITIAL = {'normal': 'n', 'bernoulli': 'b', 'poisson': 'p'}
LIKELIHOOD_FAMILY = {'normal': 0, 'bernoulli': 1, 'poisson': 2}
RESULTS_DIR = REPO_ROOT / 'metabeta' / 'outputs' / 'results' / 'ablation'

# (IMH mode, n_inner, local moves) per imh* condition; imhMarginal resolves to 'marginal'
# (Normal) or 'global' (GLMM) at run time. n_inner > 0 (imhPM) makes the chain pseudo-marginal.
IMH_CONDITIONS = {
    'imhMarginal': ('marginal', 0, None),
    'imhGlobal': ('global', 0, None),
    'imhLaplace': ('laplace', 0, None),
    'imhPM': ('laplace', IS2_N_INNER, None),
    'imhMarginal+moves': ('marginal', 0, MOVES_RW),
    'imhPM+moves': ('laplace', IS2_N_INNER, MOVES_RW),
}
CONDITIONS = (
    'raw',
    'is',
    'isFull',
    'isMarginal',
    'isLaplace',
    'isIS2',
    'rbAttach',
    *IMH_CONDITIONS,
)
OPT_IN_CONDITIONS = ('svgd', 'coldNuts', 'warmNuts')  # flags or the test split add them


# fmt: off
def setup() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sizes', nargs='+', default=['small', 'medium'], choices=['small', 'medium', 'large', 'huge'], help='data/model sizes to evaluate')
    p.add_argument('--families', nargs='+', default=['normal', 'bernoulli', 'poisson'], choices=['normal', 'bernoulli', 'poisson'], help='likelihood families to evaluate')
    p.add_argument('--split', choices=['valid', 'test'], default='valid', help='npz split to evaluate on; only "test" has coldNuts fits')
    p.add_argument('--prefix', type=str, default='latest', help='checkpoint prefix to load and to match evaluate.py MB caches against (latest = the checkpoint of the oracle tables and figures)')
    p.add_argument('--device', type=str, default='cpu', help='device for flow sampling and the IMH refinements (summaries stay on cpu)')
    p.add_argument('--batch-size', type=int, default=4, help='sub-batch size for torch-based methods')
    p.add_argument('--n-datasets', type=int, default=None, help='cap on datasets per model (default: use the entire split)')
    p.add_argument('--n-samples', type=int, default=4000, help='flow samples for torch-based methods (raw/is/svgd) and the IMH proposal pool (4 chains x n/4 steps); 4000 matches the paper benchmarks and the NUTS draw count')
    p.add_argument('--skip', nargs='+', default=[], choices=[*CONDITIONS, *OPT_IN_CONDITIONS], help='conditions to skip (e.g. --skip is)')
    p.add_argument('--only', nargs='+', default=None, choices=[*CONDITIONS, *OPT_IN_CONDITIONS], help='run only these conditions; results go to {family}_{size}_{only}.md so existing full-run mds are not overwritten')
    p.add_argument('--include-svgd', action='store_true', help='also run the (slow) SVGD condition')
    p.add_argument('--include-warmnuts', action='store_true', help='also run the warm-started NUTS condition (slow on the first pass; per-dataset fits are cached)')
    p.add_argument('--wn-refit', action='store_true', help='ignore cached warm-NUTS fits and re-sample')
    p.add_argument('--refresh-summaries', action='store_true', help='recompute per-condition evaluation summaries even when a fresh cache exists (use after changing metrics or condition code)')
    return p.parse_args()
# fmt: on


def build_models(families: list[str], sizes: list[str], prefix: str) -> list[dict]:
    models = []
    for family in families:
        for size in sizes:
            seed = BEST_SEEDS.get((family, size))
            if seed is None:
                print(f'[SKIP] no BEST_SEEDS entry for ({family}, {size})')
                continue
            models.append(
                dict(
                    label=f'{family.capitalize()} ({size})',
                    family=family,
                    size=size,
                    ckpt=_ckpt_dir(family, size, seed) / f'{prefix}.pt',
                    data_dir=DATA_DIR / f'{size}-{FAMILY_INITIAL[family]}-sampled',
                    likelihood_family=LIKELIHOOD_FAMILY[family],
                )
            )
    return models


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def load_model(ckpt: Path) -> tuple[Approximator, int]:
    payload = torch.load(ckpt, map_location='cpu', weights_only=False)
    model_cfg = ApproximatorConfig(**payload['model_cfg'])
    model = Approximator(model_cfg)
    model.load_state_dict(payload['model_state'])
    model.eval()
    return model, payload['epoch']


def load_data(path: Path, n_limit: int | None) -> tuple[list, list[dict], dict, dict]:
    """Load up to n_limit datasets (or the entire split if n_limit is None).

    Returns
    -------
    items        : list of Collection items; used to build sub-batches
    ds_list      : list of fully-unpadded numpy dicts for NUTS / build_pymc
    tensor_batch : single collated tensor dict, un-rescaled (for NUTS flow init)
    full_batch   : rescaled tensor_batch (ground truth for evaluation)
    """
    # no reference fits merged: the NUTS fit decompresses to ~6.5 GB (nuts_rfx) and only
    # run_nuts_from_npz needs it, so it loads test.nuts.npz lazily itself
    col = Collection(path, permute=False)
    n = len(col) if n_limit is None else min(n_limit, len(col))
    items = [col[i] for i in range(n)]
    tensor_batch = collate_grouped(items)

    ds_list = []
    for i in range(n):
        ds = {k: v[i] for k, v in col.raw.items()}
        sizes = {k: ds[k] for k in 'dqmn'}
        ds_list.append(unpad(ds, sizes))

    return items, ds_list, tensor_batch, rescale_data(tensor_batch)


def collect_proposals(
    model: Approximator,
    items: list,
    n_samples: int,
    batch_size: int,
    device: str = 'cpu',
) -> tuple[list, list]:
    """Draw rescaled flow proposals in sub-batches; return (proposals, batches).

    Sampling runs on ``device``; proposals and batches are returned on cpu, where the
    posthoc methods and summaries run.
    """
    proposals, batches = [], []
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            batch = collate_grouped(items[i : i + batch_size])
            # to_device mutates its dict in place - pass a shallow copy so `batch`
            # keeps its cpu tensors for rescale() and the posthoc methods
            proposal = model.estimate(to_device(dict(batch), device), n_samples=n_samples)
            proposal.to('cpu')
            proposal.rescale(batch['sd_y'])
            batch = rescale_data(batch)
            proposals.append(proposal)
            batches.append(batch)
    return proposals, batches


# ---------------------------------------------------------------------------
# Cached MB posterior samples (reuse evaluate.py's cache when available)
# ---------------------------------------------------------------------------


def build_batches(items: list, batch_size: int) -> list:
    """Rescaled data sub-batches (model-independent), aligned with the proposal sub-batches."""
    batches = []
    for i in range(0, len(items), batch_size):
        batches.append(rescale_data(collate_grouped(items[i : i + batch_size])))
    return batches


def find_mb_cache(
    data_dir: Path, split: str, run_name: str, n_needed: int, prefix: str
) -> Path | None:
    """Smallest MB posterior-sample cache with >= n_needed samples for this checkpoint/split.

    Matches the full-split caches written by evaluate.py (partition.mb.{run}_{prefix}
    _s{n}_seed{s}_k{k}.npz); ignores masked-subset caches (e.g. real_posterior.py's
    ``test-<hash>.mb.*``) since those never match the ``{split}.mb.`` prefix.
    """
    best, best_s = None, None
    for path in data_dir.glob(f'{split}.mb.{run_name}_{prefix}_s*.npz'):
        match = re.search(r'_s(\d+)_seed\d+_k\d+\.npz$', path.name)
        if match is None:
            continue
        s = int(match.group(1))
        if s >= n_needed and (best_s is None or s < best_s):
            best, best_s = path, s
    return best


def _cache_fresh(cache: Path, data_path: Path, ckpt: Path) -> bool:
    """True if the cache is at least as new as the data file and the checkpoint."""
    ref_mtime = 0.0
    for ref in (data_path, ckpt):
        if ref.exists():
            ref_mtime = max(ref_mtime, ref.stat().st_mtime)
    return cache.stat().st_mtime >= ref_mtime


def _trim_proposal(p: Proposal, n_samples: int, m: int) -> Proposal:
    """Trim a batch-sliced cached proposal to n_samples draws and m local groups.

    The merged cache pads local groups to the split-wide max_m; ``m`` is the sub-batch's
    own padding (from collate_grouped), so [:, :m] keeps every real group and drops only
    the extra split-wide padding. Flow draws are i.i.d., so the first n_samples are a
    valid subsample when the cache holds more than requested.
    """
    global_data = {'samples': p.samples_g[:, :n_samples, :].contiguous()}
    local_data = {'samples': p.samples_l[:, :m, :n_samples, :].contiguous()}
    if 'log_prob' in p.data['global']:
        global_data['log_prob'] = p.data['global']['log_prob'][:, :n_samples].contiguous()
    if 'log_prob' in p.data['local']:
        local_data['log_prob'] = p.data['local']['log_prob'][:, :m, :n_samples].contiguous()
    corr = p._corr_rfx
    if corr is not None:
        corr = corr[:, :n_samples].contiguous()
    trimmed = Proposal(
        {'global': global_data, 'local': local_data},
        has_sigma_eps=p.has_sigma_eps,
        d_corr=p.d_corr,
        corr_rfx=corr,
    )
    trimmed.reff = p.reff
    return trimmed


def split_merged_proposal(merged: Proposal, batches: list, n_samples: int) -> list:
    """Split a merged full-split cache into per-sub-batch proposals aligned with ``batches``."""
    proposals = []
    start = 0
    for batch in batches:
        b = batch['X'].shape[0]
        m = batch['rfx'].shape[1]
        sliced = merged.slice_b(start, start + b)
        proposals.append(_trim_proposal(sliced, n_samples, m))
        start += b
    return proposals


def load_or_sample_proposals(
    model: Approximator,
    items: list,
    n_samples: int,
    data_dir: Path,
    split: str,
    run_name: str,
    data_path: Path,
    ckpt: Path,
    prefix: str,
    batch_size: int,
    device: str = 'cpu',
) -> tuple[list, list]:
    """Reuse evaluate.py's cached MB samples when a fresh, large-enough cache exists."""
    cache = find_mb_cache(data_dir, split, run_name, n_samples, prefix)
    if cache is not None and _cache_fresh(cache, data_path, ckpt):
        try:
            merged, _ = load_proposal_cache(cache)
        except (KeyError, ValueError) as exc:
            # e.g. version-1 caches written before the 2026-07-28 log-det fix
            print(f'  MB samples (n={n_samples}): invalid cache {cache.name} ({exc}); sampling')
            return collect_proposals(model, items, n_samples, batch_size, device)
        if merged.samples_g.shape[0] >= len(items):
            batches = build_batches(items, batch_size)
            proposals = split_merged_proposal(merged, batches, n_samples)
            print(f'  MB samples (n={n_samples}): loaded cache {cache.name}')
            return proposals, batches
        print(
            f'  MB samples (n={n_samples}): cache {cache.name} has too few datasets '
            f'({merged.samples_g.shape[0]} < {len(items)}); sampling from model'
        )
    else:
        reason = 'no matching cache' if cache is None else f'stale cache {cache.name}'
        print(f'  MB samples (n={n_samples}): {reason}; sampling from model')
    return collect_proposals(model, items, n_samples, batch_size, device)


# ---------------------------------------------------------------------------
# Per-condition summary cache
# ---------------------------------------------------------------------------
# Each condition's EvaluationSummary (and the diagnostic lines printed above its
# table) is cached in the data dir, keyed by condition/checkpoint/split/sample
# count - the predictive checks (PSIS-LOO over every observation) dominate a
# rerun otherwise. Freshness follows _cache_fresh (data file + checkpoint mtime);
# --refresh-summaries forces recomputation after code changes.


def _abl_summary_base(data_dir: Path, split: str, cond: str, run_name: str, prefix: str, n_s: int):
    # IS/IMH-derived summaries also key on the weight definition (WEIGHTS_VERSION)
    return data_dir / f'summary_{split}_abl_{cond}_{run_name}_{prefix}_s{n_s}{weights_tag(cond)}'


def load_abl_summary(base: Path, n_ds: int, refs: tuple, refresh: bool):
    """Return (summary, diag_text) from a fresh cache, or None."""
    if refresh:
        return None
    pt = Path(f'{base}{SUMMARY_SUFFIX}')
    if not pt.exists():
        return None
    ref_mtime = max((r.stat().st_mtime for r in refs if r.exists()), default=0.0)
    if pt.stat().st_mtime < ref_mtime:
        return None
    try:
        summary = EvaluationSummary.load(pt)
    except (KeyError, ValueError, RuntimeError):
        return None
    if summary.per_dataset.posterior_nll.shape[0] != n_ds:
        return None
    diag_path = Path(f'{base}.diag.txt')
    diag = diag_path.read_text() if diag_path.exists() else ''
    print(f'  [cached summary] loaded {pt.name}')
    return summary, diag


def save_abl_summary(base: Path, summary: EvaluationSummary, diag: str) -> None:
    summary.save(Path(f'{base}{SUMMARY_SUFFIX}'))
    if diag:
        Path(f'{base}.diag.txt').write_text(diag)


# Paper convention (matches experiments/evaluation/oracle_posterior.py::flatten_active_params):
# the 'Average' row runs over fixed effects, rfx scales, rfx and sigma_eps;
# the rfx correlations are exempt because every method identifies them poorly, and their
# up-to-q(q-1)/2 dimensions would otherwise dominate the dimension-weighted average. The
# per-class Corr(RFX) row is still printed. Unlike the oracle tables, all datasets of the split are
# kept (no NUTS-convergence subset): the ablation scores against the ground truth. Only the
# simulator-clipped ones leave (kept_scorer).
PAPER_AVERAGE_EXCLUDE = ('corr_rfx',)


def abl_table(summary: EvaluationSummary, lf: int) -> str:
    return summary_table(summary, lf, exclude_from_average=PAPER_AVERAGE_EXCLUDE)


def kept_scorer(full_batch: dict, keep: np.ndarray, lf: int):
    """get_summary of a full-split proposal on the datasets ``keep`` selects: simulator-clipped
    Poisson datasets leave the ablation, since NUTS fits another likelihood there
    (utils.evaluation.simulator_clipped)."""
    batch = full_batch if keep.all() else subset_batch(full_batch, keep)

    def score(proposal: Proposal) -> EvaluationSummary:
        kept = proposal if keep.all() else subset_proposal(proposal, keep)
        return get_summary(kept, batch, likelihood_family=lf)

    return score


def run_raw(proposals, score, lf, summary_cache=None):
    if summary_cache is None:
        summary_cache = score(concat_proposals_batch(proposals))
    print(abl_table(summary_cache, lf))
    return summary_cache, ''


def _weight_health(proposal) -> str:
    k = proposal.pareto_k
    if k is None:
        return ''
    fallback = proposal.is_results.get('fallback')
    frac = fallback.float().mean().item() if fallback is not None else 0.0
    eff = proposal.efficiency
    eff_str = f'{eff.mean():.2f}' if eff is not None else 'n/a'
    return (
        f'  pareto_k mean={k.mean():.2f}  max={k.max():.2f}  '
        f'fallback={frac:.0%}  efficiency mean={eff_str}\n'
    )


def run_is(proposals, batches, score, lf, full=False, marginal=False, rb_redraw=False):
    out = []
    with torch.no_grad():
        for p, batch in zip(proposals, batches):
            sampler = ImportanceSampler(
                batch,
                full=full,
                corr_prior=True,
                marginal=marginal,
                rb_redraw=rb_redraw,
                pareto=True,
                likelihood_family=lf,
            )
            # slice-copy so is_results / redrawn rfx don't mutate the shared proposals
            out.append(sampler(p.slice_b(0, p.samples_g.shape[0])))
    proposal = concat_proposals_batch(out)
    diag = _weight_health(proposal)
    print(diag, end='')
    summary = score(proposal)
    print(abl_table(summary, lf))
    return summary, diag


# IMH settings: 4 × (n_samples // 4) proposals, so IMH reuses the flow pool of the SNIS
# conditions; the default --n-samples 4000 gives 4 × 1000 steps (3,900 kept), the paper's
# benchmark pool. Burnin follows MetropolisSampler.
IMH_N_CHAINS = 4
IMH_N_STEPS = 250
IMH_BURNIN = 25


def imh_sample_count(n_samples: int) -> tuple[int, int]:
    """(n_steps, pool size) for IMH given the flow sample budget; pool = chains × steps."""
    n_steps = n_samples // IMH_N_CHAINS
    if n_steps <= IMH_BURNIN:
        raise ValueError(f'--n-samples {n_samples} leaves <= {IMH_BURNIN} steps per chain')
    return n_steps, IMH_N_CHAINS * n_steps


def refine_imh(
    mode,
    proposals,
    batches,
    lf,
    n_steps=IMH_N_STEPS,
    n_inner=0,
    device='cpu',
    moves=None,
):
    """Run IMH on each sub-batch on `device`; return (merged CPU Proposal, accept rates,
    moved datasets or None)."""
    imh_proposals, accept_rates, moved = [], [], []
    for p, batch in zip(proposals, batches):
        # slice-copy before moving, so the shared pool proposals stay on the CPU
        p = p.slice_b(0, p.samples_g.shape[0])
        p.to(device)
        sampler = MetropolisSampler(
            to_device(batch, device),
            n_chains=IMH_N_CHAINS,
            n_steps=n_steps,
            burnin=IMH_BURNIN,
            mode=mode,
            likelihood_family=lf,
            n_inner=n_inner,
            moves=moves,
        )
        p_out, diag = sampler(p)
        p_out.to('cpu')
        imh_proposals.append(p_out)
        accept_rates.append(diag['accept_rate'].cpu())
        moved.append(diag['moved'])
    moved = torch.cat(moved) if moves is not None else None
    return concat_proposals_batch(imh_proposals), torch.cat(accept_rates, dim=0), moved


def run_imh(
    mode,
    proposals,
    batches,
    score,
    lf,
    n_steps=IMH_N_STEPS,
    n_inner=0,
    device='cpu',
    moves=None,
):
    t0 = time.perf_counter()
    proposal, accept, moved = refine_imh(
        mode,
        proposals,
        batches,
        lf,
        n_steps=n_steps,
        n_inner=n_inner,
        device=device,
        moves=moves,
    )
    t1 = time.perf_counter()

    suggested = suggest_pool_size(accept)
    n_ds = sum(b['y'].shape[0] for b in batches)
    diag = (
        f'  Acceptance  mean={accept.mean():.3f}  '
        f'min={accept.min():.3f}  max={accept.max():.3f}  '
        f'time={t1 - t0:.1f}s ({(t1 - t0) / n_ds:.1f}s/dataset)\n'
        f'  Suggested pool size  median={int(suggested.median())}  max={int(suggested.max())}  '
        f'(run used s={IMH_N_CHAINS * n_steps})\n'
    )
    if moved is not None:
        diag += f'  Local moves on {int(moved.sum())}/{moved.numel()} datasets (IMH ESS gate)\n'
    print(diag, end='')
    summary = score(proposal)
    print(abl_table(summary, lf))
    return summary, diag, proposal


# Warm-started NUTS: 4 × 250 = 1000 posterior draws to match the other conditions'
# sample count; tune=500 suffices because the MB-IMH seed provides start points in
# the typical set and a pre-adapted mass matrix (see posthoc/warmnuts.py).
WN_CHAINS = 4
WN_TUNE = 500
WN_DRAWS = 250
WN_SAMPLES = WN_CHAINS * WN_DRAWS


def _wn_samples_to_proposal(samples: dict, lf: int) -> Proposal:
    """Rebuild a b=1 Proposal (standardized space) from cached warm-NUTS arrays."""
    has_se = has_sigma_eps(lf)
    ffx = torch.as_tensor(samples['ffx'])                       # (n_s, d)
    sigma_rfx = torch.as_tensor(samples['sigma_rfx'])           # (n_s, q)
    parts = [ffx, sigma_rfx]
    if has_se:
        parts.append(torch.as_tensor(samples['sigma_eps']).unsqueeze(-1))   # (n_s, 1)
    samples_g = torch.cat(parts, dim=-1).unsqueeze(0)           # (1, n_s, D)

    rfx = torch.as_tensor(samples['rfx'])                       # (n_s, m, q)
    samples_l = rfx.permute(1, 0, 2).unsqueeze(0)               # (1, m, n_s, q)
    n_s, m = ffx.shape[0], rfx.shape[1]

    proposed = {
        'global': {'samples': samples_g, 'log_prob': torch.zeros(1, n_s)},
        'local': {'samples': samples_l, 'log_prob': torch.zeros(1, m, n_s)},
    }
    corr = None
    if 'corr_rfx' in samples:
        corr = torch.as_tensor(samples['corr_rfx']).unsqueeze(0)   # (1, n_s, q, q)
    return Proposal(proposed, has_sigma_eps=has_se, corr_rfx=corr)


def run_warm_nuts_live(refined, tensor_batch, score, ds_list, lf, fits_dir, label, refit):
    """Warm-started NUTS per dataset, seeded by the MB-IMH proposal ``refined``.

    ``refined`` is the seed Proposal in rescaled (evaluation) space, or a zero-argument
    callable producing it: the seed is only materialised when some dataset actually has
    to be (re)fit, so a run whose fits are all cached skips the IMH refinement entirely.
    PyMC models the standardized ds dicts, so the seed proposal is mapped back by
    dividing out sd_y. Each dataset's fit is cached as {fits_dir}/{label}__{idx}.npz
    (standardized space, so the cache is independent of the evaluation rescaling).
    """
    n_ds = len(ds_list)
    n_expected = WN_CHAINS * WN_DRAWS

    std = None

    def seed() -> Proposal:
        nonlocal std
        if std is None:
            base = refined() if callable(refined) else refined
            # slice_b builds a fresh data dict and rescale reassigns into it, so the
            # shared refined proposal is not mutated
            std = base.slice_b(0, n_ds)
            std.rescale(1.0 / tensor_batch['sd_y'][:n_ds])
        return std

    per_ds, diags = [], []
    n_cached = 0
    t0 = time.perf_counter()
    for i, ds in enumerate(ds_list):
        cache = cache_path(fits_dir, label, i)
        samples = diag = None
        if cache.exists() and not refit:
            samples, diag = load_fit(cache)
            if samples['ffx'].shape[0] != n_expected:
                samples = diag = None   # stale cache from different WN settings
            elif needs_escalation(diag['max_rhat'], diag['min_ess']) and not diag.get(
                'escalated', False
            ):
                # pre-escalation fit with poor diagnostics - refit with rescue
                samples = diag = None
            else:
                n_cached += 1
        if samples is None:
            t_ds = time.perf_counter()
            wn = WarmNuts(ds, n_chains=WN_CHAINS, tune=WN_TUNE, draws=WN_DRAWS)
            p, wn_diag = wn(seed(), b_idx=i)
            m = int(ds['m'])
            samples = {
                'ffx': p.ffx[0].numpy(),  # (n_s, d)
                'sigma_rfx': p.sigma_rfx[0].numpy(),  # (n_s, q)
                'rfx': p.samples_l[0, :m].permute(1, 0, 2).numpy(),  # (n_s, m, q)
                'corr_rfx': p.corr_rfx[0].numpy(),  # (n_s, q, q)
            }
            if p.has_sigma_eps:
                samples['sigma_eps'] = p.sigma_eps[0].numpy()           # (n_s,)
            diag = {
                'n_div': wn_diag['n_divergences'],
                'max_rhat': wn_diag['max_rhat'],
                'min_ess': wn_diag['min_ess'],
                'min_ess_t': wn_diag['min_ess_t'],
                'reff': wn_diag['reff'],
                'escalated': wn_diag.get('escalated', False),
                'wall_s': time.perf_counter() - t_ds,
            }
            save_fit(cache, samples, diag)
            esc = '  [escalated]' if diag['escalated'] else ''
            print(
                f'\r  ds={i + 1}/{n_ds}  div={diag["n_div"]:4.0f}  '
                f'rhat={diag["max_rhat"]:.3f}  wall={diag["wall_s"]:.1f}s{esc}',
                end='',
                flush=True,
            )
        per_ds.append(_wn_samples_to_proposal(samples, lf))
        diags.append(diag)
    if n_cached < n_ds:
        print()
    t1 = time.perf_counter()

    total_divs = sum(int(dg['n_div']) for dg in diags)
    n_escalated = sum(bool(dg.get('escalated', False)) for dg in diags)
    wall = np.array([dg['wall_s'] for dg in diags], dtype=np.float64)
    rhat = np.array([dg['max_rhat'] for dg in diags], dtype=np.float64)
    reff = float(np.mean([dg.get('reff', 1.0) for dg in diags]))
    diag = (
        f'  divergences={total_divs}  reff={reff:.3f}  '
        f'max_rhat median={np.nanmedian(rhat):.3f}  '
        f'escalated={n_escalated}/{n_ds}  '
        f'sampling time/ds={np.nansum(wall) / n_ds:.1f}s  '
        f'({n_cached}/{n_ds} from cache, wall {t1 - t0:.1f}s)\n'
    )
    print(diag, end='')

    target_d = tensor_batch['ffx'].shape[-1]
    target_q = tensor_batch['sigma_rfx'].shape[-1]
    merged = _stack_proposals(per_ds, target_d=target_d, target_q=target_q)
    merged.rescale(tensor_batch['sd_y'][:n_ds])
    merged.reff = reff
    summary = score(merged)
    print(abl_table(summary, lf))
    return summary, diag


def run_is_laplace(proposals, batches, score, lf, attach_only=False, n_inner=0, device='cpu'):
    out = []
    with torch.no_grad():
        for p, batch in zip(proposals, batches):
            # slice-copy before moving, so the shared pool proposals stay on the CPU
            p = p.slice_b(0, p.samples_g.shape[0])
            p.to(device)
            sampler = LaplaceImportanceSampler(
                to_device(dict(batch), device),
                attach_only=attach_only,
                corr_prior=True,
                pareto=True,
                likelihood_family=lf,
                n_inner=n_inner,
            )
            p_out = sampler(p)
            p_out.to('cpu')
            out.append(p_out)
    proposal = concat_proposals_batch(out)
    diag = _weight_health(proposal)
    print(diag, end='')
    summary = score(proposal)
    print(abl_table(summary, lf))
    return summary, diag


def _nuts_summary_cache(npz_path: Path, n_ds: int) -> EvaluationSummary | None:
    """Cached full-split NUTS summary written by evaluate.py, if fresh and matching n_ds.

    Loading it skips the ~6.5 GB nuts_rfx materialization and the get_summary pass over
    NUTS's ~4000 draws, which otherwise dominates coldNuts runtime. Only returned when the
    cache covers exactly n_ds datasets (i.e. ablation runs the whole split, uncapped), so it
    stays comparable with the other conditions.
    """
    partition = npz_path.name.split('.')[0]
    summary_path = npz_path.parent / f'summary_{partition}_nuts{SUMMARY_SUFFIX}'
    fit_mtime = fit_path(npz_path, 'nuts').stat().st_mtime
    if not summary_path.exists() or summary_path.stat().st_mtime < fit_mtime:
        return None
    try:
        summary = EvaluationSummary.load(summary_path)
    except (KeyError, ValueError, RuntimeError):
        return None
    if summary.per_dataset.posterior_nll.shape[0] != n_ds:
        return None
    print(f'  [cached summary] loaded {summary_path.name}')
    return summary


def _mb_summary_cache(
    data_dir: Path,
    split: str,
    run_name: str,
    prefix: str,
    n_samples: int,
    n_ds: int,
    ckpt: Path,
) -> EvaluationSummary | None:
    """Cached MB (raw-flow) summary written by evaluate.py, if fresh and matching n_ds.

    The raw condition is just the MB checkpoint's flow samples, which evaluate.py already
    summarised - so reuse that summary instead of recomputing get_summary. Matched by
    checkpoint/prefix/n_samples (seed, k, and pred-coverage flag are globbed since ablation
    does not fix them); only returned for the full uncapped split (n_ds match).
    """
    pattern = (
        f'summary_{split}_mb_{run_name}_{prefix}_s{n_samples}_seed*_k*_predcov*_all{SUMMARY_SUFFIX}'
    )
    ref_mtime = ckpt.stat().st_mtime if ckpt.exists() else 0.0
    for summary_path in sorted(data_dir.glob(pattern)):
        if summary_path.stat().st_mtime < ref_mtime:
            continue
        try:
            summary = EvaluationSummary.load(summary_path)
        except (KeyError, ValueError, RuntimeError):
            continue
        if summary.per_dataset.posterior_nll.shape[0] != n_ds:
            continue
        print(f'  [cached summary] loaded {summary_path.name}')
        return summary
    return None


def run_nuts_from_npz(
    npz_path: Path, ds_list: list, tensor_batch: dict, score, lf: int, full_split: bool
):
    """Extract pre-computed NUTS results from test.nuts.npz and evaluate. The full-split summary
    cache is only read and written when ``score`` scores every dataset (``full_split``)."""
    n_ds = len(ds_list)
    has_se = has_sigma_eps(lf)

    cached = _nuts_summary_cache(npz_path, n_ds) if full_split else None
    if cached is not None:
        # only the tiny diagnostic arrays are needed; skip the ~6.5 GB nuts_rfx load entirely
        keys = ('nuts_divergences', 'nuts_duration', 'nuts_ess', 'nuts_sigma_rfx')
        data = load_fits(npz_path, 'nuts', keys=keys)
        nuts_divergences = data['nuts_divergences'][:n_ds]
        nuts_duration = data['nuts_duration'][:n_ds]
        nuts_ess = data['nuts_ess'][:n_ds]
        n_s = data['nuts_sigma_rfx'].shape[-1]
        total_divs = int(np.asarray(nuts_divergences).sum())
        total_time = float(np.asarray(nuts_duration, dtype=np.float64).sum())
        reff = float(nuts_ess.mean() / n_s)
        print(
            f'  divergences={total_divs}  reff={reff:.3f}  time/ds={total_time / n_ds:.1f}s  '
            f'(total={total_time:.0f}s)'
        )
        print(abl_table(cached, lf))
        return

    # load each member once (nuts_rfx alone is ~6.5 GB); slice to n_ds and downcast to
    # float32 immediately
    keys = (
        'nuts_ffx',
        'nuts_sigma_rfx',
        'nuts_sigma_eps',
        'nuts_rfx',
        'nuts_corr_rfx',
        'nuts_divergences',
        'nuts_duration',
        'nuts_ess',
    )
    data = load_fits(npz_path, 'nuts', keys=keys)
    n_total = data['nuts_divergences'].shape[0]
    nuts_ffx = data['nuts_ffx'][:n_ds].astype(np.float32)
    nuts_sigma_rfx = data['nuts_sigma_rfx'][:n_ds].astype(np.float32)
    nuts_sigma_eps = data['nuts_sigma_eps'][:n_ds].astype(np.float32) if has_se else None
    nuts_rfx = data['nuts_rfx'][:n_ds].astype(np.float32)
    nuts_corr_rfx = data['nuts_corr_rfx'][:n_ds].astype(np.float32)
    nuts_divergences = data['nuts_divergences'][:n_ds]
    nuts_duration = data['nuts_duration'][:n_ds]
    nuts_ess = data['nuts_ess'][:n_ds]
    del data

    proposals = []
    total_divs = 0
    total_time = 0.0

    n_s = nuts_ffx.shape[-1]
    for i, ds in enumerate(ds_list):
        d_i = int(ds['d'])
        q_i = int(ds['q'])
        m_i = int(ds['m'])

        ffx = torch.as_tensor(nuts_ffx[i, :d_i, :]).T                          # (n_s, d_i)
        sigma_rfx = torch.as_tensor(nuts_sigma_rfx[i, :q_i, :]).T              # (n_s, q_i)
        parts = [ffx, sigma_rfx]
        if has_se:
            sigma_eps = torch.as_tensor(nuts_sigma_eps[i, 0, :])
            parts.append(sigma_eps.unsqueeze(-1))                               # (n_s, 1)
        samples_g = torch.cat(parts, dim=-1).unsqueeze(0)                      # (1, n_s, D)

        rfx_raw = torch.as_tensor(nuts_rfx[i, :q_i, :m_i, :])                  # (q_i, m_i, n_s)
        samples_l = rfx_raw.permute(1, 2, 0).unsqueeze(0)                      # (1, m_i, n_s, q_i)

        corr_rfx = torch.as_tensor(
            nuts_corr_rfx[i, :, :, :q_i, :q_i]
        )                                                                        # (1, n_s, q_i, q_i)

        proposed = {
            'global': {'samples': samples_g, 'log_prob': torch.zeros(1, n_s)},
            'local': {'samples': samples_l, 'log_prob': torch.zeros(1, m_i, n_s)},
        }
        proposals.append(Proposal(proposed, has_sigma_eps=has_se, corr_rfx=corr_rfx))
        total_divs += int(nuts_divergences[i].sum())
        total_time += float(nuts_duration[i])

    reff = float(nuts_ess.mean() / n_s)
    print(
        f'  divergences={total_divs}  reff={reff:.3f}  time/ds={total_time / n_ds:.1f}s  '
        f'(total={total_time:.0f}s)'
    )

    target_d = tensor_batch['ffx'].shape[-1]
    target_q = tensor_batch['sigma_rfx'].shape[-1]
    merged = _stack_proposals(proposals, target_d=target_d, target_q=target_q)
    del proposals  # the stacked copy is all the summary needs (several GB at huge)
    merged.rescale(tensor_batch['sd_y'][:n_ds])
    merged.reff = reff
    summary = score(merged)

    # write the full-split summary back under the plain name evaluate.py and
    # _nuts_summary_cache use, so the inline recompute only ever happens once per
    # data dir (evaluate.py's multi-model runs only write masked-subset caches)
    if full_split and n_ds == n_total:
        partition = npz_path.name.split('.')[0]
        summary_path = npz_path.parent / f'summary_{partition}_nuts{SUMMARY_SUFFIX}'
        summary.save(summary_path)
        print(f'  [cached summary] saved {summary_path.name}')

    print(abl_table(summary, lf))


class _Tee:
    """Write to multiple streams at once (used to mirror stdout into a buffer)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> None:
        for s in self.streams:
            s.write(data)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


def _render_terminal(text: str) -> str:
    """Collapse '\\r'-based progress overwrites (tqdm.write) to their final state."""
    return '\n'.join(line.split('\r')[-1] for line in text.split('\n'))


def main() -> None:
    args = setup()
    models = build_models(args.families, args.sizes, args.prefix)

    # benchmarks/ is gitignored (absent on cluster clones) - only require it for
    # the opt-in condition that lives there
    if args.include_svgd:
        from eval_svgd import run_svgd

    conditions = list(CONDITIONS)
    if args.include_svgd:
        conditions.append('svgd')
    if args.split == 'test':
        conditions.append('coldNuts')
    if args.include_warmnuts:
        conditions.append('warmNuts')
    conditions = [c for c in conditions if c not in args.skip]
    if args.only is not None:
        conditions = [c for c in conditions if c in args.only]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for cfg in models:
        lf = cfg['likelihood_family']
        buf = io.StringIO()
        with contextlib.redirect_stdout(_Tee(sys.stdout, buf)):
            # fixed seed per model: flow sampling and the IMH accept/reject draws are
            # stochastic, so this keeps cached summaries consistent with what a rerun
            # would produce
            torch.manual_seed(0)
            model, epoch = load_model(cfg['ckpt'])
            model.to(args.device)
            print(f'\n{"#" * 70}')
            print(
                f'#  {cfg["label"]}  (epoch={epoch}  params={model.n_params:,}  '
                f'd_ffx={model.d_ffx}  d_rfx={model.d_rfx})'
            )
            print(f'{"#" * 70}')

            data_path = cfg['data_dir'] / f'{args.split}.npz'
            items, ds_list, tensor_batch, full_batch = load_data(data_path, args.n_datasets)
            n_ds = len(ds_list)
            print(
                f'Datasets: {n_ds}  |  n_samples (flow-based): {args.n_samples}  |  '
                f'data: {data_path.name}'
            )
            print('(per-method settings: see individual eval_*.py benchmarks)\n')
            # where the simulator clipped (Poisson) the reference fits another likelihood
            keep = ~simulator_clipped(data_path)[:n_ds]
            if not keep.all():
                print(f'Simulator-clipped datasets left out: {np.flatnonzero(~keep).tolist()}\n')
            score = kept_scorer(full_batch, keep, lf)

            run_name = cfg['ckpt'].parent.name
            # IMH requires exactly N_CHAINS × N_STEPS samples - draw a dedicated set.
            imh_n_steps, imh_n_samples = imh_sample_count(args.n_samples)
            # every condition but coldNuts (the NUTS fit alone) needs the flow draws; at huge each
            # set holds ~10 GB, so a coldNuts-only run skips them
            proposals = batches = imh_proposals = imh_batches = None
            if set(conditions) - {'coldNuts'}:
                proposals, batches = load_or_sample_proposals(
                    model,
                    items,
                    args.n_samples,
                    cfg['data_dir'],
                    args.split,
                    run_name,
                    data_path,
                    cfg['ckpt'],
                    args.prefix,
                    args.batch_size,
                    args.device,
                )
                imh_proposals, imh_batches = load_or_sample_proposals(
                    model,
                    items,
                    imh_n_samples,
                    cfg['data_dir'],
                    args.split,
                    run_name,
                    data_path,
                    cfg['ckpt'],
                    args.prefix,
                    args.batch_size,
                    args.device,
                )

            # IMH-refined proposals by mode, kept for the warmNuts seed so the
            # refinement is not recomputed when the imh* condition already ran
            imh_refined: dict[str, Proposal] = {}

            for cond in conditions:
                if cond == 'isMarginal' and lf != 0:
                    continue  # exact marginal requires the Normal likelihood
                laplace_conds = (
                    'isLaplace',
                    'isIS2',
                    'rbAttach',
                    'imhLaplace',
                    'imhPM',
                    'imhPM+moves',
                )
                if cond in laplace_conds and lf == 0:
                    continue  # Normal has the exact marginal - Laplace is for GLMMs
                if cond == 'imhGlobal' and lf != 0:
                    continue  # non-Normal imhMarginal already runs mode='global'
                if cond == 'imhMarginal+moves' and lf != 0:
                    continue  # moves need a global-space target; GLMMs run imhPM+moves
                print('=' * 65)
                print(f'  {cond}')
                print('=' * 65)

                # svgd (external) and coldNuts (own cache) bypass the summary cache
                if cond == 'svgd':
                    run_svgd(proposals, batches, full_batch, lf)
                    print()
                    continue
                if cond == 'coldNuts':
                    run_nuts_from_npz(data_path, ds_list, tensor_batch, score, lf, keep.all())
                    print()
                    continue

                n_s_cond = (
                    imh_n_samples
                    if cond.startswith('imh')
                    else WN_SAMPLES
                    if cond == 'warmNuts'
                    else args.n_samples
                )
                cache_base = _abl_summary_base(
                    cfg['data_dir'], args.split, cond, run_name, args.prefix, n_s_cond
                )
                if not keep.all():
                    cache_base = cache_base.with_name(f'{cache_base.name}_{mask_tag(keep)}')
                cached = load_abl_summary(
                    cache_base, int(keep.sum()), (data_path, cfg['ckpt']), args.refresh_summaries
                )
                if cached is not None:
                    summary, diag = cached
                    if diag:
                        print(diag, end='')
                    print(abl_table(summary, lf))
                    print()
                    continue

                if cond == 'raw':
                    mb_summary = (
                        _mb_summary_cache(
                            cfg['data_dir'],
                            args.split,
                            run_name,
                            args.prefix,
                            args.n_samples,
                            n_ds,
                            cfg['ckpt'],
                        )
                        if keep.all()
                        else None
                    )
                    summary, diag = run_raw(proposals, score, lf, summary_cache=mb_summary)
                elif cond == 'is':
                    summary, diag = run_is(proposals, batches, score, lf)
                elif cond == 'isFull':
                    summary, diag = run_is(proposals, batches, score, lf, full=True)
                elif cond == 'isMarginal':
                    summary, diag = run_is(
                        proposals, batches, score, lf, marginal=True, rb_redraw=True
                    )
                elif cond == 'isLaplace':
                    summary, diag = run_is_laplace(proposals, batches, score, lf)
                elif cond == 'isIS2':
                    summary, diag = run_is_laplace(
                        proposals, batches, score, lf, n_inner=IS2_N_INNER, device=args.device
                    )
                elif cond == 'rbAttach':
                    summary, diag = run_is_laplace(proposals, batches, score, lf, attach_only=True)
                elif cond in IMH_CONDITIONS:
                    mode, n_inner, moves = IMH_CONDITIONS[cond]
                    if cond == 'imhMarginal':
                        mode = 'marginal' if lf == 0 else 'global'
                    summary, diag, refined = run_imh(
                        mode,
                        imh_proposals,
                        imh_batches,
                        score,
                        lf,
                        n_steps=imh_n_steps,
                        n_inner=n_inner,
                        device=args.device,
                        moves=moves,
                    )
                    # cache the refined proposal for warmNuts seeding, but keep imhPM's
                    # pseudo-marginal draws out of the 'laplace' slot imhLaplace seeds from
                    if n_inner == 0 and moves is None:
                        imh_refined[mode] = refined
                elif cond == 'warmNuts':
                    # seed from the marginal-target MB-IMH posterior (the quality
                    # winner per family); if its condition was skipped or served from
                    # the summary cache, the refinement runs lazily, i.e. only when some
                    # dataset lacks a valid cached warm fit
                    wn_mode = 'marginal' if lf == 0 else 'laplace'

                    def wn_seed(mode=wn_mode):
                        refined = imh_refined.get(mode)
                        if refined is None:
                            print(f'  refining flow proposal with IMH (mode={mode})')
                            refined, _, _ = refine_imh(
                                mode,
                                imh_proposals,
                                imh_batches,
                                lf,
                                n_steps=imh_n_steps,
                                device=args.device,
                            )
                            imh_refined[mode] = refined
                        return refined

                    summary, diag = run_warm_nuts_live(
                        wn_seed,
                        tensor_batch,
                        score,
                        ds_list,
                        lf,
                        cfg['data_dir'] / f'fits_warm_{run_name}',
                        f'warm_imh_{args.split}',
                        args.wn_refit,
                    )
                save_abl_summary(cache_base, summary, diag)
                print()

        # --only runs get their own file so partial passes never clobber a full-run md;
        # non-default sample counts are tagged too so pool-size sweeps don't clobber
        # each other
        tag = '' if args.only is None else '_' + '-'.join(args.only)
        if args.n_samples != 1000:
            tag += f'_s{args.n_samples}'
        md_path = RESULTS_DIR / f'{cfg["family"]}_{cfg["size"]}{tag}.md'
        md_path.write_text(
            f'# {cfg["label"]} posthoc ablation\n\n```\n{_render_terminal(buf.getvalue())}\n```\n'
        )
        print(f'[saved] {md_path}')


if __name__ == '__main__':
    main()
