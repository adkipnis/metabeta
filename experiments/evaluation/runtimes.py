"""Runtime comparison: metabeta vs NUTS, ADVI, Pathfinder and Laplace, per size regime.

Every size uses its regime-matched checkpoint (BEST_SEEDS from scripts/build_ckpt.py) on its
own test set, the same arrangement as the misspecification studies.  The cross-product of the
old script - every model against every test set - is no longer meaningful: the size presets
now define *disjoint* d bands (small 1-4, medium 5-8, large 9-12, huge 13-16), so a smaller
model cannot represent a single dataset of a larger regime, and the cross terms are empty.

Three things the median speedup alone does not say, and that the tables below report:

  1. **The tail.** NUTS wall time is heavy-tailed (worst datasets run 10-25x its median);
     the raw flow's is essentially flat, because its cost tracks the architecture, not the
     data.  Reported as median / p95 / mean over the slowest 5% / max.
  2. **The tail is where NUTS also fails.** The slowest 5% of NUTS runs have a far lower
     convergence rate than the bulk, so the reference spends its largest wall-clock budget
     exactly where it returns an unusable posterior.  ``t/converged`` (total wall time divided
     by the number of converged datasets) prices a *usable* posterior rather than a run.
  3. **Laplace is the fast classical baseline, not NUTS.** Omitting it flatters the speedup.
     The defensible claim is Laplace-class latency at NUTS-class calibration, which the oracle
     and agreement tables support; runtime alone does not.

metabeta appears as four rows, all timed per dataset with a batch of one (the latency
comparable to the per-dataset wall times the fit backends record).  Two are operating modes a
user gets, two are the components of the default one:

  * **MB^0** - the raw flow a user gets with ``refine=False``: one amortized forward pass and
    ``n_samples`` draws, the local posterior flow among them (``MetaBeta.sample`` draws
    ``local=True`` when it does not refine).
  * **MBG** - the global pass alone: the same forward pass drawing only the global flow
    (``local=False``), i.e. the proposal the default pipeline hands to IMH.
  * **IMH** - the head: rescaling, the IMH chains on ``device`` (4 chains, burn-in 25, in the
    rescaled space, as the oracle/real benchmarks run it; with the '+moves' presets default also
    the local moves where the IMH ESS is low) and the copy of the refined draws back to the
    host.  Because the head marginalizes the rfx out of the target and reimputes them from
    their analytical conditional at the accepted globals, it needs no local-flow draws - which
    is why MBG can skip the local posterior network.
  * **MB** - the default pipeline, MBG + IMH timed as one region (``MetaBeta.sample`` passes
    ``local=False`` whenever it refines).  MB is therefore *not* MB^0 plus a head: the local
    flow is paid only by MB^0, and on CPU - where it is the dominant cost for the discrete
    families - MB can be the faster of the two modes.  The speedups of the reliability table
    are against MB, the posterior a user actually gets by default.

Not timed here, and deliberately so: batching several datasets through one forward pass, and
recomputing the analytical MAP/EB statistics that condition the summarizer instead of reading
the precomputed ones the batch carries.  Both are one-line statements in the paper - the fit is
data-only, so its cost is checkpoint-independent, and the batched cost of the default pipeline
is what the oracle benchmark's time column reports.

Timings are cached next to test.npz, keyed by checkpoint/prefix/samples/seed/device, and
invalidated when the data or the checkpoint is newer.  A cached timing is only as good as the
machine state that produced it: pass ``--refresh_cache`` for a clean campaign.

NUTS appears twice: ``NUTS0`` is the PyMC-default budget (level 0 of the ladder) and ``NUTS``
the composite competitor, per dataset the cheapest level that converged with the cumulative
wall time of the escalation.  Convergence is the single ``nuts_converged`` criterion of the
``nuts2`` reference.  ADVI/Pathfinder rows exclude datasets whose fit failed
(``{tag}_failed``, up to 50/512 for bernoulli ADVI); their stored durations time a run that
produced nothing.

Usage (from repo root):
    uv run python experiments/evaluation/runtimes.py --family n --device cuda
    uv run python experiments/evaluation/runtimes.py --family p --sizes small medium
    uv run python experiments/evaluation/runtimes.py --family b --ds_type real --no_plot
    uv run python experiments/evaluation/runtimes.py --family n --max_datasets 8   # smoke test
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from scipy.interpolate import PchipInterpolator
from tabulate import tabulate
from tqdm import tqdm

from metabeta.models.approximator import Approximator
from metabeta.utils.dataloader import Collection, collate_grouped, to_device
from metabeta.utils.device import set_device, synchronize_device
from metabeta.utils.evaluation import reference_converged
from metabeta.utils.experiments import DATA_DIR, RESULTS_DIR, REPO_ROOT
from metabeta.utils.fits import fit_path, load_fits
from metabeta.utils.logger import setup_logging
from metabeta.utils.plot import DPI, PALETTE, save_plot
from metabeta.utils.posterior_eval import (
    IMH_METHODS,
    load_model,
    posthoc_defaults,
    refine_proposal,
    valid_methods,
)
from metabeta.utils.preprocessing import rescale_data
from metabeta.utils.sampling import set_seed
from metabeta.utils.warmfit import n_params

# Reuse the checkpoint-seed mapping maintained for published joint checkpoints.
sys.path.insert(0, str(REPO_ROOT / 'scripts'))

from build_ckpt import BEST_SEEDS, _ckpt_dir  # noqa: E402

logger = logging.getLogger(__name__)

OUT_DIR = RESULTS_DIR
FAMILY_NAMES = {'n': 'normal', 'b': 'bernoulli', 'p': 'poisson'}
DEFAULT_SIZES = ['small', 'medium', 'large', 'huge']

# metabeta first, then the reference methods from cheap to expensive.
MB_FLOW = 'MB0'  # raw flow posterior, global + local flow (the paper's MB^0)
MB_GLOBAL = 'MBG'  # the global pass alone (local=False), the proposal handed to IMH
MB_HEAD = 'IMH'  # the IMH head on that proposal (MB minus MBG, per dataset)
MB_DEFAULT = 'MB'  # the default pipeline, MBG + IMH timed as one region (the paper's MB)
MB_METHODS = [MB_FLOW, MB_GLOBAL, MB_HEAD, MB_DEFAULT]
FIT_METHODS = ['LAPLACE', 'PATHFINDER', 'ADVI', 'NUTS0', 'NUTS']
FIT_TAG = {  # test.{tag}.npz per method; NUTS0 = ladder level 0, NUTS = composite
    'LAPLACE': 'laplace',
    'PATHFINDER': 'pathfinder1',
    'ADVI': 'advi1',
    'NUTS0': 'nuts0',
    'NUTS': 'nuts',
}
METHOD_ORDER = MB_METHODS + FIT_METHODS
METHOD_LABELS = {
    MB_FLOW: 'MB^0',
    MB_GLOBAL: 'global pass',
    MB_HEAD: 'IMH head',
    MB_DEFAULT: 'MB',
    'LAPLACE': 'Laplace',
    'PATHFINDER': 'Pathfinder',
}
TEX_LABELS = {
    MB_FLOW: r'\MBz{}',
    MB_GLOBAL: r'$\boldsymbol\Pi_g$',
    MB_HEAD: r'\texttt{IMH}',
    MB_DEFAULT: r'\texttt{MB}',
    'LAPLACE': r'\texttt{Laplace}',
    'PATHFINDER': r'\texttt{Pathfinder}',
}

# fraction of the slowest runs summarised separately; 5% of 512 datasets is 26 datasets,
# enough for a stable mean and small enough to still be a tail
TAIL_FRAC = 0.05

# label and color of each method in the figure, in legend order; the parts of MB and the
# PyMC-default budget appear in the tables only
FIGURE_STYLE = {
    MB_FLOW: ('MB$^0$', PALETTE[0]),
    MB_DEFAULT: ('MB', PALETTE[4]),
    'LAPLACE': ('Laplace', PALETTE[2]),
    'PATHFINDER': ('PF', PALETTE[5]),
    'ADVI': ('ADVI', PALETTE[1]),
    'NUTS': ('NUTS', PALETTE[3]),
}


# ---------------------------------------------------------------------------
# Reference runtimes (already stored per dataset in test.{tag}.npz)


def load_references(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Per-dataset (durations, success masks, NUTS-converged mask) from the fit files of ``path``.

    Only the small diagnostic arrays are read; the posterior samples stay on disk.
    """
    durations: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=True) as raw:
        n = int(np.asarray(raw['d']).reshape(-1).shape[0])
    for method in FIT_METHODS:
        tag = FIT_TAG[method]
        if not fit_path(path, tag).exists():
            continue
        fit = load_fits(path, tag, keys=(f'{tag}_duration', f'{tag}_failed'))
        durations[method] = np.asarray(fit[f'{tag}_duration'], dtype=np.float64).reshape(-1)
        masks[method] = (
            ~np.asarray(fit[f'{tag}_failed']).reshape(-1).astype(bool)
            if f'{tag}_failed' in fit
            else np.ones(n, dtype=bool)
        )
    conv = reference_converged(path)
    return durations, masks, np.ones(n, dtype=bool) if conv is None else conv


def nuts_draw_count(family: str, sizes: list[str], ds_type: str) -> int:
    """Total NUTS draws per dataset, read from the first available fit file.

    metabeta's cost scales with the number of draws, so a runtime comparison is only fair at
    matched sample counts; deriving the default from the reference keeps the two in step
    without a magic constant that silently drifts from the fit campaign.
    """
    for size in sizes:
        path = DATA_DIR / f'{size}-{family}-{ds_type}' / 'test.npz'
        if not (path.exists() and fit_path(path, 'nuts').exists()):
            continue
        return int(load_fits(path, 'nuts', keys=('nuts_ffx',))['nuts_ffx'].shape[-1])
    raise FileNotFoundError(
        f'no fit file with NUTS draws found for family {family!r}; pass --n_samples explicitly'
    )


# ---------------------------------------------------------------------------
# metabeta timing


def reset_rng(model: Approximator, seed: int) -> None:
    """Reset base-distribution RNGs so repeated runs draw identical samples."""
    posteriors = [model.posterior_g]
    if hasattr(model, 'posterior_l'):
        posteriors.append(model.posterior_l)
    for posterior in posteriors:
        base = posterior.base_dist
        if hasattr(base, 'base') and hasattr(base.base, 'rng'):
            base.base.rng = np.random.default_rng(seed)  # type: ignore[union-attr]


def pipeline_once(
    model: Approximator,
    batch: dict[str, torch.Tensor],
    n_samples: int,
    method: str | None,
    lf: int,
    device: torch.device,
    rescale: bool,
    time_flow: bool = True,
) -> tuple[float, float, float]:
    """Time the MB operating modes on one device-resident batch of one.

    Returns ``(flow_seconds, global_seconds, mb_seconds)``, each bracketed by a device
    synchronisation.  The first and the last are *independent* end-to-end latencies (the two
    modes are not add-ons to one another); the middle one is a split of the last:

      * ``flow_seconds`` - MB^0, the raw flow a user gets with ``refine=False``: one amortized
        pass with the local posterior flow sampled (``MetaBeta.sample`` draws ``local=True`` when it
        does not refine).  NaN when ``time_flow`` is False (already cached).
      * ``global_seconds`` - the global pass alone: the proposal drawn WITHOUT the local flow
        (``MetaBeta.sample`` passes ``local=False`` whenever it refines, since 'marginal'/'laplace'
        redraw the rfx from their conditional at the accepted globals).
      * ``mb_seconds`` - MB, the default pipeline: that proposal, then rescaled and refined -
        the IMH chains on ``device`` and the copy of the refined draws back to the host
        (``refine_proposal`` returns on the CPU).  ``mb_seconds - global_seconds`` is the head.
    """
    t_flow = float('nan')
    if time_flow:
        synchronize_device(device)
        t0 = time.perf_counter()
        raw = model.estimate(batch, n_samples=n_samples)
        synchronize_device(device)
        t_flow = time.perf_counter() - t0
        del raw
    if method is None:
        return t_flow, float('nan'), float('nan')

    synchronize_device(device)
    t1 = time.perf_counter()
    proposal = model.estimate(batch, n_samples=n_samples, local=False)
    synchronize_device(device)
    t_global = time.perf_counter() - t1
    if rescale:
        proposal.rescale(batch['sd_y'])
        batch = rescale_data(batch)
    refined = refine_proposal(method, proposal, batch, lf, batch['X'].shape[0], device=device)
    synchronize_device(device)
    t_mb = time.perf_counter() - t1
    del proposal, refined
    return t_flow, t_global, t_mb


def warmup(
    model: Approximator,
    batch: dict[str, torch.Tensor],
    n_samples: int,
    method: str | None,
    lf: int,
    device: torch.device,
    seed: int,
    rescale: bool,
) -> None:
    """Untimed pass through the full pipeline, absorbing one-time init before any timing.

    Mirrors ``posterior_eval._warmup_model`` and ``evaluate.py._warmup_mb_batch`` for the flow,
    and additionally runs the refinement once so its first Cholesky/einsum kernels and lazy
    allocations do not land in the first timed dataset.  Uses the full ``n_samples`` because
    IMH needs a pool larger than chains x burn-in.  The CPU/CUDA RNG state is restored
    afterwards so the warm-up cannot shift the draws that follow it.
    """
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        reset_rng(model, seed)
        pipeline_once(model, batch, n_samples, method, lf, device, rescale)
    finally:
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


@torch.no_grad()
def time_latency(
    model: Approximator,
    col: Collection,
    idxs: list[int],
    n_samples: int,
    method: str | None,
    lf: int,
    device: torch.device,
    seed: int,
    rescale: bool,
    time_flow: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-dataset (MB^0 flow, global pass, MB pipeline) wall times with a batch of one.

    ``no_grad`` rather than ``inference_mode``: the analytical MAP fit inside the model runs
    ``loss.backward()`` under ``torch.enable_grad()``, which inference mode forbids.
    """
    flow = np.full(len(idxs), np.nan)
    glob = np.full(len(idxs), np.nan)
    mb = np.full(len(idxs), np.nan)

    warm_batch = to_device(collate_grouped([col[idxs[0]]]), device)
    warmup(model, warm_batch, n_samples, method, lf, device, seed, rescale)
    del warm_batch

    parts = (['MB^0'] if time_flow else []) + ([f'MB({method})'] if method else [])
    label = ' & '.join(parts)
    for i, idx in enumerate(tqdm(idxs, desc=f'  {label}', leave=False)):
        batch = to_device(collate_grouped([col[idx]]), device)
        set_seed(seed)
        reset_rng(model, seed)
        flow[i], glob[i], mb[i] = pipeline_once(
            model, batch, n_samples, method, lf, device, rescale, time_flow
        )
        del batch
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    return flow, glob, mb


# ---------------------------------------------------------------------------
# Timing cache - a sibling of test.npz, like the posterior-sample caches


def cache_path(
    data_path: Path,
    ckpt_dir: Path,
    prefix: str,
    n_samples: int,
    seed: int,
    device: torch.device,
) -> Path:
    return data_path.parent / (
        f'runtimes.{ckpt_dir.name}_{prefix}_s{n_samples}_seed{seed}_{device.type}.json'
    )


def load_cache(path: Path, data_path: Path, ckpt_dir: Path, prefix: str) -> dict[str, float]:
    """Load cached timings, dropping them when data or checkpoint is newer."""
    if not path.exists():
        return {}
    ref_mtime = data_path.stat().st_mtime if data_path.exists() else 0.0
    ckpt_file = ckpt_dir / f'{prefix}.pt'
    if ckpt_file.exists():
        ref_mtime = max(ref_mtime, ckpt_file.stat().st_mtime)
    if path.stat().st_mtime < ref_mtime:
        logger.info('Timing cache %s is older than its data/checkpoint - recomputing', path)
        return {}
    with open(path) as f:
        raw = json.load(f)
    return {str(key): float(value) for key, value in raw.get('durations', {}).items()}


def save_cache(path: Path, cache: dict[str, float]) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps({'durations': dict(sorted(cache.items()))}, indent=2) + '\n')
    tmp.replace(path)


def cached_latencies(
    cache: dict[str, float],
    tags: tuple[str, str | None, str | None],
    idxs: list[int],
    compute,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-dataset (MB^0 flow, global pass, MB pipeline) timings for ``idxs``, computing only
    the uncached ones.

    ``tags`` are the cache tags of the raw flow, the global pass and the MB pipeline (the last
    two are None when no refinement runs).  ``compute(idxs, time_flow)`` times the missing
    datasets.  The raw flow is by far the most expensive region on CPU (it runs the local
    posterior flow), so a dataset whose flow timing is cached but whose pipeline split is not
    is retimed with ``time_flow=False``, keeping the cached flow value.
    """
    flow_tag, glob_tag, mb_tag = tags
    pipe_tags = [tag for tag in (glob_tag, mb_tag) if tag]
    flow = np.full(len(idxs), np.nan)
    glob = np.full(len(idxs), np.nan)
    mb = np.full(len(idxs), np.nan)
    missing_all: list[int] = []
    missing_pipe: list[int] = []
    for i, idx in enumerate(idxs):
        has_flow = f'{flow_tag}:{idx}' in cache
        has_pipe = all(f'{tag}:{idx}' in cache for tag in pipe_tags)
        if has_flow:
            flow[i] = cache[f'{flow_tag}:{idx}']
        if has_pipe and pipe_tags:
            glob[i] = cache[f'{glob_tag}:{idx}']
            mb[i] = cache[f'{mb_tag}:{idx}']
        if not has_flow:
            missing_all.append(i)
        elif not has_pipe:
            missing_pipe.append(i)

    for missing, time_flow in ((missing_all, True), (missing_pipe, False)):
        if not missing:
            continue
        flow_new, glob_new, mb_new = compute([idxs[i] for i in missing], time_flow)
        for i, f_val, g_val, m_val in zip(missing, flow_new, glob_new, mb_new):
            if time_flow:
                flow[i] = f_val
                cache[f'{flow_tag}:{idxs[i]}'] = float(f_val)
            if pipe_tags:
                glob[i] = g_val
                mb[i] = m_val
                cache[f'{glob_tag}:{idxs[i]}'] = float(g_val)
                cache[f'{mb_tag}:{idxs[i]}'] = float(m_val)
    if not missing_all and not missing_pipe and len(idxs):
        logger.info('%s: all %d timings cached', ' + '.join([flow_tag] + pipe_tags), len(idxs))
    return flow, glob, mb


# ---------------------------------------------------------------------------
# Per-cell collection


def refinement_method(cfg: argparse.Namespace, lf: int, data_id: str) -> str | None:
    """The IMH method timed for the MB row: ``--method`` or the family default (presets.yaml)."""
    requested = [cfg.method] if cfg.method else posthoc_defaults(lf)
    valid = valid_methods(requested, lf)
    if not valid:
        logger.warning(
            '%s: no valid refinement method for lf=%d (requested %s) - MB row skipped',
            data_id,
            lf,
            requested or '(none)',
        )
        return None
    return valid[0]


def collect_cell(
    cfg: argparse.Namespace,
    family: str,
    size: str,
    device: torch.device,
) -> list[dict] | None:
    """Per-dataset runtime records for one (family, size) regime, or None when unavailable."""
    data_id = f'{size}-{family}-{cfg.ds_type}'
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
    try:
        col = Collection(data_path, permute=False, max_d=model_cfg.max_d, max_q=model_cfg.max_q)
    except ValueError as exc:
        # regimes are matched by construction; a mismatch means the checkpoint map is wrong
        logger.warning('%s: checkpoint does not cover this regime (%s) - skipping', data_id, exc)
        return None
    lf = int(model_cfg.likelihood_family)
    method = refinement_method(cfg, lf, data_id)

    B = len(col)
    idxs = list(range(min(B, cfg.max_datasets))) if cfg.max_datasets else list(range(B))
    durations, masks, conv = load_references(data_path)
    logger.info(
        '%s: %d datasets (%d timed), %d NUTS-converged, d<=%d q<=%d, refinement %s',
        data_id,
        B,
        len(idxs),
        int(conv[idxs].sum()),
        model_cfg.max_d,
        model_cfg.max_q,
        method or '(none)',
    )
    if not col.has_stats:
        logger.warning(
            '%s: no precomputed stats - the MB^0 region includes the analytical MAP fit',
            data_id,
        )

    cache_file = cache_path(data_path, ckpt_dir, cfg.prefix, cfg.n_samples, cfg.seed, device)
    # a cached timing is only as good as the machine state that produced it, and nothing in the
    # key records that state - a contended node bakes its numbers in until asked to retime
    cache = {} if cfg.refresh_cache else load_cache(cache_file, data_path, ckpt_dir, cfg.prefix)

    rs = 'rs1' if cfg.rescale else 'rs0'
    # 'mb_' (not the old 'refine_'): the MB tag stores the full default-pipeline latency
    # (local=False draw + refinement), not a refinement region added on top of MB^0, so the
    # rename keeps pre-change caches from being read with the old semantics.  'global_' is the
    # first part of that same region (the local=False draw alone).
    tags = (
        'flow',
        f'global_{rs}' if method else None,
        f'mb_{method}_{rs}' if method else None,
    )
    flow, glob, mb = cached_latencies(
        cache,
        tags,
        idxs,
        lambda missing, time_flow: time_latency(
            model,
            col,
            missing,
            cfg.n_samples,
            method,
            lf,
            device,
            cfg.seed,
            cfg.rescale,
            time_flow,
        ),
    )
    save_cache(cache_file, cache)

    timings: dict[str, np.ndarray] = {MB_FLOW: flow}
    if method is not None:
        timings[MB_GLOBAL] = glob
        timings[MB_HEAD] = mb - glob
        timings[MB_DEFAULT] = mb

    records = []
    for i, idx in enumerate(idxs):
        ds = {key: int(col.raw[key][idx]) for key in ('d', 'q', 'm', 'n')}
        base = {
            'family': family,
            'size': size,
            'source': data_id,
            'config': f'{size}-{family}-mixed',
            'idx': idx,
            **ds,
            'n_params': n_params(ds['d'], ds['q'], ds['m']),
            'nuts_converged': bool(conv[idx]),
            # the settings that make a wall time what it is: without them a records file
            # cannot be told apart from one measured on other hardware or with another head
            'device': device.type,
            'ds_type': cfg.ds_type,
            'prefix': cfg.prefix,
            'n_samples': cfg.n_samples,
            'refine_method': method,
            'rescale': bool(cfg.rescale),
            # False means the MB^0 region also ran the analytical MAP fit
            'precomputed_stats': bool(col.has_stats),
        }
        per_method = [(m, values[i]) for m, values in timings.items()]
        for fit_method in FIT_METHODS:
            if fit_method not in durations:
                continue
            if not masks[fit_method][idx]:
                continue  # failed fit: its duration times a run that produced nothing
            per_method.append((fit_method, durations[fit_method][idx]))
        for method_name, duration in per_method:
            records.append({**base, 'method': method_name, 'duration': float(duration)})
    return records


# ---------------------------------------------------------------------------
# Aggregation


def tail_stats(durations: np.ndarray, frac: float = TAIL_FRAC) -> dict[str, float]:
    """Location and tail summaries of a runtime distribution."""
    finite = durations[np.isfinite(durations)]
    if not finite.size:
        return {key: float('nan') for key in ('median', 'p95', 'tail', 'max', 'total', 'mean')}
    n_tail = max(1, int(round(frac * finite.size)))
    tail = np.sort(finite)[-n_tail:]
    return {
        'median': float(np.median(finite)),
        'mean': float(finite.mean()),
        'p95': float(np.percentile(finite, 100 * (1 - frac))),
        'tail': float(tail.mean()),
        'max': float(finite.max()),
        'total': float(finite.sum()),
    }


def cell_rows(records: list[dict]) -> list[dict]:
    """One row per (size, method) with the runtime distribution and its tail."""
    rows = []
    sizes = [s for s in DEFAULT_SIZES if any(r['size'] == s for r in records)]
    for size in sizes:
        sized = [r for r in records if r['size'] == size]
        for j, method in enumerate(
            [m for m in METHOD_ORDER if any(r['method'] == m for r in sized)]
        ):
            durations = np.array([r['duration'] for r in sized if r['method'] == method])
            rows.append(
                {
                    'size': size,
                    'method': method,
                    'first': j == 0,
                    'n': len(durations),
                    **tail_stats(durations),
                }
            )
    return rows


def reliability_rows(records: list[dict]) -> list[dict]:
    """Per size: how NUTS' wall-clock cost concentrates where it also fails to converge.

    NUTS is the composite competitor (its wall time is the cumulative cost of escalating the
    ladder); "converged" is the ``nuts2`` reference criterion.
    ``t/conv`` is total NUTS wall time divided by the number of converged datasets - the cost
    of a *usable* posterior rather than of a run.  metabeta has no analogue because it does not
    fail, so its own median doubles as its cost per usable posterior.

    Speedups are against the default pipeline (MB: the local=False proposal plus IMH) when it
    was timed, since that is the posterior a user gets by default; pricing NUTS against the raw
    flow alone would flatter the comparison.  Falls back to MB^0 only when no refinement ran.
    """
    rows = []
    for size in [s for s in DEFAULT_SIZES if any(r['size'] == s for r in records)]:
        nuts = [r for r in records if r['size'] == size and r['method'] == 'NUTS']
        if not nuts:
            continue
        durations = np.array([r['duration'] for r in nuts])
        conv = np.array([r['nuts_converged'] for r in nuts])
        n_tail = max(1, int(round(TAIL_FRAC * len(durations))))
        slowest = np.argsort(durations)[-n_tail:]
        sized = [r for r in records if r['size'] == size]
        baseline = MB_DEFAULT if any(r['method'] == MB_DEFAULT for r in sized) else MB_FLOW
        mb = np.array([r['duration'] for r in sized if r['method'] == baseline])
        stats = tail_stats(durations)
        rows.append(
            {
                'size': size,
                'n': len(durations),
                'baseline': baseline,
                'pct_conv': 100.0 * conv.mean(),
                'pct_conv_tail': 100.0 * conv[slowest].mean(),
                't_per_conv': stats['total'] / max(int(conv.sum()), 1),
                'speedup_median': stats['median'] / np.median(mb) if mb.size else float('nan'),
                'speedup_tail': stats['tail'] / np.median(mb) if mb.size else float('nan'),
                'speedup_conv': (
                    stats['total'] / max(int(conv.sum()), 1) / np.median(mb)
                    if mb.size
                    else float('nan')
                ),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Tables


DIST_COLS = [
    ('median', 'median [s]'),
    ('p95', 'p95 [s]'),
    ('tail', 'worst 5% [s]'),
    ('max', 'max [s]'),
    ('total', 'total [s]'),
]


def _fmt(value: float, dp: int = 3) -> str:
    if value is None or value != value:
        return 'NA'
    if value >= 1000:
        return f'{value:.0f}'
    return f'{value:.{dp}f}'


def _md_label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def _tex_label(method: str) -> str:
    return TEX_LABELS.get(method, rf'\texttt{{{method}}}')


def render_dist_md(rows: list[dict], dp: int = 3) -> str:
    headers = ['size', 'method', 'n'] + [h for _, h in DIST_COLS]
    md = []
    for r in rows:
        # n is per row, not per size: ADVI drops the datasets whose fit failed
        size = r['size'] if r['first'] else ''
        md.append([size, _md_label(r['method']), r['n']] + [_fmt(r[k], dp) for k, _ in DIST_COLS])
    return tabulate(md, headers=headers, tablefmt='pipe', stralign='right')


def render_dist_tex(rows: list[dict], dp: int = 3) -> str:
    header = (
        r'\mathrm{size} & \mathrm{method} & $n$ & \mathrm{median} & p_{95} & '
        r'\mathrm{worst\,5\%} & \mathrm{max} & \mathrm{total}'
    )
    lines = [r'\begin{tabular}{llr|ccccc}', r'    \toprule', f'    {header} \\\\', r'    \midrule']
    for i, r in enumerate(rows):
        if r['first'] and i != 0:
            lines.append(r'    \midrule')
        size = rf"\texttt{{{r['size']}}}" if r['first'] else ''
        cells = ' & '.join(f'${_fmt(r[k], dp)}$' for k, _ in DIST_COLS)
        lines.append(rf"    {size} & {_tex_label(r['method'])} & {r['n']} & {cells} \\")
    lines += [r'    \bottomrule', r'\end{tabular}', '']
    return '\n'.join(lines)


RELIABILITY_COLS = [
    ('baseline', 'MB row'),
    ('pct_conv', '% conv'),
    ('pct_conv_tail', '% conv in slowest 5%'),
    ('t_per_conv', 't/conv [s]'),
    ('speedup_median', 'MB speedup (median)'),
    ('speedup_tail', 'MB speedup (worst 5%)'),
    ('speedup_conv', 'MB speedup (per conv)'),
]


def render_reliability_md(rows: list[dict]) -> str:
    headers = ['size', 'n'] + [h for _, h in RELIABILITY_COLS]
    md = []
    for r in rows:
        cells = []
        for key, _ in RELIABILITY_COLS:
            value = r[key]
            if key == 'baseline':
                cells.append(_md_label(value))
            elif key.startswith('pct'):
                cells.append(f'{value:.0f}')
            elif key.startswith('speedup'):
                cells.append(f'{value:.0f}x' if value == value else 'NA')
            else:
                cells.append(_fmt(value, 1))
        md.append([r['size'], r['n']] + cells)
    return tabulate(md, headers=headers, tablefmt='pipe', stralign='right')


def render_reliability_tex(rows: list[dict]) -> str:
    header = (
        r'\mathrm{size} & $n$ & \%\,\mathrm{conv} & \%\,\mathrm{conv}\mid\mathrm{slowest\,5\%} & '
        r't/\mathrm{conv} & \mathrm{median} & \mathrm{worst\,5\%} & \mathrm{per\,conv}'
    )
    lines = [r'\begin{tabular}{lr|ccc|ccc}', r'    \toprule', f'    {header} \\\\', r'    \midrule']
    for r in rows:
        lines.append(
            rf"    \texttt{{{r['size']}}} & {r['n']} & {r['pct_conv']:.0f} & "
            rf"{r['pct_conv_tail']:.0f} & ${_fmt(r['t_per_conv'], 1)}$ & "
            rf"${r['speedup_median']:.0f}\times$ & ${r['speedup_tail']:.0f}\times$ & "
            rf"${r['speedup_conv']:.0f}\times$ \\"
        )
    lines += [r'    \bottomrule', r'\end{tabular}', '']
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Figure


def bin_durations(x: np.ndarray, durations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The median x of each equal-count bin (b,), and the mean, 0.5% and 99.5% quantile of its
    durations (b, 3).  Ties in x can merge bins, and a bin with a single dataset is left out."""
    n_bins = max(2, min(8, len(x) // 4))
    edges = np.unique(np.percentile(x, np.linspace(0, 100, n_bins + 1)))
    bins = np.digitize(x, edges[1:-1])
    centers, stats = [], []
    for b in np.unique(bins):
        inside = bins == b
        if inside.sum() < 2:
            continue
        centers.append(np.median(x[inside]))
        stats.append([durations[inside].mean(), *np.percentile(durations[inside], [0.5, 99.5])])
    return np.array(centers), np.array(stats)


def plot_panel(ax: Axes, records: list[dict], x_key: str, xlabel: str) -> None:
    """Each method's mean duration over ``x_key`` with a band of 99% of its datasets."""
    x_max = max(r[x_key] for r in records)
    grid = np.linspace(0, x_max, 200)
    for method, (label, color) in FIGURE_STYLE.items():
        rows = [r for r in records if r['method'] == method]
        if not rows:
            continue
        x, durations = np.array([(r[x_key], r['duration']) for r in rows]).T
        centers, stats = bin_durations(x, durations)
        if len(centers) < 2:
            continue  # the few datasets of a smoke test can share one bin, which gives no curve
        # the curves stay flat beyond the outer bin centers
        curves = PchipInterpolator(centers, stats)(np.clip(grid, centers[0], centers[-1]))
        mean, low, high = curves.T
        ax.plot(grid, mean, color=color, lw=4, zorder=3, label=label)
        ax.fill_between(grid, low, high, color=color, alpha=0.22, zorder=1)
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter('{x:g}')
    ax.set_xlim(0, x_max)
    ax.set_xlabel(xlabel, fontsize=20, labelpad=10)
    ax.tick_params(labelsize=16)
    ax.spines[['right', 'top']].set_visible(False)


def plot_runtimes(records: list[dict], outdir: Path, stem: str) -> None:
    """Wall time against the number of parameters (left) and observations (right).  The size
    regimes are disjoint in d and q, so only all of them together span the parameter axis."""
    fig, axs = plt.subplots(1, 2, figsize=(12, 5), dpi=DPI)
    plot_panel(axs[0], records, 'n_params', '# parameters')
    plot_panel(axs[1], records, 'n', '# observations')
    axs[0].set_ylabel('Wall time (s)', fontsize=20, labelpad=10)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=16)
    fig.tight_layout()
    save_plot(outdir, stem)
    path = save_plot(outdir, stem, ending='pdf')
    plt.close(fig)
    logger.info('Saved figure to %s', path)


# ---------------------------------------------------------------------------
# CLI / main


def output_stem(cfg: argparse.Namespace, device: torch.device) -> str:
    """Output stem carrying every setting a wall time depends on.

    Runtime tables are not interchangeable across hardware, so the device and the sampling
    settings belong in the filename: a bare ``runtimes_{family}`` silently replaces a CPU
    campaign with a CUDA one, and the difference is then unrecoverable from the file.
    """
    if cfg.tag:
        return cfg.tag
    return f'runtimes_{cfg.family}_{cfg.ds_type}_{device.type}_s{cfg.n_samples}'


def setup() -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser(
        description='Runtime comparison: metabeta (raw flow and flow + IMH) vs NUTS, ADVI, Pathfinder and Laplace, per size regime.',
    )
    parser.add_argument('--family', type=str, default='n', choices=list(FAMILY_NAMES))
    parser.add_argument('--sizes', type=str, nargs='+', default=DEFAULT_SIZES, choices=DEFAULT_SIZES)
    parser.add_argument('--ds_type', type=str, default='sampled', help='test-set variant (sampled | real)')
    parser.add_argument('--prefix', type=str, default='latest')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--n_samples', type=int, default=None, help='posterior draws (default: match the NUTS draw count in the fit file)')
    parser.add_argument('--method', type=str, default=None, choices=list(IMH_METHODS), help='IMH refinement for the MB row (default: the family preset in presets.yaml)')
    parser.add_argument('--rescale', action=argparse.BooleanOptionalAction, default=True, help='refine in the rescaled space, as the oracle/real benchmarks do')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max_datasets', type=int, default=None, help='cap datasets per size (smoke tests)')
    parser.add_argument('--refresh_cache', action='store_true', help='retime MB even if cached (use after a contended run)')
    parser.add_argument('--outdir', type=str, default=str(OUT_DIR))
    parser.add_argument('--tag', type=str, default=None, help='override the output stem (default: family + settings)')
    parser.add_argument('--decimals', type=int, default=3)
    parser.add_argument('--no_plot', action='store_true', help='skip the runtime-vs-complexity figure')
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
    if cfg.n_samples is None:
        cfg.n_samples = nuts_draw_count(family, cfg.sizes, cfg.ds_type)
        logger.info('Matching the NUTS draw count: n_samples=%d', cfg.n_samples)

    records: list[dict] = []
    for size in cfg.sizes:
        collected = collect_cell(cfg, family, size, device)
        if collected:
            records.extend(collected)
    if not records:
        logger.error('No (family, size) cell could be evaluated for family %s.', family)
        return

    sizes = [s for s in DEFAULT_SIZES if any(r['size'] == s for r in records)]
    methods = sorted({r['refine_method'] for r in records if r['refine_method']})
    rows_dist = cell_rows(records)
    dist_md = render_dist_md(rows_dist, dp=cfg.decimals)
    print('\n=== Runtime distribution per regime ===\n')
    print(dist_md)

    rows_rel = reliability_rows(records)
    rel_md = render_reliability_md(rows_rel)
    print('\n=== NUTS tail vs reliability ===\n')
    print(rel_md)

    md = [
        f'# Runtimes ({FAMILY_NAMES[family]})\n',
        f'Sizes: {", ".join(sizes)} ({cfg.ds_type} test sets), each on its regime-matched '
        f'checkpoint. metabeta: {cfg.n_samples} draws, {device.type}, one dataset per forward '
        f'pass (latency). MB^0 is the raw flow (global + local posterior flow); MB is the '
        f'default pipeline, the global pass alone (local flow skipped) plus the default IMH '
        f'head ({", ".join(methods) or "none"}), whose two parts are the "global pass" and '
        f'"IMH head" rows. NUTS0 is the PyMC-default budget, NUTS the composite (cheapest '
        f'converged level, cumulative wall time). ADVI/Pathfinder exclude failed fits.\n',
        '## Runtime distribution per regime\n',
        'Wall time per dataset. NUTS/ADVI/Pathfinder/Laplace times are those recorded at fit time; '
        'metabeta is timed here. The tail columns are the point: the raw flow is flat because '
        'its cost tracks the architecture; the samplers are not.\n',
        dist_md,
        '',
        '## NUTS tail vs reliability\n',
        'Convergence is the `nuts_converged` criterion of the `nuts2` reference. `% conv in slowest 5%` is the '
        'convergence rate *within* the slowest 5% of NUTS runs: the reference spends its '
        'largest wall-clock budget where it is least likely to return a usable posterior. '
        '`t/conv` is total NUTS wall time per converged dataset, and the speedups are against '
        'the median latency of the MB row named in `MB row`.\n',
        rel_md,
        '',
    ]

    stem = output_stem(cfg, device)
    (outdir / f'{stem}.md').write_text('\n'.join(md) + '\n')
    (outdir / f'{stem}.tex').write_text(
        render_dist_tex(rows_dist, dp=cfg.decimals) + '\n' + render_reliability_tex(rows_rel)
    )
    (outdir / f'{stem}_records.json').write_text(
        json.dumps(records, indent=2, sort_keys=True) + '\n'
    )
    logger.info('Saved tables to %s', outdir / f'{stem}.md')

    if not cfg.no_plot:
        plot_runtimes(records, outdir, stem)


if __name__ == '__main__':
    main()
