"""Shared scaffolding for the posterior-comparison experiment scripts.

Both experiments/evaluation/oracle_posterior.py (metrics vs ground truth) and
experiments/evaluation/real_posterior.py (metrics vs NUTS) load a checkpoint, sample the
MB flow posterior, optionally layer post-hoc refinements on it, load NUTS/ADVI/Laplace fit
proposals, and summarise each. This module holds the parts that are identical between them:

  * post-hoc method registry + family compatibility filtering
  * checkpoint loading and fit -> Proposal conversion
  * MB sampling and the on-disk caches (posterior samples, refinements, summaries)

The per-script pieces (CLI, metric computation, table layout) stay in the scripts, since
their metrics and outputs differ. Caches live next to the data as siblings of test.npz
and are keyed by checkpoint/prefix/n_samples/seed and by a hash of the dataset subset mask.

Cache freshness is mtime-based (vs the data file and checkpoint), so a code change to a
refinement path is invisible to it. Set METABETA_REFRESH_METHODS to a comma-separated
method list (e.g. 'imhLaplace,isLaplace', or 'all') to bypass the sample and summary
caches of those methods for the run; fresh results are re-saved, so subsequent runs
without the variable pick them up normally.
"""

import argparse
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from metabeta.models.approximator import Approximator
from metabeta.posthoc.importance import ImportanceSampler, weights_tag
from metabeta.posthoc.laplace_glmm import LaplaceImportanceSampler
from metabeta.posthoc.metropolis import (
    IMH_BURNIN,
    IMH_N_CHAINS,
    IS2_N_INNER,
    LocalMoves,
    MetropolisSampler,
)
from metabeta.utils.dataloader import (
    chunk_rows,
    row_sizes,
    slice_batch,
    to_device,
    trim_batch_padding,
)
from metabeta.utils.device import synchronize_device
from metabeta.utils.evaluation import SUMMARY_SUFFIX, EvaluationSummary
from metabeta.utils.results import Proposal, concat_proposals_batch
from metabeta.utils.posterior_cache import (
    cache_ref_mtime,
    load_proposal_cache,
    mask_tag,
    posterior_sample_cache_name,
    save_proposal_cache,
)
from metabeta.utils.templates import PRESETS, load_config_from_checkpoint
from metabeta.utils.experiments import load_approximator
from metabeta.evaluation.summary import get_summary

logger = logging.getLogger(__name__)

# Likelihood-family index -> dataset-id letter (Normal / Bernoulli / Poisson).
FAM_LETTER = {0: 'n', 1: 'b', 2: 'p'}

# Post-hoc refinement methods that can be layered on the raw MB flow posterior.
# The SNIS/Laplace families set PSIS-smoothed IS weights (proposal.is_results);
# the IMH family returns an equal-weight chain.
SNIS_METHODS = ('is', 'isFull', 'isMarginal')          # ImportanceSampler
# LaplaceImportanceSampler (GLMM only); isIS2 swaps the Laplace marginal for its unbiased IS²
# estimate, the exact target of imhPM's chain
LAPLACE_METHODS = ('isLaplace', 'isIS2', 'rbAttach')
# '<imh method>+moves': that IMH followed by local random-walk moves on the datasets whose IMH
# min bulk ESS is below 150 (posthoc/metropolis.py, LocalMoves). Every setting is spelled out,
# not taken from MetaBeta's random_walk default or LocalMoves', so cached '+moves' refinements
# keep their meaning when those change.
MOVES_RW = LocalMoves(n_chains=500, burnin_per_dim=2.0, thin=5, n_inner=4, gate_ess=150.0)
IMH_MOVES = {
    'imhMarginal+moves': ('imhMarginal', MOVES_RW),
    'imhPM+moves': ('imhPM', MOVES_RW),
}
IMH_METHODS = ('imhMarginal', 'imhGlobal', 'imhLaplace', 'imhPM', *IMH_MOVES)   # MetropolisSampler
SUPPORTED_METHODS = SNIS_METHODS + LAPLACE_METHODS + IMH_METHODS
# the IMH methods on another target than the exact one (imhMarginal: Normal, imhPM: GLMMs)
IMH_MODES = {'imhGlobal': 'global', 'imhLaplace': 'laplace'}


def imh_diagnostics(
    proposal: Proposal,
    method: str,
    keys: tuple[str, ...] = ('accept_rate', 'ess_min', 'moved', 'flag'),
) -> dict[str, np.ndarray]:
    """The IMH diagnostics ``keys`` that ``method``'s refinement stored per dataset
    (MetropolisSampler.__call__, 'imh_' + key; 'pool_k' is the fifth). A cache written before
    they were stored raises."""
    missing = [k for k in keys if f'imh_{k}' not in proposal.is_results]
    if missing:
        raise KeyError(
            f'{method}: the refined proposal lacks the IMH diagnostics {missing}; refine it again '
            f'(METABETA_REFRESH_METHODS={method})'
        )
    return {k: proposal.is_results[f'imh_{k}'].cpu().numpy() for k in keys}


def posthoc_defaults(lf: int) -> list[str]:
    """Default refinement method for a likelihood family, from presets.yaml.

    Returns ``[default]`` (empty list if null / unset). Override with --methods.
    """
    entry = PRESETS.get('posthoc', {}).get(lf, {})
    default = entry.get('default')
    return [default] if default else []


def valid_methods(methods: list[str], lf: int) -> list[str]:
    """Drop refinement methods that are incompatible with the likelihood family (warns)."""
    valid: list[str] = []
    for m in methods:
        base = IMH_MOVES[m][0] if m in IMH_MOVES else m
        if base in ('isMarginal', 'imhMarginal', 'imhGlobal') and lf != 0:
            logger.warning('Skipping %s: Normal-only (lf=%d)', m, lf)
        elif base in LAPLACE_METHODS + ('imhLaplace', 'imhPM') and lf == 0:
            logger.warning('Skipping %s: GLMM-only, Normal uses the exact marginal', m)
        else:
            valid.append(m)
    return valid


# ---------------------------------------------------------------------------
# Model loading


def load_model(
    ckpt_dir: Path,
    prefix: str,
    device: torch.device,
) -> tuple[Approximator, argparse.Namespace]:
    """Load an Approximator + its training-time config namespace from a checkpoint dir."""
    cfg_dict = load_config_from_checkpoint(ckpt_dir)
    cfg = argparse.Namespace(**cfg_dict)
    model = load_approximator(cfg, device, ckpt_dir, prefix)
    logger.info('Loaded %s/%s.pt', ckpt_dir.name, prefix)
    return model, cfg


# ---------------------------------------------------------------------------
# Fit -> Proposal conversion + MB sampling


def fit_batch_mask(batch: dict[str, torch.Tensor], prefix: str) -> np.ndarray:
    """Boolean mask (shape B) of datasets whose ``{prefix}`` fit succeeded (all True if absent)."""
    # a fit that failed on every dataset has no draws, so collate_grouped drops its failure flags
    if f'{prefix}_ffx' not in batch:
        return np.zeros(batch['X'].shape[0], dtype=bool)
    failed_key = f'{prefix}_failed'
    if failed_key not in batch:
        return np.ones(batch['X'].shape[0], dtype=bool)
    return ~batch[failed_key].cpu().numpy().astype(bool)


def fit2proposal(batch: dict[str, torch.Tensor], prefix: str) -> Proposal:
    """Wrap cached ``{prefix}_*`` fit tensors (NUTS/ADVI/Laplace) as a Proposal."""
    samples_g = [batch[f'{prefix}_ffx'], batch[f'{prefix}_sigma_rfx']]
    has_sigma_eps = False
    if f'{prefix}_sigma_eps' in batch:
        samples_g.append(batch[f'{prefix}_sigma_eps'].unsqueeze(-1))
        has_sigma_eps = True
    proposed = {
        'global': {'samples': torch.cat(samples_g, dim=-1)},
        'local': {'samples': batch[f'{prefix}_rfx']},
    }
    # fit.py stores a (1, 1) matrix for a random intercept, which has no correlations
    corr_rfx = batch.get(f'{prefix}_corr_rfx') if batch[f'{prefix}_rfx'].shape[-1] >= 2 else None
    proposal = Proposal(proposed, has_sigma_eps=has_sigma_eps, corr_rfx=corr_rfx)
    proposal.tpd = batch[f'{prefix}_duration'].mean().item()
    return proposal


def _warmup_model(
    model: Approximator,
    batch: dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> None:
    """Untimed 1-sample forward pass to absorb one-time init (lazy alloc, cudnn autotune, the
    first analytical fit) before timing begins, mirroring evaluate.py.

    The CPU/CUDA RNG state is saved and restored around the pass, so the subsequent real draws
    are identical whether or not warm-up ran - keeping posterior-sample caches reproducible.
    """
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    synchronize_device(device)
    logger.info('Warming MB model on one batch with n_samples=1')
    try:
        end = min(batch_size, batch['X'].shape[0])
        warm = to_device(slice_batch(batch, 0, end), device)
        _ = model.estimate(warm, n_samples=1)
        del warm, _
        synchronize_device(device)
    finally:
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


@torch.no_grad()
def sample_mb(
    model: Approximator,
    batch: dict[str, torch.Tensor],
    n_samples: int,
    batch_size: int,
    device: torch.device,
    warmup: bool = True,
) -> tuple[Proposal, torch.Tensor]:
    """Sample from the model; returns (proposal, tpd_arr) with per-dataset time (s), shape (B,).

    ``no_grad`` rather than ``inference_mode``: the analytical MAP fit inside the model runs
    ``loss.backward()`` under ``torch.enable_grad()``, which inference-mode forbids.

    With ``warmup`` (default), an untimed 1-sample pass runs first so one-time init doesn't
    inflate the first chunk's per-dataset timing.
    """
    B = batch['X'].shape[0]
    if warmup:
        _warmup_model(model, batch, batch_size, device)
    proposals: list[Proposal] = []
    tpd_list: list[float] = []
    for start in tqdm(range(0, B, batch_size), desc='  MB', leave=False):
        end = min(start + batch_size, B)
        b_chunk = slice_batch(batch, start, end)
        b_chunk = to_device(b_chunk, device)
        synchronize_device(device)
        t0_chunk = time.perf_counter()
        p_chunk = model.estimate(b_chunk, n_samples=n_samples)
        synchronize_device(device)
        tpd_chunk = (time.perf_counter() - t0_chunk) / (end - start)
        tpd_list.extend([tpd_chunk] * (end - start))
        p_chunk.to('cpu')
        proposals.append(p_chunk)
        del b_chunk
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    merged = concat_proposals_batch(proposals)
    tpd_arr = torch.tensor(tpd_list, dtype=torch.float64)
    merged.tpd = tpd_arr.mean().item()
    return merged, tpd_arr


# ---------------------------------------------------------------------------
# Caching (posterior samples, refinements, summaries) - siblings of test.npz.


def _force_refresh(method: str) -> bool:
    """True when METABETA_REFRESH_METHODS lists ``method`` (or 'all') - see module docstring."""
    raw = os.environ.get('METABETA_REFRESH_METHODS', '')
    listed = {m.strip() for m in raw.split(',') if m.strip()}
    return bool(listed) and ('all' in listed or method in listed)


def _sample_cache_path(
    data_path: Path,
    method: str,
    ckpt_dir: Path,
    prefix: str,
    n_samples: int,
    seed: int,
    mask: np.ndarray | None,
    rescale: bool | None = None,
    variant: str = '',
) -> Path:
    """Cache path for a model-derived posterior-sample set (mb or a refined method).

    ``rescale`` is folded into the key for refined methods (whose weights live in a
    specific data space); the raw ``mb`` cache passes ``None`` to keep its filename simple.
    ``variant`` distinguishes runs that share a data dir but feed the model a modified batch
    (e.g. the prior-perturbation conditions of prior_misspec.py); '' keeps the plain filename.
    """
    w_tag = weights_tag(method, sep='-')
    method = method if not variant else f'{method}@{variant}'
    method_tag = method if rescale is None else f'{method}-rs{int(rescale)}{w_tag}'
    cache_name = posterior_sample_cache_name(
        partition=f'test-{mask_tag(mask)}',
        method=method_tag,
        checkpoint_name=ckpt_dir.name,
        checkpoint_prefix=prefix,
        n_samples=n_samples,
        seed=seed,
    )
    return data_path.parent / cache_name


def load_or_sample_mb(
    model: Approximator,
    batch: dict[str, torch.Tensor],
    data_path: Path,
    ckpt_dir: Path,
    prefix: str,
    n_samples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    mask: np.ndarray | None,
    warmup: bool = True,
    variant: str = '',
) -> tuple[Proposal, torch.Tensor]:
    """Cached wrapper around sample_mb; cache lives next to the data as test.npz's sibling.

    ``mask`` identifies which datasets of the full test file are in ``batch`` (e.g. the
    capacity-kept or NUTS-converged subset); it is folded into the cache key since it changes
    the batch contents. ``variant`` does the same for batches modified in memory (see
    _sample_cache_path). ``warmup`` only matters on a cache miss (see sample_mb).
    """
    cache_path = _sample_cache_path(
        data_path, 'mb', ckpt_dir, prefix, n_samples, seed, mask, variant=variant
    )
    ref_mtime = cache_ref_mtime(data_path, ckpt_dir, prefix)
    if _force_refresh('mb'):
        logger.info('METABETA_REFRESH_METHODS set; resampling MB (bypassing %s)', cache_path)
    elif cache_path.exists() and cache_path.stat().st_mtime >= ref_mtime:
        try:
            proposal, metadata = load_proposal_cache(cache_path)
            tpd_arr = torch.as_tensor(metadata['tpd_arr'], dtype=torch.float64)
            logger.info('Loaded cached MB posterior samples from %s', cache_path)
            return proposal, tpd_arr
        except (KeyError, ValueError) as exc:
            logger.warning('Ignoring invalid MB sample cache %s: %s', cache_path, exc)
    else:
        logger.info('No usable MB sample cache at %s; sampling.', cache_path)

    proposal, tpd_arr = sample_mb(model, batch, n_samples, batch_size, device, warmup=warmup)
    save_proposal_cache(
        cache_path,
        proposal,
        metadata={
            'tpd_arr': tpd_arr.numpy(),
            'n_samples': n_samples,
            'seed': seed,
            'checkpoint_prefix': prefix,
            'checkpoint_name': ckpt_dir.name,
        },
    )
    logger.info('Saved MB posterior samples to %s', cache_path)
    return proposal, tpd_arr


# ---------------------------------------------------------------------------
# Post-hoc refinement of the raw MB posterior


def _slice_samples(p: Proposal, s: int) -> Proposal:
    """Copy of ``p`` restricted to its first ``s`` draws (flow draws are i.i.d.).

    Used to hand IMH a pool whose sample count is exactly n_chains × n_steps.
    """
    global_data = {
        'samples': p.samples_g[:, :s].contiguous(),
        'log_prob': p.log_prob_g[:, :s].contiguous(),
    }
    local_data = {
        'samples': p.samples_l[:, :, :s].contiguous(),
        'log_prob': p.log_prob_l[:, :, :s].contiguous(),
    }
    corr = p._corr_rfx[:, :s].contiguous() if p._corr_rfx is not None else None
    out = Proposal(
        {'global': global_data, 'local': local_data},
        has_sigma_eps=p.has_sigma_eps,
        d_corr=p.d_corr,
        corr_rfx=corr,
    )
    out.reff = p.reff
    return out


def _refine_chunk(
    method: str,
    base: Proposal,
    batch: dict[str, torch.Tensor],
    lf: int,
) -> Proposal:
    """Refine a single sub-batch of datasets (see refine_proposal for the chunking wrapper)."""
    B = base.samples_g.shape[0]

    if method in SNIS_METHODS:
        if method == 'isMarginal' and lf != 0:
            raise ValueError('isMarginal requires the Normal likelihood (lf=0)')
        sampler = ImportanceSampler(
            batch,
            full=(method == 'isFull'),
            marginal=(method == 'isMarginal'),
            rb_redraw=(method == 'isMarginal'),
            corr_prior=True,
            pareto=True,
            likelihood_family=lf,
        )
        return sampler(base.slice_b(0, B))

    if method in LAPLACE_METHODS:
        if lf == 0:
            raise ValueError(f'{method} is for GLMMs (lf != 0); use isMarginal')
        sampler = LaplaceImportanceSampler(
            batch,
            attach_only=(method == 'rbAttach'),
            corr_prior=True,
            pareto=True,
            likelihood_family=lf,
            n_inner=IS2_N_INNER if method == 'isIS2' else 0,
        )
        return sampler(base.slice_b(0, B))

    if method in IMH_METHODS:
        method, moves = IMH_MOVES.get(method, (method, None))
        if method in ('imhMarginal', 'imhGlobal') and lf != 0:
            raise ValueError(f'{method} is Normal-only (lf=0); use imhPM')
        if method in ('imhLaplace', 'imhPM') and lf == 0:
            raise ValueError(f'{method} is for GLMMs (lf != 0); use imhMarginal')
        n_steps = base.samples_g.shape[1] // IMH_N_CHAINS
        if n_steps <= IMH_BURNIN:
            raise ValueError(
                f'IMH needs n_samples > {IMH_N_CHAINS * IMH_BURNIN} '
                f'(got {base.samples_g.shape[1]})'
            )
        pool = _slice_samples(base, IMH_N_CHAINS * n_steps)
        sampler = MetropolisSampler(
            batch, n_steps=n_steps, mode=IMH_MODES.get(method), likelihood_family=lf, moves=moves
        )
        p_out, _ = sampler(pool)  # carries the IMH diagnostics in is_results
        return p_out

    raise ValueError(f'unknown refinement method: {method}')


def refine_proposal(
    method: str,
    base: Proposal,
    batch: dict[str, torch.Tensor],
    lf: int,
    batch_size: int,
    device: torch.device | str = 'cpu',
) -> Proposal:
    """Refine the (rescaled) MB proposal ``base`` in the (rescaled) ``batch`` space.

    Sub-batched over datasets in chunks of at most ``batch_size`` that stay within the
    element budget (``chunk_rows``): the marginal likelihood materialises a (b, max_m, max_n, s)
    tensor, so processing the whole batch at once OOMs on large (m, n) regimes. Each dataset's
    PSIS/softmax normalisation and MH chain are per-dataset independent, so chunking is exact.

    ``device`` is where the weights and chains are computed: each chunk (data and proposal)
    is moved there and the refined chunk comes back on the CPU, so ``base``/``batch`` stay
    where they are. The Laplace and marginal likelihood passes are embarrassingly parallel
    over (dataset, group, proposal), so the GPU that sampled the flow is the natural place.
    """
    # each chunk is trimmed to its own group/observation padding (the split-wide padding of
    # `batch` is 3-4x larger on the test splits and every Laplace tensor scales with it); the
    # merged result is padded back to the batch's group count
    m, n = row_sizes(batch['mask_n'])
    chunks: list[Proposal] = []
    for start, end in chunk_rows(m, n, draws=base.n_samples, max_rows=max(batch_size, 1)):
        chunk = trim_batch_padding(slice_batch(batch, start, end))
        base_chunk = base.slice_b(start, end).resize_groups(chunk['mask_n'].shape[1])
        chunks.append(_refine_on_device(method, base_chunk, chunk, lf, device))
    return concat_proposals_batch(chunks).resize_groups(batch['mask_n'].shape[1])


def _refine_on_device(
    method: str,
    base: Proposal,
    batch: dict[str, torch.Tensor],
    lf: int,
    device: torch.device | str,
) -> Proposal:
    """_refine_chunk with inputs moved to ``device`` and the result returned on the CPU."""
    device = torch.device(device)
    if device.type == 'cpu':
        return _refine_chunk(method, base, batch, lf)
    # Proposal.to is in place, and when the whole batch fits one chunk ``base`` is the caller's
    # proposal, so move a slice_b copy (new Proposal over views) rather than the caller's object
    base_dev = base.slice_b(0, base.samples_g.shape[0])
    base_dev.to(device)
    out = _refine_chunk(method, base_dev, to_device(batch, device), lf)
    del base_dev
    out.to('cpu')
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return out


def load_or_refine(
    method: str,
    base_proposal: Proposal,
    batch: dict[str, torch.Tensor],
    data_path: Path,
    ckpt_dir: Path,
    prefix: str,
    n_samples: int,
    seed: int,
    lf: int,
    rescale: bool,
    mask: np.ndarray | None,
    batch_size: int,
    variant: str = '',
    device: torch.device | str = 'cpu',
) -> tuple[Proposal, float]:
    """Cached wrapper around refine_proposal; cache is keyed by method/checkpoint/rescale.

    Returns ``(proposal, refine_seconds)`` where refine_seconds is the total wall time of the
    refinement over the batch (from the cache on a hit), used to offset the MB per-dataset
    timing for the Δtime / time metric. ``device`` is where the refinement runs (see
    refine_proposal); the timed region is synchronised on it. The cache key does not include
    the device: the refined posterior is the same target, only the arithmetic differs.
    """
    cache_path = _sample_cache_path(
        data_path, method, ckpt_dir, prefix, n_samples, seed, mask, rescale, variant=variant
    )
    ref_mtime = cache_ref_mtime(data_path, ckpt_dir, prefix)
    if _force_refresh(method):
        logger.info('METABETA_REFRESH_METHODS set; refining %s (bypassing %s)', method, cache_path)
    elif cache_path.exists() and cache_path.stat().st_mtime >= ref_mtime:
        try:
            proposal, metadata = load_proposal_cache(cache_path)
            logger.info('Loaded cached %s posterior samples from %s', method, cache_path)
            return proposal, float(metadata.get('refine_seconds', 0.0))
        except (KeyError, ValueError) as exc:
            logger.warning('Ignoring invalid %s sample cache %s: %s', method, cache_path, exc)
    else:
        logger.info('No usable %s sample cache at %s; refining.', method, cache_path)

    dev = torch.device(device)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    synchronize_device(dev)
    t0 = time.perf_counter()
    proposal = refine_proposal(method, base_proposal, batch, lf, batch_size, device=device)
    synchronize_device(dev)
    refine_seconds = time.perf_counter() - t0
    if dev.type == 'cuda':
        logger.info(
            '%s refinement on %s: %.1f s, peak GPU memory %.2f GB',
            method,
            dev,
            refine_seconds,
            torch.cuda.max_memory_allocated(dev) / 2**30,
        )
    save_proposal_cache(
        cache_path,
        proposal,
        metadata={
            'refine_seconds': refine_seconds,
            'n_samples': n_samples,
            'seed': seed,
        },
    )
    logger.info('Saved %s posterior samples to %s', method, cache_path)
    return proposal, refine_seconds


def _summary_cache_path(
    data_path: Path,
    method: str,
    mask: np.ndarray | None,
    lf: int,
    rescale: bool,
    ckpt_dir: Path | None = None,
    prefix: str | None = None,
    n_samples: int | None = None,
    seed: int | None = None,
    variant: str = '',
) -> Path:
    tag = mask_tag(mask)
    w_tag = weights_tag(method)
    method = method if not variant else f'{method}@{variant}'
    # model-derived methods (mb + refined) additionally key on checkpoint/prefix/n_samples/seed
    if ckpt_dir is not None:
        name = (
            f'summary_test_{method}_{ckpt_dir.name}_{prefix}'
            f'_s{n_samples}_seed{seed}_lf{lf}_rs{int(rescale)}{w_tag}_{tag}{SUMMARY_SUFFIX}'
        )
    else:
        name = f'summary_test_{method}_lf{lf}_rs{int(rescale)}_{tag}{SUMMARY_SUFFIX}'
    return data_path.parent / name


def load_summary(
    data_path: Path,
    method: str,
    mask: np.ndarray | None,
    lf: int,
    rescale: bool,
    ckpt_dir: Path | None = None,
    prefix: str | None = None,
    n_samples: int | None = None,
    seed: int | None = None,
) -> EvaluationSummary:
    """A summary that load_or_compute_summary stored under these keys, for a caller without the
    draws: a missing or stale one raises."""
    path = _summary_cache_path(
        data_path, method, mask, lf, rescale, ckpt_dir, prefix, n_samples, seed
    )
    if not path.exists() or path.stat().st_mtime < cache_ref_mtime(data_path, ckpt_dir, prefix):
        raise FileNotFoundError(f'no {method} summary newer than its data and checkpoint at {path}')
    logger.info('Loaded cached %s summary from %s', method, path)
    return EvaluationSummary.load(path)


def load_or_compute_summary(
    proposal: Proposal,
    batch: dict[str, torch.Tensor],
    data_path: Path,
    method: str,
    mask: np.ndarray | None,
    lf: int,
    rescale: bool,
    ckpt_dir: Path | None = None,
    prefix: str | None = None,
    n_samples: int | None = None,
    seed: int | None = None,
    summary_chunk_size: int = 4,
    variant: str = '',
) -> EvaluationSummary:
    """Cached wrapper around get_summary; cache lives next to the data (sibling of test.npz).

    ``mask`` identifies which datasets of the full test file this summary covers (capacity,
    convergence, and/or fit-success subset), so distinct subsets get distinct caches.
    Model-derived methods (mb + refined) additionally key on checkpoint/prefix/n_samples/seed
    and invalidate on the checkpoint. ``variant`` separates summaries of in-memory batch
    modifications sharing a data dir (see _sample_cache_path). ``summary_chunk_size`` bounds peak
    memory of the predictive/LOO block (does not affect the result, so it is not part of the
    cache key).
    """
    is_model_derived = ckpt_dir is not None
    cache_path = _summary_cache_path(
        data_path, method, mask, lf, rescale, ckpt_dir, prefix, n_samples, seed, variant
    )
    ref_mtime = cache_ref_mtime(
        data_path,
        ckpt_dir if is_model_derived else None,
        prefix if is_model_derived else None,
    )
    if _force_refresh(method):
        logger.info(
            'METABETA_REFRESH_METHODS set; computing %s summary (bypassing %s)',
            method,
            cache_path,
        )
    elif cache_path.exists() and cache_path.stat().st_mtime >= ref_mtime:
        try:
            summary = EvaluationSummary.load(cache_path)
            logger.info('Loaded cached %s summary from %s', method, cache_path)
            return summary
        except (KeyError, ValueError, RuntimeError) as exc:
            logger.warning('Ignoring invalid %s summary cache %s: %s', method, cache_path, exc)
    else:
        logger.info('No usable %s summary cache at %s; computing.', method, cache_path)

    summary = get_summary(
        proposal,
        batch,
        likelihood_family=lf,
        compute_pred_coverage=False,
        dataset_chunk_size=summary_chunk_size,
    )
    summary.save(cache_path)
    logger.info('Saved %s summary to %s', method, cache_path)
    return summary
