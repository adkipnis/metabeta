"""Timing experiment: per-stage GLMM cost inside vs outside gradient context.

Hypothesis: the training slowdown from map_refine=True is dominated by
per-batch overhead from N_steps × backward() calls and fresh Adam state
allocation, not by any gradient leakage into NPE parameters.  This overhead
is present regardless of whether an outer gradient context is active (since
inner torch.enable_grad() overrides outer no_grad), but its magnitude should
scale linearly with map_steps.

Methodology
-----------
For each (variant, context) pair, time K batches and report median ms/dataset.
On CUDA, torch.cuda.synchronize() is called around each timed call so that
async kernel dispatch time is not measured instead of actual execution time.

Normal variants  (likelihood_family=0)
  raw          lmm_normal only          (map_refine=False)
  map_5        +refine_normal_map_srfx    (map_steps=5,  no EB)
  map_10       +refine_normal_map_srfx    (map_steps=10, no EB)
  map_20       +refine_normal_map_srfx    (map_steps=20, no EB)   <- default steps
  eb_only      +refine_normal_laplace_eb  only (map_steps=0 via 1-step map skipped)
  default      map_steps=20 + EB                               <- full default

Bernoulli variants  (likelihood_family=1)
  raw          lmm_bernoulli (PQL) only (map_refine=False)
  nagq_beta    +refine_bernoulli_nagq_srfx + refine_bernoulli_nested_beta
  eb_12        +refine_bernoulli_laplace_eb (12 outer steps)
  default      +refine_bernoulli_laplace_eb (24 steps, cal preset) <- full default

Contexts
  no_grad      torch.no_grad()    simulates inference / pre-computation
  grad         grad enabled       simulates the NPE training loop

Usage
-----
  uv run python experiments/analytical/glmm_timing.py
  uv run python experiments/analytical/glmm_timing.py --data-id small-b-sampled
  uv run python experiments/analytical/glmm_timing.py --device cuda --data-id medium-n-sampled
  uv run python experiments/analytical/glmm_timing.py --data-id medium-n-sampled --batches 30

When --device cuda, a CPU vs CUDA comparison section is appended automatically.
The CPU batches are the same data re-pinned to CPU, so the comparison is apples-to-apples.
A ratio > 1.0 means CUDA is slower (kernel launch overhead dominates at this problem size).

A third section measures the transfer overhead of the approximator.py fix: GLMM inputs
moved to CPU, outputs moved back to CUDA.  This is the actual cost paid during training.
"""

from __future__ import annotations

import argparse
import time

import torch
from tabulate import tabulate

from metabeta.analytical.fit import glmm
from metabeta.utils.config import load_data_config
from metabeta.utils.dataloader import Dataloader, to_device
from metabeta.utils.experiments import data_file_path


# ---------------------------------------------------------------------------
# Variant definitions
# ---------------------------------------------------------------------------

NORMAL_VARIANTS: list[tuple[str, dict]] = [
    ('raw',     dict(map_refine=False)),
    ('map_5',   dict(map_refine=True,  normal_laplace_eb=False, map_steps=5)),
    ('map_10',  dict(map_refine=True,  normal_laplace_eb=False, map_steps=10)),
    ('map_20',  dict(map_refine=True,  normal_laplace_eb=False, map_steps=20)),
    ('eb_only', dict(map_refine=True,  normal_laplace_eb=True,  map_steps=1)),
    ('default', dict(map_refine=True,  normal_laplace_eb=True,  map_steps=20)),
]

# bernoulli_laplace_eb=True -> mode 'all': every dataset in the batch goes through EB
# bernoulli_laplace_eb='cal' -> same as 'all' but with the calibrated 24-step preset
BERNOULLI_VARIANTS: list[tuple[str, dict]] = [
    ('raw',       dict(map_refine=False)),
    ('nagq_beta', dict(map_refine=True, bernoulli_laplace_eb=False)),
    ('eb_12',     dict(map_refine=True, bernoulli_laplace_eb=True,  bernoulli_laplace_eb_steps=12)),
    ('default',   dict(map_refine=True, bernoulli_laplace_eb='cal')),
]


def _variants(likelihood_family: int) -> list[tuple[str, dict]]:
    return BERNOULLI_VARIANTS if likelihood_family == 1 else NORMAL_VARIANTS

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_common(batch: dict[str, torch.Tensor], max_q: int) -> dict:
    return dict(
        nu_ffx=batch['nu_ffx'],
        tau_ffx=batch['tau_ffx'],
        family_ffx=batch['family_ffx'],
        tau_rfx=batch['tau_rfx'],
        family_sigma_rfx=batch['family_sigma_rfx'],
        tau_eps=batch.get('tau_eps'),
        family_sigma_eps=batch.get('family_sigma_eps'),
        mask_d=batch.get('mask_d'),
        eta_rfx=batch.get('eta_rfx'),
        mask_q=batch.get('mask_q'),
    )


def _sync(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _batch_to(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _run_batch(
    batch: dict[str, torch.Tensor],
    max_q: int,
    likelihood_family: int,
    variant_kwargs: dict,
    device: torch.device,
    glmm_on_cpu: bool = False,
) -> float:
    """Run glmm on one batch, return wall seconds.

    CUDA operations are asynchronous: without synchronize() the clock would
    only capture kernel dispatch time, not actual execution time.

    glmm_on_cpu: move inputs to CPU, run glmm, move stats back to device -
    mirrors the approximator.py fix so the transfer overhead is included.
    """
    Zm = batch['Z'][..., :max_q]
    common = _build_common(batch, max_q)

    if glmm_on_cpu:
        cpu = torch.device('cpu')
        Zm = Zm.cpu()
        common = _batch_to(common, cpu)
        X  = batch['X'].cpu()
        y  = batch['y'].cpu()
        mn = batch['mask_n'].cpu().float()
        mm = batch['mask_m'].cpu().float()
        ns = batch['ns'].cpu().clamp(min=1).float()
        n  = batch['n'].cpu().float()
    else:
        X  = batch['X']
        y  = batch['y']
        mn = batch['mask_n'].float()
        mm = batch['mask_m'].float()
        ns = batch['ns'].clamp(min=1).float()
        n  = batch['n'].float()

    _sync(device)
    t0 = time.perf_counter()
    stats = glmm(X, y, Zm, mn, mm, ns, n,
                 likelihood_family=likelihood_family, **common, **variant_kwargs)
    if glmm_on_cpu:
        # move outputs back - this is part of the cost paid during training
        _ = {k: v.to(device) if torch.is_tensor(v) else v for k, v in stats.items()}
    _sync(device)
    return time.perf_counter() - t0


def _time_variant(
    batches: list[dict[str, torch.Tensor]],
    max_q: int,
    likelihood_family: int,
    variant_kwargs: dict,
    device: torch.device,
    warmup: int,
    glmm_on_cpu: bool = False,
) -> tuple[float, float]:
    """Return (median_ms_per_ds, std_ms_per_ds) over batches."""
    times_ms: list[float] = []

    for i, batch in enumerate(batches):
        with torch.no_grad():
            elapsed = _run_batch(
                batch, max_q, likelihood_family, variant_kwargs, device, glmm_on_cpu
            )
        if i < warmup:
            continue
        n_ds = batch['X'].shape[0]
        times_ms.append(1000.0 * elapsed / max(n_ds, 1))

    arr = torch.tensor(times_ms)
    return float(arr.median()), float(arr.std())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    # CUDA needs more warmup batches: first calls JIT-compile kernels.
    warmup = 5 if device.type == 'cuda' else 2
    cfg = load_data_config(args.data_id)
    max_q = cfg['max_q']
    likelihood_family = int(cfg.get('likelihood_family', 0))
    epoch = args.epoch if args.partition == 'train' else 0
    path = data_file_path(cfg['data_id'], args.partition, epoch)

    dl = Dataloader(path, batch_size=args.batch_size, shuffle=False)
    batches: list[dict[str, torch.Tensor]] = []
    for i, batch in enumerate(dl):
        if i >= args.batches + warmup:
            break
        batches.append(to_device(batch, device))

    n_actual = max(0, len(batches) - warmup)
    device_label = args.device
    if device.type == 'cuda':
        device_label = f'cuda ({torch.cuda.get_device_name(device)})'
    family_label = {0: 'normal', 1: 'bernoulli', 2: 'poisson'}.get(likelihood_family, str(likelihood_family))
    print(f'\nDevice  : {device_label}')
    ep_label = f'  epoch={epoch}' if args.partition == 'train' else ''
    print(f'Dataset : {args.data_id}  partition={args.partition}{ep_label}')
    print(f'Batches : {n_actual} timed  (+{warmup} warmup)  batch_size={args.batch_size}')
    print(f'Family  : {likelihood_family} ({family_label})\n')

    variants = _variants(likelihood_family)

    # --- section 1: on-device timing
    meds: dict[str, float] = {}
    rows = []
    for v_name, v_kwargs in variants:
        med, std = _time_variant(
            batches, max_q, likelihood_family, v_kwargs, device, warmup,
        )
        meds[v_name] = med
        rows.append([v_name, f'{med:.2f}', f'{std:.2f}'])

    print(tabulate(rows, headers=['variant', 'med ms/ds', 'std ms/ds'], tablefmt='simple'))

    raw_t = meds['raw']
    if likelihood_family == 0:
        print('\nIncremental cost per MAP step:')
        inc_rows = [
            ['raw -> map_5  (+5)',  f'{meds["map_5"]  - raw_t:.2f}',
             f'{(meds["map_5"]  - raw_t)/5:.3f}'],
            ['map_5 -> map_10 (+5)', f'{meds["map_10"] - meds["map_5"]:.2f}',
             f'{(meds["map_10"] - meds["map_5"])/5:.3f}'],
            ['map_10 -> map_20 (+10)', f'{meds["map_20"] - meds["map_10"]:.2f}',
             f'{(meds["map_20"] - meds["map_10"])/10:.3f}'],
        ]
        print(tabulate(inc_rows, headers=['interval', 'delta ms/ds', 'ms/ds per step'],
                       tablefmt='simple'))
    elif likelihood_family == 1:
        print('\nIncremental cost (Bernoulli):')
        inc_rows = [
            ['raw -> nagq_beta',
             f'{meds["nagq_beta"] - raw_t:.2f}', ''],
            ['nagq_beta -> eb_12  (+12 steps)',
             f'{meds["eb_12"] - meds["nagq_beta"]:.2f}',
             f'{(meds["eb_12"] - meds["nagq_beta"])/12:.3f}'],
            ['eb_12 -> default  (+12 steps)',
             f'{meds["default"] - meds["eb_12"]:.2f}',
             f'{(meds["default"] - meds["eb_12"])/12:.3f}'],
        ]
        print(tabulate(inc_rows, headers=['interval', 'delta ms/ds', 'ms/ds per EB step'],
                       tablefmt='simple'))
    print(f'\ndefault vs raw: {meds["default"] / raw_t:.1f}x')

    if device.type != 'cuda':
        return

    # --- section 2: CPU vs CUDA (no transfer overhead)
    print('\n' + '=' * 60)
    print('CPU vs CUDA  (pure compute, no transfer)')
    print('CUDA/CPU ratio > 1.0 means CUDA is slower')
    print('=' * 60 + '\n')

    cpu_device = torch.device('cpu')
    cpu_batches = [_batch_to(b, cpu_device) for b in batches]
    cpu_meds: dict[str, float] = {}
    cmp_rows = []
    for v_name, v_kwargs in variants:
        cpu_med, cpu_std = _time_variant(
            cpu_batches, max_q, likelihood_family, v_kwargs,
            cpu_device, warmup=2,
        )
        cpu_meds[v_name] = cpu_med
        ratio = meds[v_name] / cpu_med if cpu_med > 0 else float('nan')
        cmp_rows.append([v_name, f'{cpu_med:.2f}', f'{meds[v_name]:.2f}', f'{ratio:.2f}'])

    print(tabulate(cmp_rows,
                   headers=['variant', 'CPU ms/ds', 'CUDA ms/ds', 'CUDA/CPU'],
                   tablefmt='simple'))

    # --- section 3: CUDA with inputs pinned to CPU (mirrors the approximator fix)
    print('\n' + '=' * 60)
    print('CUDA training step cost: GLMM on CPU + transfer outputs back to GPU')
    print('(mirrors the map_refine fix in approximator.py)')
    print('ratio = (CPU compute + transfer) / pure CUDA')
    print('=' * 60 + '\n')

    fix_rows = []
    for v_name, v_kwargs in variants:
        fix_med, fix_std = _time_variant(
            batches, max_q, likelihood_family, v_kwargs,
            device, warmup, glmm_on_cpu=True,
        )
        ratio_vs_cuda = fix_med / meds[v_name] if meds[v_name] > 0 else float('nan')
        ratio_vs_cpu  = fix_med / cpu_meds[v_name] if cpu_meds[v_name] > 0 else float('nan')
        fix_rows.append([
            v_name,
            f'{cpu_meds[v_name]:.2f}',
            f'{fix_med:.2f}',
            f'{meds[v_name]:.2f}',
            f'{ratio_vs_cpu:.2f}',
            f'{ratio_vs_cuda:.2f}',
        ])

    print(tabulate(
        fix_rows,
        headers=['variant', 'CPU', 'CPU+xfer', 'CUDA', 'vs CPU', 'vs CUDA'],
        tablefmt='simple',
    ))
    print('\n  vs CPU  = transfer overhead on top of CPU compute  (ideally near 1.0)')
    print('  vs CUDA = speedup of the fix vs. running GLMM on CUDA  (ideally < 1.0)')


# fmt: off
def setup() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-id',    default='small-n-sampled',
                        help='data_id (e.g. small-n-sampled or small-b-sampled); '
                             'family is auto-detected from config')
    parser.add_argument('--partition',  default='valid')
    parser.add_argument('--epoch',      type=int, default=1,
                        help='training episode index (only used when --partition train, default = 1)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--batches',    type=int, default=20,
                        help='number of batches to time (excl. warmup)')
    parser.add_argument('--device',     default='cpu',
                        help='cpu or cuda (or cuda:N for a specific GPU)')
    return parser.parse_args()
# fmt: on


if __name__ == '__main__':
    run(setup())
