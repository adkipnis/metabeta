"""
Shared utilities for warm-start fit caching.

Cache format: {fits_dir}/{cond_label}__{idx:03d}.npz
  - sample arrays: ffx, sigma_rfx, rfx, sigma_eps (optional)
  - diagnostics: wall_s, n_div, max_rhat, min_ess, min_ess_t, reff, escalated
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def n_params(d: int, q: int, m: int) -> int:
    return d + q + m * q


def cache_path(fits_dir: Path, cond_label: str, idx: int) -> Path:
    return fits_dir / f'{cond_label}__{idx:03d}.npz'


def save_fit(path: Path, samples: dict[str, np.ndarray], diag: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **samples, **{k: np.array(v) for k, v in diag.items()})


def load_fit(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    """Return (samples_dict, diag_dict). Unknown keys are silently ignored."""
    with np.load(path) as f:
        raw = dict(f)
    sample_keys = {'ffx', 'sigma_rfx', 'sigma_eps', 'rfx', 'corr_rfx'}
    diag_keys = {'n_div', 'max_rhat', 'min_ess', 'min_ess_t', 'wall_s', 'reff', 'escalated'}
    return (
        {k: raw[k] for k in sample_keys if k in raw},
        {k: float(raw[k]) for k in diag_keys if k in raw},
    )
