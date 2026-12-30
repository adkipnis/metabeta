from pathlib import Path
from typing import Any
import numpy as np
import torch

from metabeta.utils.fits import FIT_TAGS, load_fits
from metabeta.utils.sampling import sample_grouped_permutation
from metabeta.utils.padding import unpad, pad_to_model


def to_device(
    batch: dict[str, torch.Tensor], device: torch.device | str
) -> dict[str, torch.Tensor]:
    # make sure device is torch.device
    if isinstance(device, str):
        device = torch.device(device)

    # stop if devices already match
    current_device = None
    for k, v in batch.items():
        if torch.is_tensor(v):
            current_device = v.device
            break
    if (current_device is None) or (current_device == device):
        return batch

    # cast each tensor to the desired device (including nested stats dict)
    for k, v in batch.items():
        if torch.is_tensor(v):
            batch[k] = v.to(device)
        elif isinstance(v, dict):
            batch[k] = {sk: sv.to(device) if torch.is_tensor(sv) else sv for sk, sv in v.items()}
    return batch


class Collection(torch.utils.data.Dataset):
    def __init__(
        self,
        path: Path,
        permute: bool = False,
        permute_seed: int = 0,
        max_d: int | None = None,
        max_q: int | None = None,
        fits: tuple[str, ...] = (),
    ):
        super().__init__()

        # load the datasets, then merge the requested reference fits ({partition}.{tag}.npz,
        # see metabeta.utils.fits); each fit file is checked against this file's checksum
        assert path.exists(), f'{path} does not exist'
        with np.load(path, allow_pickle=True) as raw:
            self.raw = {k: raw[k] for k in raw.files}
        self.fits = tuple(fits)
        for tag in self.fits:
            self.raw.update(load_fits(path, tag))

        # reduce host-memory footprint for training/validation collections
        # by storing floating arrays in float32 and large integers in int32.
        for key, value in self.raw.items():
            if not isinstance(value, np.ndarray):
                continue
            if value.dtype.kind == 'f' and value.dtype != np.float32:
                self.raw[key] = value.astype(np.float32)
            elif (
                value.dtype.kind in ('i', 'u')
                and value.dtype.itemsize > np.dtype(np.int32).itemsize
            ):
                lo, hi = np.iinfo(np.int32).min, np.iinfo(np.int32).max
                v_min = value.min()
                v_max = value.max()
                if lo <= v_min and v_max <= hi:
                    self.raw[key] = value.astype(np.int32)

        self.has_params = 'ffx' in self.raw
        self.has_stats = 'beta_est' in self.raw

        # quickly assert that group indices are ascending from 0 to m-1
        self._group_check(len(self))

        # shapes
        d_file = int(self.raw['d'].max())  # fixed effects in file
        q_file = int(self.raw['q'].max())  # random effects in file
        if max_d is not None and max_d < d_file:
            raise ValueError(
                f'max_d override ({max_d}) is smaller than file maximum d ({d_file}) for {path}'
            )
        if max_q is not None and max_q < q_file:
            raise ValueError(
                f'max_q override ({max_q}) is smaller than file maximum q ({q_file}) for {path}'
            )
        self.d = int(max_d) if max_d is not None else d_file
        self.q = int(max_q) if max_q is not None else q_file
        self.m_i = self.raw['m'].astype(int, copy=False)
        self.n_i_max = self.raw['ns'].max(axis=1).astype(int, copy=False)

        # feature permutations
        self.permute = permute and self.has_params
        if self.permute:
            rng = np.random.default_rng(permute_seed)
            perms = [sample_grouped_permutation(rng, self.d, self.q) for _ in range(len(self))]
            self.dperm, self.qperm = zip(*perms)

    def __len__(self) -> int:
        return len(self.raw['y'])

    def _group_check(self, n_datasets: int = 8):
        """quick sanity check that group indices are contiguous"""
        n_datasets = min(n_datasets, len(self))
        checks = np.zeros((n_datasets,), dtype=bool)
        for i in range(n_datasets):
            m = self.raw['m'][i]
            n = self.raw['n'][i]
            ns = self.raw['ns'][i].astype(int, copy=False)
            g = self.raw['groups'][i, :n].astype(int, copy=False)
            diffs = np.diff(g)
            ascending = (0 <= diffs).all() and (diffs <= 1).all()
            correct_borders = g[0] == 0 and g[-1] == m - 1
            sums_to_n = ns.sum() == n
            ns_padded = (ns[m:] == 0).all()
            checks[i] = ascending and correct_borders and sums_to_n and ns_padded
        assert checks.all(), 'group indices are not structured correctly'

    def __repr__(self) -> str:
        return f'Collection({len(self)} datasets, max(fixed)={self.d}, max(random)={self.q}, fits={list(self.fits)}, stats={self.has_stats})'

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        ds = {k: v[idx] for k, v in self.raw.items()}

        # unpad to actual d/q, then pad to collection/model maxima
        sizes = {k: ds[k] for k in ('m', 'n')}
        sizes['d'] = int(ds['d'])
        sizes['q'] = int(ds['q'])
        ds = unpad(ds, sizes)
        ds = pad_to_model(ds, max_d=self.d, max_q=self.q)

        # pad_to_model builds Z from padded X and zeros inactive random-effect columns.

        # optionally permute
        if self.permute:
            # fixed effects and related
            dperm = self.dperm[idx]
            for key in ('X', 'ffx', 'nu_ffx', 'tau_ffx'):
                ds[key] = ds[key][..., dperm]
            ds['dperm'] = dperm

            # random effects and related
            qperm = self.qperm[idx]
            for key in ('Z', 'rfx', 'sigma_rfx', 'tau_rfx'):
                ds[key] = ds[key][..., qperm]
            ds['corr_rfx'] = ds['corr_rfx'][np.ix_(qperm, qperm)]
            ds['qperm'] = qperm

            # permute fit samples consistently with ground truth
            for method in FIT_TAGS:
                if f'{method}_ffx' in ds:
                    ds[f'{method}_ffx'] = ds[f'{method}_ffx'][dperm]
                    ds[f'{method}_sigma_rfx'] = ds[f'{method}_sigma_rfx'][qperm]
                    ds[f'{method}_rfx'] = ds[f'{method}_rfx'][qperm]
                    if f'{method}_corr_rfx' in ds:
                        ds[f'{method}_corr_rfx'] = ds[f'{method}_corr_rfx'][..., qperm, :][
                            ..., qperm
                        ]

            # permute analytical stats consistently
            if self.has_stats:
                ds['beta_est'] = ds['beta_est'][dperm]
                ds['sigma_rfx_est'] = ds['sigma_rfx_est'][qperm]
                for key in ('blup_est', 'blup_var'):
                    if key in ds:
                        ds[key] = ds[key][:, qperm]
                if 'Psi' in ds:
                    ds['Psi'] = ds['Psi'][np.ix_(qperm, qperm)]

        ds['_idx'] = np.array(idx, dtype=np.int64)
        return ds


def quick_collate(
    batch: list[dict[str, np.ndarray]], key: str, dtype=torch.float32
) -> torch.Tensor:
    tensors = [torch.as_tensor(ds[key], dtype=dtype) for ds in batch]
    return torch.stack(tensors, dim=0)


def collate_grouped(
    batch: list[dict[str, np.ndarray]], dtype=torch.float32
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    B = len(batch)
    m = int(max(ds['m'] for ds in batch))
    n_i = int(max(max(ds['ns'][: ds['m']]) for ds in batch))
    d = int(batch[0]['X'].shape[-1])  # X is max-padded in last dim
    q = int(batch[0]['Z'].shape[-1])  # same for Z

    # helpers for deepening
    d_ = np.arange(d)
    q_ = np.arange(q)
    n_i_ = torch.arange(n_i).unsqueeze(0)

    # deepen (batch, obs, feat) -> (batch, group, group_obs, feat)
    y = torch.zeros((B, m, n_i), dtype=dtype)
    X = torch.zeros((B, m, n_i, d), dtype=dtype)
    Z = torch.zeros((B, m, n_i, q), dtype=dtype)
    mask_n = torch.zeros((B, m, n_i), dtype=torch.bool)
    mask_d = torch.zeros((B, d), dtype=torch.bool)
    mask_q = torch.zeros((B, q), dtype=torch.bool)
    ns = torch.zeros((B, m), dtype=torch.int64)
    for b, ds in enumerate(batch):
        mask_d[b] = torch.as_tensor(d_ < ds['d'])
        mask_q[b] = torch.as_tensor(q_ < ds['q'])
        ns[b, : ds['m']] = torch.as_tensor(ds['ns'])
        idx = torch.as_tensor(n_i_ < ns[b].unsqueeze(-1))
        y[b, idx] = torch.as_tensor(ds['y'], dtype=dtype)
        X[b, idx] = torch.as_tensor(ds['X'], dtype=dtype)
        Z[b, idx] = torch.as_tensor(ds['Z'], dtype=dtype)
        mask_n[b] = idx
    out.update(
        {
            'X': X,
            'Z': Z,
            'y': y,
            'ns': ns,
            'mask_d': mask_d,
            'mask_q': mask_q,
            'mask_n': mask_n,
        }
    )

    # cast integers to long tensors
    out['n'] = quick_collate(batch, 'n', torch.int64)
    out['m'] = quick_collate(batch, 'm', torch.int64)

    # cast params to float tensors
    for key in (
        'ffx',
        'sigma_rfx',
        'nu_ffx',
        'tau_ffx',
        'tau_rfx',
    ):
        out[key] = quick_collate(batch, key, dtype)
    for key in ('sigma_eps', 'tau_eps'):
        if key in batch[0]:
            out[key] = quick_collate(batch, key, dtype)

    # extra treatment for rfx due to m dimension
    rfx = torch.zeros((B, m, q), dtype=dtype)
    for b, ds in enumerate(batch):
        idx = torch.as_tensor(np.arange(m) < ds['m'])
        rfx[b, idx] = torch.as_tensor(ds['rfx'], dtype=dtype)
    out['rfx'] = rfx

    # correlation matrix (q, q) -> (B, q, q); eta_rfx=0 means identity
    out['corr_rfx'] = quick_collate(batch, 'corr_rfx', dtype)
    out['eta_rfx'] = quick_collate(batch, 'eta_rfx', dtype)

    # likelihood and prior family indices
    if 'likelihood_family' in batch[0]:
        out['likelihood_family'] = quick_collate(batch, 'likelihood_family', torch.long)
    if '_idx' in batch[0]:
        out['_idx'] = quick_collate(batch, '_idx', torch.long)
    for key in ('family_ffx', 'family_sigma_rfx', 'family_sigma_eps'):
        if key in batch[0]:
            out[key] = quick_collate(batch, key, torch.long)

    # save sd(Y) for unstandardizing
    out['sd_y'] = quick_collate(batch, 'sd_y')

    # remaining mask handling
    out['mask_m'] = out['ns'] != 0
    if 'dperm' in batch[0]:
        out['dperm'] = quick_collate(batch, 'dperm', torch.int64)
        out['qperm'] = quick_collate(batch, 'qperm', torch.int64)
        out['mask_d'] = torch.gather(out['mask_d'], dim=1, index=out['dperm'])
        out['mask_q'] = torch.gather(out['mask_q'], dim=1, index=out['qperm'])

    # mask_mq and mask_corr must be built after any mask_q permutation handling.
    mq = out['mask_q']
    out['mask_mq'] = out['mask_m'].unsqueeze(-1) & mq.unsqueeze(-2)
    q = mq.shape[-1]
    out['mask_corr'] = (
        torch.stack([mq[..., i] & mq[..., j] for i in range(1, q) for j in range(i)], dim=-1)
        if q >= 2
        else mq.new_zeros(B, 0)
    )

    # collate fit samples if present
    for method in FIT_TAGS:
        if f'{method}_ffx' in batch[0]:
            out.update(collate_fits(batch, method, d, q, m, dtype))

    # pack precomputed analytical stats into a sub-dict
    if 'beta_est' in batch[0]:
        out['stats'] = collate_stats(batch, d, q, m, dtype)

    return out


def collate_fits(
    batch: list[dict[str, np.ndarray]],
    method: str,
    d: int,
    q: int,
    m: int,
    dtype=torch.float32,
) -> dict[str, torch.Tensor]:
    B = len(batch)
    s = batch[0][f'{method}_ffx'].shape[-1]
    has_eps = f'{method}_sigma_eps' in batch[0]
    out: dict[str, torch.Tensor] = {}

    ffx = torch.zeros((B, s, d), dtype=dtype)
    sigma_rfx = torch.zeros((B, s, q), dtype=dtype)
    rfx = torch.zeros((B, m, s, q), dtype=dtype)
    if has_eps:
        sigma_eps = torch.zeros((B, s), dtype=dtype)

    for b, ds in enumerate(batch):
        # (d, s) -> (s, d)
        ffx[b] = torch.as_tensor(ds[f'{method}_ffx'], dtype=dtype).T
        # (q, s) -> (s, q)
        sigma_rfx[b] = torch.as_tensor(ds[f'{method}_sigma_rfx'], dtype=dtype).T
        # (1, s) -> (s,)
        if has_eps:
            sigma_eps[b] = torch.as_tensor(ds[f'{method}_sigma_eps'], dtype=dtype).squeeze(0)
        # (q, m_i, s) -> (m_i, s, q)
        rfx_i = torch.as_tensor(ds[f'{method}_rfx'], dtype=dtype).permute(1, 2, 0)
        m_i = int(ds['m'])
        max_m = min(m_i, rfx_i.shape[0])
        if max_m > 0:
            rfx[b, :max_m] = rfx_i[:max_m]

    out[f'{method}_ffx'] = ffx
    out[f'{method}_sigma_rfx'] = sigma_rfx
    out[f'{method}_rfx'] = rfx
    if has_eps:
        out[f'{method}_sigma_eps'] = sigma_eps

    if f'{method}_corr_rfx' in batch[0]:
        corr_rfx = torch.zeros((B, s, q, q), dtype=dtype)
        for b, ds in enumerate(batch):
            c = torch.as_tensor(ds[f'{method}_corr_rfx'], dtype=dtype).squeeze(0)  # (s, q_i, q_i)
            q_i = c.shape[-1]
            corr_rfx[b, :, :q_i, :q_i] = c
        out[f'{method}_corr_rfx'] = corr_rfx

    out[f'{method}_duration'] = quick_collate(batch, f'{method}_duration')
    if f'{method}_failed' in batch[0]:
        out[f'{method}_failed'] = quick_collate(batch, f'{method}_failed', torch.bool)

    # per-dataset diagnostics: shape (b,), (b, chains) or (b, n_params)
    for diag_key in (
        f'{method}_divergences',
        f'{method}_max_treedepth',
        f'{method}_ess',
        f'{method}_ess_tail',
        f'{method}_rhat',
        f'{method}_draws',
        f'{method}_level',
        f'{method}_converged',
        f'{method}_bfmi',
        f'{method}_n_steps',
        f'{method}_sampling_time',
    ):
        if diag_key in batch[0]:
            out[diag_key] = quick_collate(batch, diag_key)

    return out


def collate_stats(
    batch: list[dict[str, np.ndarray]],
    d: int,
    q: int,
    m: int,
    dtype=torch.float32,
) -> dict[str, torch.Tensor]:
    B = len(batch)
    stats: dict[str, torch.Tensor] = {
        'beta_est': quick_collate(batch, 'beta_est', dtype),  # (B, d)
        'sigma_rfx_est': quick_collate(batch, 'sigma_rfx_est', dtype),  # (B, q)
    }
    blup_est = torch.zeros((B, m, q), dtype=dtype)
    blup_var = torch.zeros((B, m, q), dtype=dtype)
    for b, ds in enumerate(batch):
        idx = np.arange(m) < int(ds['m'])
        blup_est[b, idx] = torch.as_tensor(ds['blup_est'], dtype=dtype)
        blup_var[b, idx] = torch.as_tensor(ds['blup_var'], dtype=dtype)
    stats['blup_est'] = blup_est
    stats['blup_var'] = blup_var
    if 'sigma_eps_est' in batch[0]:
        stats['sigma_eps_est'] = quick_collate(batch, 'sigma_eps_est', dtype)  # (B, 1)
    if 'phi_pearson' in batch[0]:
        stats['phi_pearson'] = quick_collate(batch, 'phi_pearson', dtype)       # (B,)
    if 'Psi' in batch[0]:
        stats['Psi'] = quick_collate(batch, 'Psi', dtype)                       # (B, q, q)
    return stats


def _select_value(value, selector, n: int):
    if torch.is_tensor(value):
        return value[selector] if value.shape[0] == n else value
    if isinstance(value, dict):
        return {k: _select_value(v, selector, n) for k, v in value.items()}
    return value


def subset_batch(batch: dict[str, torch.Tensor], mask: np.ndarray) -> dict[str, torch.Tensor]:
    """Filter a collated batch dict to the datasets selected by a boolean mask.

    Recurses into dict-valued entries (e.g. 'stats' from collate_stats) so their inner
    per-dataset tensors stay aligned with the rest of the batch.
    """
    idx = torch.from_numpy(mask)
    n = len(mask)
    return {k: _select_value(v, idx, n) for k, v in batch.items()}


# Per-group tensors carry the group axis at dim 1 (padded to the batch max m); those in
# _OBS_KEYS also carry the observation axis at dim 2 (padded to the batch max n). Of a fit's
# tensors only '{tag}_rfx' (B, m, s, q) is per group: '{tag}_sigma_rfx' (B, s, q) and
# '{tag}_corr_rfx' (B, s, q, q) are not, and neither is corr_rfx (B, q, q).
_GROUP_KEYS = frozenset(
    {'ns', 'mask_m', 'mask_mq', 'rfx', 'blup_est', 'blup_var'} | {f'{t}_rfx' for t in FIT_TAGS}
)
_OBS_KEYS = frozenset({'X', 'Z', 'y', 'mask_n'})
_AXIS_NAMES = {1: 'groups', 2: 'observations'}


def _padded_axes(key: str) -> tuple[int, ...]:
    """The axes of the batch tensor `key` padded to the batch maxima: 1 (groups), 2
    (observations) or none."""
    if key in _OBS_KEYS:
        return (1, 2)
    return (1,) if key in _GROUP_KEYS else ()


def trim_batch_padding(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Drop all-padding trailing groups / observations from a collated (sub-)batch.

    A batch sliced out of a larger collation keeps the parent's padding in the group (m) and
    observation (n) axes, and every (b, m, n, s) tensor built on it pays for that - on the
    test splits the split-wide padding is 3-4x the sub-batch's own. This shrinks both axes
    to the sub-batch maxima (from mask_n), touching only per-group / per-observation keys,
    so the result equals what collate_grouped would produce for these datasets alone. Raises
    if a dropped region is not entirely zero (a padding-convention violation, never silent).
    Returns a new dict; nested dicts (e.g. 'stats') are trimmed alike, global tensors pass
    through as-is.
    """
    mask_n = batch.get('mask_n')
    if mask_n is None or not torch.is_tensor(mask_n) or mask_n.ndim != 3:
        return batch
    m_pad, n_pad = mask_n.shape[1], mask_n.shape[2]
    m_keep, n_keep = (int(size.max()) for size in row_sizes(mask_n))
    if m_keep >= m_pad and n_keep >= n_pad:
        return batch
    return _trim(batch, {1: m_keep, 2: n_keep})


def row_sizes(mask_n: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Each row's own padding, as trim_batch_padding keeps it: its groups with data and its
    largest group, both (B,)."""
    m = mask_n.any(dim=-1).sum(dim=1)
    n = mask_n.sum(dim=-1).amax(dim=1)
    return m.cpu().numpy(), n.cpu().numpy()


# Largest padded (rows × groups × observations × draws) tensor a chunk may build: 2^28 float32
# elements = 1 GiB. The Laplace pass keeps ~8 such tensors alive, so this bounds its peak near
# 10 GB.
CHUNK_ELEMENTS = 2**28


def chunk_rows(
    m: np.ndarray,
    n: np.ndarray,
    *,
    draws: int,
    max_rows: int,
    max_elements: int = CHUNK_ELEMENTS,
    max_padding: float = 1.0,
) -> list[tuple[int, int]]:
    """Consecutive chunks [start, end) over rows of ``m`` groups and ``n`` observations in the
    largest group (``row_sizes``), each of at most ``max_rows`` rows whose padded
    rows × m × n × ``draws`` tensor, at the chunk's own padding, holds at most ``max_elements``,
    of which at most the share ``max_padding`` pads rows to the chunk's largest m and n.
    A row alone over the budget is a chunk of its own."""
    chunks: list[tuple[int, int]] = []
    start, m_pad, n_pad, filled = 0, 0, 0, 0
    for row, (m_i, n_i) in enumerate(zip(m.tolist(), n.tolist())):
        m_pad, n_pad, filled = max(m_pad, m_i), max(n_pad, n_i), filled + m_i * n_i
        rows = row - start + 1
        padded = rows * m_pad * n_pad
        if row > start and (
            rows > max_rows or padded * draws > max_elements or 1 - filled / padded > max_padding
        ):
            chunks.append((start, row))
            start, m_pad, n_pad, filled = row, m_i, n_i, m_i * n_i
    if len(m):
        chunks.append((start, len(m)))
    return chunks


def _trim(batch: dict[str, Any], sizes: dict[int, int]) -> dict[str, Any]:
    out = dict(batch)
    for key, v in batch.items():
        if isinstance(v, dict):
            out[key] = _trim(v, sizes)
            continue
        axes = [a for a in _padded_axes(key) if torch.is_tensor(v) and v.shape[a] > sizes[a]]
        for axis in axes:
            if bool((v.narrow(axis, sizes[axis], v.shape[axis] - sizes[axis]) != 0).any()):
                raise ValueError(
                    f'{key!r}: {_AXIS_NAMES[axis]} beyond {sizes[axis]} are not padding'
                )
            v = v.narrow(axis, 0, sizes[axis])
        if axes:
            out[key] = v.contiguous()
    return out


def slice_batch(batch: dict[str, torch.Tensor], start: int, end: int) -> dict[str, torch.Tensor]:
    """Slice a collated batch dict to datasets [start:end).

    Recurses into dict-valued entries (e.g. 'stats' from collate_stats) so their inner
    per-dataset tensors stay aligned with the rest of the batch.
    """
    n = batch['X'].shape[0]
    return {k: _select_value(v, slice(start, end), n) for k, v in batch.items()}


def concat_batches(batches: list[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate collated batches along the dataset axis, padding the group and observation
    axes to the largest (the inverse of ``slice_batch`` plus ``trim_batch_padding``).  Lists
    concatenate, nested dicts recurse, and anything else comes from the first batch."""
    if len(batches) == 1:
        return batches[0]
    sizes = {axis: max(b['mask_n'].shape[axis] for b in batches) for axis in (1, 2)}
    return _pad_cat(batches, sizes)


def _pad_cat(batches: list[dict[str, Any]], sizes: dict[int, int]) -> dict[str, Any]:
    out = {}
    for key, first in batches[0].items():
        values = [b[key] for b in batches]
        if isinstance(first, dict):
            out[key] = _pad_cat(values, sizes)
        elif isinstance(first, list):
            out[key] = [x for v in values for x in v]
        elif torch.is_tensor(first):
            for axis in _padded_axes(key):
                values = [_pad_to(v, axis, sizes[axis]) for v in values]
            out[key] = torch.cat(values)
        else:
            out[key] = first
    return out


def _pad_to(v: torch.Tensor, dim: int, size: int) -> torch.Tensor:
    if v.shape[dim] == size:
        return v
    shape = list(v.shape)
    shape[dim] = size - v.shape[dim]
    return torch.cat([v, v.new_zeros(shape)], dim=dim)


class SortishBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Batch sampler that sorts collection to reduce memory demands"""

    def __init__(
        self,
        m_i: np.ndarray,
        n_i_max: np.ndarray,
        batch_size: int,
        shuffle: bool = True,
        bucket_mult: int = 50,
        seed: int = 0,
    ):
        self.m_i = m_i
        self.n_i_max = n_i_max
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.bucket_mult = max(1, int(bucket_mult))
        self.seed = int(seed)
        self.n = len(m_i)

    def __len__(self) -> int:
        return int(np.ceil(self.n / self.batch_size))

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        idx = np.arange(self.n)
        if self.shuffle:
            idx = rng.permutation(idx)

        bucket_size = min(self.n, self.batch_size * self.bucket_mult)
        ordered: list[int] = []
        for start in range(0, self.n, bucket_size):
            chunk = idx[start : start + bucket_size]
            # sort by m first (primary), then n_i_max (secondary) - this minimises
            # the padded tensor area because m varies more widely than n_i_max and
            # area-based sorting groups datasets with the same product but different
            # shapes, causing cross-axis waste.
            order = np.lexsort((self.n_i_max[chunk], self.m_i[chunk]))
            ordered.extend(chunk[order].tolist())

        batches = [
            ordered[start : start + self.batch_size]
            for start in range(0, len(ordered), self.batch_size)
        ]
        if self.shuffle and len(batches) > 1:
            batch_order = rng.permutation(len(batches))
            batches = [batches[i] for i in batch_order]

        for batch in batches:
            yield batch


class Dataloader(torch.utils.data.DataLoader):
    """Wrapper for torch dataloader"""

    def __init__(
        self,
        path: Path,
        batch_size: int | None = None,
        sortish: bool = True,
        shuffle: bool = False,
        permute: bool = False,
        permute_seed: int = 0,
        bucket_mult: int = 50,
        sort_seed: int = 0,
        max_d: int | None = None,
        max_q: int | None = None,
        num_workers: int = 0,
        persistent_workers: bool = False,
        fits: tuple[str, ...] = (),
    ):
        col = Collection(
            path, permute=permute, permute_seed=permute_seed, max_d=max_d, max_q=max_q, fits=fits
        )
        pin_memory = torch.cuda.is_available()
        self._sortish = sortish
        self._shuffle = shuffle
        self._bucket_mult = bucket_mult
        self._sort_seed = sort_seed
        if batch_size is None:
            batch_size = len(col)
        else:
            batch_size = min(batch_size, len(col))
        self._batch_size_effective = batch_size

        use_sortish = sortish and batch_size < len(col)
        persistent = num_workers > 0 and persistent_workers
        if use_sortish:
            batch_sampler = SortishBatchSampler(
                m_i=col.m_i,
                n_i_max=col.n_i_max,
                batch_size=batch_size,
                shuffle=shuffle,
                bucket_mult=bucket_mult,
                seed=sort_seed,
            )
            super().__init__(
                dataset=col,
                batch_sampler=batch_sampler,
                pin_memory=pin_memory,
                collate_fn=collate_grouped,
                num_workers=num_workers,
                persistent_workers=persistent,
            )
        else:
            super().__init__(
                dataset=col,
                batch_size=batch_size,
                shuffle=shuffle,
                pin_memory=pin_memory,
                collate_fn=collate_grouped,
                num_workers=num_workers,
                persistent_workers=persistent,
            )

    def __repr__(self) -> str:
        return f'Dataloader(batch_size={self._batch_size_effective}) for {self.dataset}'

    def full_batch(self) -> dict[str, torch.Tensor]:
        col = self.dataset
        n = len(col)
        if n == 0:
            raise ValueError('cannot collate empty dataset')

        use_sortish = self._sortish and self._batch_size_effective < n
        if use_sortish:
            batch_sampler = SortishBatchSampler(
                m_i=col.m_i,
                n_i_max=col.n_i_max,
                batch_size=self._batch_size_effective,
                shuffle=self._shuffle,
                bucket_mult=self._bucket_mult,
                seed=self._sort_seed,
            )
            idx = [i for batch in batch_sampler for i in batch]
        else:
            idx = list(range(n))
            if self._shuffle:
                rng = np.random.default_rng(self._sort_seed)
                idx = rng.permutation(idx).tolist()

        batch = [col[i] for i in idx]
        return collate_grouped(batch)


# -----------------------------------------------------------------------------
if __name__ == '__main__':
    from metabeta.utils.config import data_from_yaml

    # load toy data
    data_cfg_path = Path('..', 'simulation', 'configs', 'small.yaml')
    data_fname = data_from_yaml(data_cfg_path, 'test')
    data_path = Path('..', 'outputs', 'data', data_fname)

    # get dataset collection
    col = Collection(data_path)
    print(col)

    # get dataloader
    dl = Dataloader(data_path, batch_size=8)
    minibatch = next(iter(dl))

    # print batch shapes
    for k, v in minibatch.items():
        print(f'{k}: {v.numpy().shape}')
    print(dl)
