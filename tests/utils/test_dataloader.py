from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from metabeta.utils.dataloader import Collection, Dataloader, chunk_rows
from metabeta.utils.fits import save_fits


@pytest.fixture(scope='session')
def dataset_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``test.npz`` with a ``test.laplace.npz`` fit file next to it."""
    path = tmp_path_factory.mktemp('dataloader-data') / 'test.npz'
    rng = np.random.default_rng(42)

    n_datasets = 8
    max_d = 4
    max_q = 2
    max_m = 5
    max_n = 32
    d_vals = np.array([2, 3, 4, 2, 3, 4, 2, 4], dtype=np.int64)
    q_vals = np.array([1, 1, 2, 1, 2, 2, 1, 2], dtype=np.int64)
    m_vals = np.array([3, 4, 5, 3, 4, 5, 3, 4], dtype=np.int64)

    X = np.zeros((n_datasets, max_n, max_d), dtype=np.float32)
    y = np.zeros((n_datasets, max_n), dtype=np.float32)
    groups = np.zeros((n_datasets, max_n), dtype=np.int64)
    ns = np.zeros((n_datasets, max_m), dtype=np.int64)

    for i in range(n_datasets):
        m_i = int(m_vals[i])
        counts = rng.integers(2, 8, size=m_i, dtype=np.int64)
        n_i = int(counts.sum())
        ns[i, :m_i] = counts
        groups[i, :n_i] = np.repeat(np.arange(m_i), counts)
        X[i, :n_i, 0] = 1.0
        X[i, :n_i, 1 : d_vals[i]] = rng.normal(size=(n_i, int(d_vals[i]) - 1))
        y[i, :n_i] = rng.normal(size=n_i)

    n = ns.sum(axis=1).astype(np.int64)
    s_fit = 3
    np.savez(
        path,
        ffx=np.zeros((n_datasets, max_d), dtype=np.float32),
        sigma_rfx=np.ones((n_datasets, max_q), dtype=np.float32),
        sigma_eps=np.ones(n_datasets, dtype=np.float32),
        corr_rfx=np.repeat(np.eye(max_q, dtype=np.float32)[None, :, :], n_datasets, axis=0),
        rfx=np.zeros((n_datasets, max_m, max_q), dtype=np.float32),
        likelihood_family=np.zeros(n_datasets, dtype=np.int64),
        nu_ffx=np.zeros((n_datasets, max_d), dtype=np.float32),
        tau_ffx=np.ones((n_datasets, max_d), dtype=np.float32),
        tau_rfx=np.ones((n_datasets, max_q), dtype=np.float32),
        tau_eps=np.ones(n_datasets, dtype=np.float32),
        eta_rfx=np.zeros(n_datasets, dtype=np.float32),
        family_ffx=np.zeros(n_datasets, dtype=np.int64),
        family_sigma_rfx=np.zeros(n_datasets, dtype=np.int64),
        family_sigma_eps=np.zeros(n_datasets, dtype=np.int64),
        y=y,
        X=X,
        groups=groups,
        m=m_vals,
        n=n,
        ns=ns,
        d=d_vals,
        q=q_vals,
        sd_y=np.ones(n_datasets, dtype=np.float32),
    )
    laplace = {
        'laplace_ffx': np.zeros((n_datasets, max_d, s_fit), dtype=np.float32),
        'laplace_sigma_rfx': np.ones((n_datasets, max_q, s_fit), dtype=np.float32),
        'laplace_sigma_eps': np.ones((n_datasets, 1, s_fit), dtype=np.float32),
        'laplace_rfx': np.zeros((n_datasets, max_q, max_m, s_fit), dtype=np.float32),
        'laplace_corr_rfx': np.repeat(
            np.eye(max_q, dtype=np.float32)[None, None, None, :, :],
            n_datasets,
            axis=0,
        ).repeat(s_fit, axis=2),
        'laplace_duration': np.ones(n_datasets, dtype=np.float32),
        'laplace_failed': np.zeros(n_datasets, dtype=bool),
    }
    save_fits(path, 'laplace', laplace)
    return path


def test_collection_loads_and_repr(dataset_path: Path):
    col = Collection(dataset_path, permute=True)
    assert len(col) > 0
    rep = repr(col)
    assert rep.startswith('Collection(')
    assert 'max(fixed)=' in rep
    assert 'max(random)=' in rep


def test_getitem_shapes_and_permutations(dataset_path: Path):
    col = Collection(dataset_path, permute=True)
    ds = col[0]

    for key in ('X', 'Z', 'y', 'ns', 'm', 'n', 'd', 'q'):
        assert key in ds

    n = int(ds['n'])
    m = int(ds['m'])
    d_max = int(col.d)
    q_max = int(col.q)

    assert ds['X'].shape == (n, d_max)
    assert ds['Z'].shape == (n, q_max)
    assert ds['y'].shape == (n,)

    # ns is max-padded for the collator
    assert ds['ns'].ndim == 1
    assert int(ds['ns'][:m].sum()) == n
    assert (ds['ns'][m:] == 0).all()

    # permutations exist when permute=True
    assert 'dperm' in ds
    assert 'qperm' in ds
    assert ds['dperm'].shape == (d_max,)
    assert ds['qperm'].shape == (q_max,)

    # permutation sanity: a true permutation of [0..d_max-1] / [0..q_max-1]
    assert np.array_equal(np.sort(ds['dperm']), np.arange(d_max))
    assert np.array_equal(np.sort(ds['qperm']), np.arange(q_max))

    # intercept fixed (assumed by your sample_permutation)
    assert int(ds['dperm'][0]) == 0
    assert int(ds['qperm'][0]) == 0


def test_dataloader_wrapper_shapes_and_dtypes(dataset_path: Path):
    bs = 4
    dl = Dataloader(dataset_path, batch_size=bs)
    batch = next(iter(dl))

    assert isinstance(batch, dict)

    for key in ('X', 'Z', 'y', 'ns', 'mask_n', 'mask_m', 'mask_d', 'mask_q', 'rfx'):
        assert key in batch
        assert isinstance(batch[key], torch.Tensor)

    # shapes
    assert batch['X'].ndim == 4  # (B, m_max, n_i_max, d_max)
    assert batch['Z'].ndim == 4  # (B, m_max, n_i_max, q_max)
    assert batch['y'].ndim == 3  # (B, m_max, n_i_max)

    B, m_max, n_i_max, d_max = batch['X'].shape
    assert B == bs
    assert batch['Z'].shape[:3] == (B, m_max, n_i_max)
    assert batch['y'].shape == (B, m_max, n_i_max)
    assert batch['ns'].shape == (B, m_max)
    assert batch['rfx'].shape == (B, m_max, batch['Z'].shape[-1])

    # dtypes
    assert batch['X'].dtype == torch.float32
    assert batch['Z'].dtype == torch.float32
    assert batch['y'].dtype == torch.float32
    assert batch['ns'].dtype == torch.int64
    assert batch['mask_n'].dtype == torch.bool
    assert batch['mask_m'].dtype == torch.bool
    assert batch['mask_d'].dtype == torch.bool
    assert batch['mask_q'].dtype == torch.bool


def test_full_batch_exposes_original_dataset_indices(dataset_path: Path):
    dl = Dataloader(dataset_path, batch_size=3, sortish=False)
    batch = dl.full_batch()

    torch.testing.assert_close(batch['_idx'], torch.arange(len(dl.dataset)))


def test_collection_merges_only_requested_fits(dataset_path: Path):
    plain = Collection(dataset_path, permute=False)
    assert plain.fits == ()
    assert not any(k.startswith('laplace_') for k in plain.raw)

    col = Collection(dataset_path, permute=False, fits=('laplace',))
    assert col.fits == ('laplace',)
    assert col.raw['laplace_ffx'].shape[0] == len(col)
    assert "fits=['laplace']" in repr(col)


def test_dataloader_collates_laplace_fit_samples(dataset_path: Path):
    bs = 4
    dl = Dataloader(dataset_path, batch_size=bs, sortish=False, fits=('laplace',))
    batch = next(iter(dl))

    assert batch['laplace_ffx'].shape == (bs, 3, 4)
    assert batch['laplace_sigma_rfx'].shape == (bs, 3, 2)
    assert batch['laplace_sigma_eps'].shape == (bs, 3)
    assert batch['laplace_rfx'].shape == (bs, 5, 3, 2)
    assert batch['laplace_corr_rfx'].shape == (bs, 3, 2, 2)
    assert batch['laplace_duration'].shape == (bs,)
    assert batch['laplace_failed'].shape == (bs,)


def test_mask_n_matches_ns(dataset_path: Path):
    dl = Dataloader(dataset_path, batch_size=4)
    batch = next(iter(dl))

    ns = batch['ns'].to(torch.int64)
    n_i_max = batch['y'].shape[-1]
    t = torch.arange(n_i_max, dtype=torch.int64)[None, None, :]
    expected = t < ns[:, :, None]

    assert torch.equal(batch['mask_n'], expected)


def test_mask_m_matches_ns_nonzero(dataset_path: Path):
    dl = Dataloader(dataset_path, batch_size=4)
    batch = next(iter(dl))

    expected = batch['ns'] != 0
    assert torch.equal(batch['mask_m'], expected)


def test_mask_dq_are_rowwise_permuted(dataset_path: Path):
    # This checks that mask_d/mask_q correspond to 'd'/'q' sizes *after* applying dperm/qperm.
    col = Collection(dataset_path, permute=True)

    # build a small batch deterministically - sortish=False keeps items in index order
    # so col[i] and dl's iteration agree on which item occupies position i
    batch_np = [col[i] for i in range(min(4, len(col)))]

    # use the public wrapper to collate (through iteration)
    dl = Dataloader(dataset_path, batch_size=len(batch_np), sortish=False, permute=True)
    batch = next(iter(dl))

    d_max = batch['mask_d'].shape[-1]
    q_max = batch['mask_q'].shape[-1]

    # reconstruct expected masks from each sample's d/q and permutation
    exp_d = torch.zeros_like(batch['mask_d'])
    exp_q = torch.zeros_like(batch['mask_q'])

    for b, ds in enumerate(batch_np):
        d_i = int(ds['d'])
        q_i = int(ds['q'])

        base_d = np.zeros((d_max,), dtype=bool)
        base_d[:d_i] = True
        base_q = np.zeros((q_max,), dtype=bool)
        base_q[:q_i] = True

        if 'dperm' in ds:
            base_d = base_d[np.asarray(ds['dperm'], dtype=int)]
        if 'qperm' in ds:
            base_q = base_q[np.asarray(ds['qperm'], dtype=int)]

        exp_d[b] = torch.as_tensor(base_d, dtype=torch.bool)
        exp_q[b] = torch.as_tensor(base_q, dtype=torch.bool)

    assert torch.equal(batch['mask_d'], exp_d)
    assert torch.equal(batch['mask_q'], exp_q)

    # qperm must equal the first q elements of dperm (within-group invariant)
    for ds in batch_np:
        if 'dperm' in ds:
            np.testing.assert_array_equal(ds['dperm'][: len(ds['qperm'])], ds['qperm'])

    # mask_mq and mask_corr must be derived from the final (possibly permuted) mask_q.
    expected_mq = batch['mask_m'].unsqueeze(-1) & batch['mask_q'].unsqueeze(-2)
    assert torch.equal(batch['mask_mq'], expected_mq)

    mq = batch['mask_q']
    q = mq.shape[-1]
    if q >= 2:
        expected_corr = torch.stack(
            [mq[..., i] & mq[..., j] for i in range(1, q) for j in range(i)], dim=-1
        )
        assert torch.equal(batch['mask_corr'], expected_corr)
    else:
        assert batch['mask_corr'].shape[-1] == 0


def test_dataloader_repr(dataset_path: Path):
    dl = Dataloader(dataset_path, batch_size=8)
    rep = repr(dl)
    assert rep.startswith('Dataloader(')
    assert 'batch_size=8' in rep
    assert 'Collection(' in rep


def test_dataloader_respects_explicit_max_dims(dataset_path: Path):
    col_default = Collection(dataset_path, permute=True)
    d_override = int(col_default.d) + 2
    q_override = int(col_default.q) + 2

    col = Collection(dataset_path, permute=True, max_d=d_override, max_q=q_override)
    assert col.d == d_override
    assert col.q == q_override

    dl = Dataloader(dataset_path, batch_size=4, sortish=False, max_d=d_override, max_q=q_override)
    batch = next(iter(dl))
    assert batch['X'].shape[-1] == d_override
    assert batch['Z'].shape[-1] == q_override
    assert batch['mask_d'].shape[-1] == d_override
    assert batch['mask_q'].shape[-1] == q_override


def test_collection_rejects_too_small_overrides(dataset_path: Path):
    col_default = Collection(dataset_path, permute=True)
    with pytest.raises(ValueError, match='max_d override'):
        Collection(dataset_path, permute=True, max_d=int(col_default.d) - 1)
    with pytest.raises(ValueError, match='max_q override'):
        Collection(dataset_path, permute=True, max_q=int(col_default.q) - 1)


# ---------------------------------------------------------------------------
# trim_batch_padding / Proposal.resize_groups


def _padded_batch():
    """Two datasets (m=2/ns=[3,2] and m=3/ns=[4,1,2]) collated with split-wide padding
    (m_pad=6, n_pad=9) - i.e. what slicing a larger collation leaves behind."""
    import torch

    B, m_pad, n_pad, d, q, S = 2, 6, 9, 3, 2, 5
    ns = torch.zeros(B, m_pad, dtype=torch.long)
    ns[0, :2] = torch.tensor([3, 2])
    ns[1, :3] = torch.tensor([4, 1, 2])
    mask_n = torch.zeros(B, m_pad, n_pad, dtype=torch.bool)
    for b in range(B):
        for j in range(m_pad):
            mask_n[b, j, : ns[b, j]] = True
    fill = mask_n.float()
    batch = {
        'X': fill.unsqueeze(-1) * torch.randn(B, m_pad, n_pad, d),
        'Z': fill.unsqueeze(-1) * torch.randn(B, m_pad, n_pad, q),
        'y': fill * torch.randn(B, m_pad, n_pad),
        'ns': ns,
        'mask_n': mask_n,
        'mask_m': ns != 0,
        'rfx': (ns != 0).float().unsqueeze(-1) * torch.randn(B, m_pad, q),
        'nuts_rfx': (ns != 0).float()[:, :, None, None] * torch.randn(B, m_pad, S, q),
        'mask_d': torch.ones(B, d, dtype=torch.bool),
        'ffx': torch.randn(B, d),
        'corr_rfx': torch.eye(q).expand(B, q, q).clone(),
        'stats': {'beta_est': torch.randn(B, d)},
    }
    return batch


def test_trim_batch_padding_shrinks_to_own_maxima():
    from metabeta.utils.dataloader import trim_batch_padding

    batch = _padded_batch()
    out = trim_batch_padding(batch)
    assert out['X'].shape == (2, 3, 4, 3)
    assert out['Z'].shape == (2, 3, 4, 2)
    assert out['y'].shape == (2, 3, 4)
    assert out['mask_n'].shape == (2, 3, 4)
    assert out['ns'].shape == (2, 3) and out['mask_m'].shape == (2, 3)
    assert out['rfx'].shape == (2, 3, 2)
    assert out['nuts_rfx'].shape == (2, 3, 5, 2)
    # globals and nested stats untouched
    assert out['mask_d'].shape == (2, 3) and out['ffx'].shape == (2, 3)
    assert out['corr_rfx'].shape == (2, 2, 2)
    assert torch.equal(out['stats']['beta_est'], batch['stats']['beta_est'])
    # values are the leading slices of the originals
    assert torch.equal(out['X'], batch['X'][:, :3, :4])
    assert torch.equal(out['nuts_rfx'], batch['nuts_rfx'][:, :3])
    # already-tight batches pass through
    assert trim_batch_padding(out) is out


def test_trim_batch_padding_refuses_nonzero_padding():
    import pytest

    from metabeta.utils.dataloader import trim_batch_padding

    batch = _padded_batch()
    batch['rfx'][0, 5, 0] = 1.0  # a "padding" group that holds data
    with pytest.raises(ValueError):
        trim_batch_padding(batch)


def _own_padding_batch(ns: list[int], s: int, q: int = 2) -> dict:
    """One dataset with groups of sizes `ns`, collated at its own padding, with a NUTS fit of
    `s` draws and analytical stats."""
    m, n = len(ns), max(ns)
    mask_n = (torch.arange(n) < torch.tensor(ns)[:, None]).unsqueeze(0)  # (1, m, n)
    fill = mask_n.float()
    return {
        'X': fill.unsqueeze(-1) * torch.randn(1, m, n, 3),
        'y': fill * torch.randn(1, m, n),
        'ns': torch.tensor([ns]),
        'mask_n': mask_n,
        'mask_m': torch.ones(1, m, dtype=torch.bool),
        'rfx': torch.randn(1, m, q),
        'corr_rfx': torch.eye(q).unsqueeze(0),
        'nuts_rfx': torch.randn(1, m, s, q),
        'nuts_sigma_rfx': torch.rand(1, s, q),
        'nuts_corr_rfx': torch.eye(q).expand(1, s, q, q).clone(),
        'stats': {
            'beta_est': torch.randn(1, 3),
            'blup_est': torch.randn(1, m, q),
            'blup_var': torch.rand(1, m, q),
        },
    }


def _assert_same_batch(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], dict):
            _assert_same_batch(a[key], b[key])
        else:
            assert torch.equal(a[key], b[key]), key


@pytest.mark.parametrize('s', [3, 4], ids=['fewer-draws-than-groups', 'draws-equal-groups'])
def test_concatenated_batches_slice_and_trim_back_to_each_batch(s: int):
    from metabeta.utils.dataloader import concat_batches, slice_batch, trim_batch_padding

    torch.manual_seed(0)
    parts = [_own_padding_batch([4, 2], s), _own_padding_batch([1, 3, 2, 2], s)]

    joined = concat_batches(parts)

    for i, part in enumerate(parts):
        _assert_same_batch(trim_batch_padding(slice_batch(joined, i, i + 1)), part)


def test_proposal_resize_groups_round_trip():
    import pytest

    from metabeta.utils.results import Proposal

    b, m, s, q = 2, 4, 6, 2
    samples_l = torch.zeros(b, m, s, q)
    samples_l[:, :3] = torch.randn(b, 3, s, q)
    p = Proposal(
        {
            'global': {'samples': torch.randn(b, s, 5), 'log_prob': torch.zeros(b, s)},
            'local': {'samples': samples_l, 'log_prob': torch.zeros(b, m, s)},
        },
        has_sigma_eps=False,
    )
    trimmed = p.resize_groups(3)
    assert trimmed.samples_l.shape == (b, 3, s, q) and trimmed.log_prob_l.shape == (b, 3, s)
    assert torch.equal(trimmed.samples_g, p.samples_g)
    padded = trimmed.resize_groups(m)
    assert torch.equal(padded.samples_l, samples_l)
    assert p.resize_groups(m) is p
    # trailing groups are padding for the target batch by construction - dropped even when
    # they hold draws (legacy hybrid caches); the source proposal is untouched
    dropped = p.resize_groups(2)
    assert dropped.samples_l.shape == (b, 2, s, q)
    assert torch.equal(dropped.samples_l, samples_l[:, :2])
    assert torch.equal(p.samples_l, samples_l)


def test_chunk_rows_ends_a_chunk_where_padding_passes_the_bound():
    m, n = np.array([9, 10, 10, 20, 20]), np.full(5, 4)
    kwargs = dict(draws=10, max_rows=64)

    # padding is 1 of 30 groups in the first three rows, and 31 of 80 with the fourth
    assert chunk_rows(m, n, max_padding=0.2, **kwargs) == [(0, 3), (3, 5)]
    assert chunk_rows(m, n, max_padding=0.4, **kwargs) == [(0, 5)]
    assert chunk_rows(m, n, **kwargs) == [(0, 5)]  # no bound by default


@pytest.mark.parametrize('max_padding', [1.0, 0.2])
def test_chunk_rows_fills_each_chunk_up_to_its_limits(max_padding: float):
    rng = np.random.default_rng(0)
    m, n = rng.integers(1, 60, 200), rng.integers(1, 40, 200)
    draws, max_rows, budget = 10, 16, 20_000  # some rows alone exceed the budget

    chunks = chunk_rows(
        m, n, draws=draws, max_rows=max_rows, max_elements=budget, max_padding=max_padding
    )

    def elements(start: int, end: int) -> int:
        return (end - start) * m[start:end].max() * n[start:end].max() * draws

    def padding(start: int, end: int) -> float:
        return 1 - (m[start:end] * n[start:end]).sum() * draws / elements(start, end)

    def within_limits(start: int, end: int) -> bool:
        return elements(start, end) <= budget and padding(start, end) <= max_padding

    assert [start for start, _ in chunks] == [0] + [end for _, end in chunks[:-1]]
    assert chunks[-1][1] == len(m)
    assert any(end - start == 1 and elements(start, end) > budget for start, end in chunks)
    for start, end in chunks:
        assert end - start <= max_rows
        assert end - start == 1 or within_limits(start, end)
        if end < len(m):  # the next row would pass a limit
            assert end - start == max_rows or not within_limits(start, end + 1)
