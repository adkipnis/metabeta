import numpy as np
import pytest
import torch

from bayesvet import correctness

from metabeta.evaluation.cache import (
    _build_proposal,
    _fit_batch_mask,
    _merge_summaries,
    _parse_methods,
    _subset_batch,
)
from metabeta.utils.evaluation import AggregatedMetrics, EvaluationSummary, PerDatasetMetrics


def test_parse_methods_accepts_comma_separated_methods():
    assert _parse_methods('nuts, advi1,laplace') == ('nuts', 'advi1', 'laplace')


def test_parse_methods_rejects_unknown_method():
    with pytest.raises(ValueError, match='unknown cache method'):
        _parse_methods('nuts,bogus')


def test_fit_batch_mask_keeps_all_without_failed_key():
    batch = {'y': torch.zeros(3, 2)}

    mask = _fit_batch_mask(batch, 'nuts')

    assert mask.tolist() == [True, True, True]


def test_fit_batch_mask_drops_failed_rows():
    batch = {
        'y': torch.zeros(4, 2),
        'advi_failed': torch.tensor([False, True, False, True]),
    }

    mask = _fit_batch_mask(batch, 'advi')

    assert mask.tolist() == [True, False, True, False]


def test_subset_batch_only_indexes_dataset_axis_tensors():
    batch = {
        'y': torch.arange(12).reshape(4, 3),
        'advi_ffx': torch.arange(8).reshape(4, 2),
        'mask_d': torch.ones(4, 2, dtype=torch.bool),
        'constant': torch.arange(3),
        'label': 'unchanged',
    }
    mask = torch.tensor([True, False, True, False])

    out = _subset_batch(batch, mask)

    assert out['y'].shape == (2, 3)
    assert out['advi_ffx'].shape == (2, 2)
    assert out['mask_d'].shape == (2, 2)
    assert torch.equal(out['constant'], batch['constant'])
    assert out['label'] == 'unchanged'


def test_build_proposal_sets_time_per_dataset_from_duration():
    batch = {
        'laplace_ffx': torch.zeros(2, 3, 1),
        'laplace_sigma_rfx': torch.ones(2, 3, 1),
        'laplace_rfx': torch.zeros(2, 4, 3, 1),
        'laplace_duration': torch.tensor([0.1, 0.3]),
    }

    proposal = _build_proposal(batch, 'laplace', d_corr=0)

    assert proposal.tpd == pytest.approx(0.2)


def _summary(values: list[float], rfx_ranks: list[list[float]]) -> EvaluationSummary:
    """A partial summary of one batch: one ffx and one random effect, the latter in each of
    the batch's groups (m given by ``rfx_ranks``)."""
    t = torch.tensor(values)
    ranks = torch.tensor(rfx_ranks, dtype=torch.float64)  # (b, m)
    return EvaluationSummary(
        per_dataset=PerDatasetMetrics(
            posterior_nll=t,
            loo_nll=t + 10.0,
            pp_fit=t + 20.0,
        ),
        aggregated=AggregatedMetrics(
            corr={},
            nrmse={},
            ece={},
            eace={},
            ranks={'ffx': (t / 100).unsqueeze(-1).double(), 'rfx': ranks.unsqueeze(-1)},
            estimates={'ffx': t.unsqueeze(-1), 'rfx': torch.zeros(ranks.shape).unsqueeze(-1)},
        ),
    )


def _small_data(values: list[float], m: int) -> dict[str, torch.Tensor]:
    b = len(values)
    return {
        'ffx': torch.tensor(values).unsqueeze(-1),
        'sigma_rfx': torch.ones(b, 1),
        'rfx': torch.zeros(b, m, 1),
        'mask_d': torch.ones(b, 1, dtype=torch.bool),
        'mask_q': torch.ones(b, 1, dtype=torch.bool),
        'mask_mq': torch.ones(b, m, 1, dtype=torch.bool),
    }


def _merge(m: int = 2) -> EvaluationSummary:
    """Two batches of 2 datasets with 1 group and 1 dataset with 2 groups, in shuffled order, from
    a split of at most m groups."""
    return _merge_summaries(
        partials=[_summary([30.0, 10.0], [[0.1], [0.4]]), _summary([20.0], [[0.6, 0.9]])],
        small_data_list=[_small_data([30.0, 10.0], m=1), _small_data([20.0], m=2)],
        batch_sizes=[2, 1],
        dataset_indices=[torch.tensor([2, 0]), torch.tensor([1])],
        m=m,
    )


def test_merge_summaries_restores_original_dataset_order():
    merged = _merge()

    torch.testing.assert_close(
        merged.per_dataset.posterior_nll,
        torch.tensor([10.0, 20.0, 30.0]),
    )
    torch.testing.assert_close(
        merged.per_dataset.loo_nll,
        torch.tensor([20.0, 30.0, 40.0]),
    )
    torch.testing.assert_close(
        merged.aggregated.estimates['ffx'].squeeze(-1),
        torch.tensor([10.0, 20.0, 30.0]),
    )


def test_merge_summaries_scores_the_active_groups_only():
    """The 1-group batch pads to 2 groups with NaN ranks, which the pooled ECE skips (a pad
    of 0 would count as a ground truth below every draw)."""
    merged = _merge()

    active = np.array([[0.1], [0.4], [0.6], [0.9]])
    assert torch.isnan(merged.aggregated.ranks['rfx']).sum() == 2
    np.testing.assert_allclose(
        merged.aggregated.ece['rfx'].numpy(), correctness.coverage_error(active)
    )
    np.testing.assert_allclose(merged.aggregated.corr['ffx'].numpy(), [1.0])


def test_merge_summaries_keeps_the_groups_of_a_batch_without_fits():
    """The split's largest dataset has 3 groups, and its fit failed."""
    merged, without = _merge(m=3), _merge()

    assert merged.aggregated.ranks['rfx'].shape == (3, 3, 1)
    assert merged.aggregated.estimates['rfx'].shape == (3, 3, 1)
    torch.testing.assert_close(merged.aggregated.ece['rfx'], without.aggregated.ece['rfx'])


def test_force_refresh_env_switch(monkeypatch):
    """METABETA_REFRESH_METHODS bypasses caches for the listed methods only."""
    from metabeta.utils.posterior_eval import _force_refresh

    monkeypatch.delenv('METABETA_REFRESH_METHODS', raising=False)
    assert not _force_refresh('imhLaplace')

    monkeypatch.setenv('METABETA_REFRESH_METHODS', 'imhLaplace, isLaplace')
    assert _force_refresh('imhLaplace')
    assert _force_refresh('isLaplace')
    assert not _force_refresh('mb')
    assert not _force_refresh('nuts')

    monkeypatch.setenv('METABETA_REFRESH_METHODS', 'all')
    assert _force_refresh('mb')

    monkeypatch.setenv('METABETA_REFRESH_METHODS', '')
    assert not _force_refresh('imhLaplace')
