import pytest
import torch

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


def _summary(values: list[float]) -> EvaluationSummary:
    t = torch.tensor(values)
    return EvaluationSummary(
        per_dataset=PerDatasetMetrics(
            posterior_nll=t,
            loo_nll=t + 10.0,
            pp_fit=t + 20.0,
        ),
        aggregated=AggregatedMetrics(
            corr={},
            nrmse={},
            coverage={0.1: {'ffx': torch.ones(1)}},
            ece={},
            eace={},
            lcr={},
            abs_lcr={},
            estimates={
                'ffx': t.unsqueeze(-1),
                'rfx': t.view(-1, 1, 1),
            },
        ),
    )


def test_merge_summaries_restores_original_dataset_order(monkeypatch):
    monkeypatch.setattr('metabeta.evaluation.cache.get_correlation', lambda *args, **kwargs: {})
    monkeypatch.setattr('metabeta.evaluation.cache.get_rmse', lambda *args, **kwargs: {})

    merged = _merge_summaries(
        partials=[_summary([30.0, 10.0]), _summary([20.0])],
        small_data_list=[
            {
                'ffx': torch.tensor([[30.0], [10.0]]),
                'rfx': torch.tensor([[[30.0]], [[10.0]]]),
                'mask_d': torch.ones(2, 1, dtype=torch.bool),
            },
            {
                'ffx': torch.tensor([[20.0]]),
                'rfx': torch.tensor([[[20.0]]]),
                'mask_d': torch.ones(1, 1, dtype=torch.bool),
            },
        ],
        batch_sizes=[2, 1],
        dataset_indices=[torch.tensor([2, 0]), torch.tensor([1])],
        likelihood_family=1,
        all_rfx_ranks=[],
    )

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
