"""Tests for the comparison plot of evaluation/evaluate.py, which reads the summaries."""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg', force=True)

import numpy as np
import pytest
import torch

from metabeta.evaluation import scores
from metabeta.evaluation.evaluate import Evaluator, setup
from metabeta.utils.dataloader import subset_batch
from metabeta.utils.evaluation import EvaluationSummary, subset_proposal
from metabeta.utils.fits import save_fits
from metabeta.utils.posterior_eval import load_or_compute_summary
from metabeta.utils.results import Proposal

B, M, N, S = 5, 3, 6, 40
SD_Y = torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0])


def _batch() -> dict[str, torch.Tensor]:
    """Five Gaussian datasets with d = 2 and q = 1, where the first one lacks its last group."""
    torch.manual_seed(0)
    mask_m = torch.ones(B, M, dtype=torch.bool)
    mask_m[0, -1] = False
    mask_n = mask_m[..., None].expand(B, M, N)
    X = torch.cat([torch.ones(B, M, N, 1), torch.randn(B, M, N, 1)], -1) * mask_n[..., None]
    ffx, rfx = torch.randn(B, 2), torch.randn(B, M, 1) * mask_m[..., None]
    eta = torch.einsum('bmnd,bd->bmn', X, ffx) + rfx
    return {
        'X': X,
        'Z': X[..., :1],
        'y': (eta + 0.5 * torch.randn(B, M, N)) * mask_n,
        'ffx': ffx,
        'sigma_rfx': torch.rand(B, 1) + 0.5,
        'sigma_eps': torch.rand(B) + 0.5,
        'rfx': rfx,
        'sd_y': SD_Y,
        'mask_d': torch.ones(B, 2, dtype=torch.bool),
        'mask_q': torch.ones(B, 1, dtype=torch.bool),
        'mask_m': mask_m,
        'mask_mq': mask_m[..., None],
        'mask_n': mask_n,
    }


def _proposal(seed: int = 1) -> Proposal:
    torch.manual_seed(seed)
    return Proposal(
        {
            'global': {'samples': torch.randn(B, S, 4).abs()},
            'local': {'samples': torch.randn(B, M, S, 1)},
        },
        has_sigma_eps=True,
    )


def _evaluator(tmp_path: Path, **cfg) -> Evaluator:
    """An evaluator of a test set at tmp_path / test.npz, without a checkpoint."""
    defaults = dict(
        models='MB,NUTS',
        partition='test',
        likelihood_family=0,
        n_samples=S,
        seed=0,
        batch_size=8,
        summary_chunk_size=4,
        rescale=False,
        all_datasets=False,
        plot=True,
        plot_suffix='',
        show=False,
        save_tables=False,
    )
    evaluator = Evaluator.__new__(Evaluator)
    evaluator.cfg = argparse.Namespace(**(defaults | cfg))
    evaluator.run_name = evaluator.legacy_run_name = 'run'
    evaluator.checkpoint_prefix = 'latest'
    evaluator.ckpt_dir = None
    evaluator.data_path_test = evaluator.data_path_valid = tmp_path / 'test.npz'
    evaluator.plot_dir = tmp_path / 'plots'
    evaluator.results_dir = None
    return evaluator


@pytest.fixture
def plotted(monkeypatch) -> list[tuple]:
    """The positional arguments of each call of `plot_comparison`, in place of a figure."""
    calls = []
    monkeypatch.setattr(
        'metabeta.evaluation.evaluate.plot_comparison', lambda *args, **kwargs: calls.append(args)
    )
    return calls


@pytest.mark.parametrize('rescale', [False, True])
def test_plotted_arrays_equal_those_of_the_draws(tmp_path, plotted, rescale):
    """The ranks and means of a stored summary, and the ground truth beside them, are those of
    the draws on the scale of the outcomes (standardized or not)."""
    evaluator, batch, proposal = _evaluator(tmp_path, rescale=rescale), _batch(), _proposal()
    scale = SD_Y if rescale else torch.ones(B)
    draws = {
        'ffx': proposal.ffx * scale[:, None, None],
        'sigma_rfx': proposal.sigma_rfx * scale[:, None, None],
        'rfx': proposal.rfx * scale[:, None, None, None],
        'sigma_eps': proposal.sigma_eps[..., None] * scale[:, None, None],
    }
    truth = {
        'ffx': batch['ffx'] * scale[:, None],
        'sigma_rfx': batch['sigma_rfx'] * scale[:, None],
        'rfx': batch['rfx'] * scale[:, None, None],
        'sigma_eps': batch['sigma_eps'][:, None] * scale[:, None],
    }
    if rescale:
        proposal.rescale(batch['sd_y'])  # as every source of a proposal does
    evaluator.summary(proposal, batch).save(tmp_path / 'summary.bv.pt')

    evaluator.plot('test', {'MB': EvaluationSummary.load(tmp_path / 'summary.bv.pt')}, batch)

    ((summary,), _, _, data, _) = plotted[0]
    active = batch['mask_mq']
    for key, x in draws.items():
        below = (x < truth[key].unsqueeze(-2)).double().mean(-2)
        ranks, means = summary.aggregated.ranks[key], summary.aggregated.estimates[key]
        plotted_truth = scores.truths(data)[key]
        if key == 'rfx':
            assert torch.isnan(ranks[~active]).all() and torch.isnan(plotted_truth[~active]).all()
            ranks, below = ranks[active], below[active]
            plotted_truth, expected_truth = plotted_truth[active], truth[key][active]
        else:
            expected_truth = truth[key]
        torch.testing.assert_close(ranks, below)
        torch.testing.assert_close(means.reshape(x.mean(-2).shape), x.mean(-2))
        torch.testing.assert_close(plotted_truth, expected_truth)


@pytest.fixture
def cached(tmp_path, monkeypatch) -> Evaluator:
    """An evaluator with stored summaries of MB (40 draws) and NUTS (30 draws in the fit file),
    which fails the test if it loads or samples a draw."""
    evaluator, batch = _evaluator(tmp_path), _batch()
    np.savez(evaluator.data_path_test, m=np.full(B, M), y=np.zeros((B, N)))
    fits = {'nuts_ffx': np.zeros((B, 2, 30)), 'nuts_duration': np.ones(B)}
    save_fits(evaluator.data_path_test, 'nuts', fits)
    for seed, method in enumerate(('mb', 'nuts')):
        summary = evaluator.summary(_proposal(seed), batch)
        summary.save(evaluator._summary_cache_path('test', method))

    def load_batch(partition, fits=()):
        assert fits == (), 'the batch was loaded with the draws of the fits'
        return None, batch, evaluator.data_path_test

    def refuse(*args, **kwargs):
        raise AssertionError('posterior draws were loaded or sampled')

    monkeypatch.setattr(evaluator, '_get_partition_data', load_batch)
    for name in ('_fit_proposal_from_npz', '_fit2proposal', '_load_or_sample_mb', '_refine_mb'):
        monkeypatch.setattr(evaluator, name, refuse)
    return evaluator


def test_cached_summaries_are_plotted_without_draws(cached):
    cached.go()

    path = cached.plot_dir / 'comparison_latest.pdf'
    assert path.read_bytes().startswith(b'%PDF')


def test_each_method_is_plotted_with_its_label_and_number_of_draws(cached, plotted):
    cached.go()

    (_, labels, n_samples, _, _) = plotted[0]
    assert labels == ['MB$^0$', 'NUTS']  # the raw flow is MB^0 in figures
    assert n_samples == [S, 30]


def test_table_only_run_neither_plots_nor_loads_the_batch(cached, plotted, monkeypatch, tmp_path):
    cached.cfg.plot, cached.cfg.save_tables = False, True
    cached.results_dir = tmp_path

    def refuse(*args, **kwargs):
        raise AssertionError('the batch was loaded')

    monkeypatch.setattr(cached, '_get_partition_data', refuse)
    cached.go()

    assert plotted == []
    assert 'MB' in (tmp_path / 'evaluate.md').read_text()


def test_plot_is_on_by_default(monkeypatch):
    monkeypatch.setattr(
        'sys.argv', ['evaluate.py', '--data_path_test', 'test.npz', '--models', 'NUTS']
    )

    assert setup().plot is True


# the reference did not converge on the second dataset, and ADVI failed on the fourth
CONVERGED = np.array([True, False, True, True, True])
ADVI_SUCCEEDED = np.array([True, True, True, False, True])


@pytest.fixture
def oracle(tmp_path, monkeypatch) -> Evaluator:
    """An evaluator beside the summaries that oracle_posterior.py stores for its `_conv` tables,
    which fails the test if it loads or samples a draw."""
    evaluator = _evaluator(tmp_path, models='MB,NUTS,ADVI', oracle_summaries=True)
    batch, path = _batch(), evaluator.data_path_test
    evaluator.ckpt_dir = tmp_path / 'run'
    evaluator.ckpt_dir.mkdir()
    (evaluator.ckpt_dir / 'latest.pt').touch()
    np.savez(path, m=np.full(B, M), y=np.zeros((B, N)))
    diagnostics = {
        'nuts2_rhat': np.where(CONVERGED, 1.0, 1.2)[:, None],
        'nuts2_ess': np.full((B, 1), 900.0),
        'nuts2_ess_tail': np.full((B, 1), 900.0),
        'nuts2_divergences': np.zeros((B, 4), dtype=np.int64),
        'nuts2_draws': np.full(B, 2000),
        'nuts2_level': np.full(B, 2),
    }
    save_fits(path, 'nuts2', diagnostics)
    save_fits(path, 'nuts', {'nuts_ffx': np.zeros((B, 2, 30))})
    save_fits(path, 'advi1', {'advi1_ffx': np.zeros((B, 2, 20)), 'advi1_failed': ~ADVI_SUCCEEDED})
    checkpoint = dict(ckpt_dir=evaluator.ckpt_dir, prefix='latest', n_samples=S, seed=0)
    for seed, (method, mask, key) in enumerate(
        [
            ('mb', CONVERGED, checkpoint),
            ('nuts', CONVERGED, {}),
            ('advi1', CONVERGED & ADVI_SUCCEEDED, {}),
        ]
    ):
        proposal = subset_proposal(_proposal(seed), mask)
        load_or_compute_summary(
            proposal, subset_batch(batch, mask), path, method, mask, 0, False, **key
        )

    def load_batch(partition, fits=()):
        assert fits == (), 'the batch was loaded with the draws of the fits'
        return None, batch, path

    def refuse(*args, **kwargs):
        raise AssertionError('posterior draws were loaded or sampled')

    monkeypatch.setattr(evaluator, '_get_partition_data', load_batch)
    for name in ('_fit_proposal_from_npz', '_fit2proposal', '_load_or_sample_mb', '_refine_mb'):
        monkeypatch.setattr(evaluator, name, refuse)
    return evaluator


def test_oracle_summaries_are_scored_against_their_own_datasets(oracle, monkeypatch):
    """Recomputing r from the plotted means and truths gives each summary's own r, which fails
    when a row is paired with the datasets of another."""
    calls = {}

    def capture(summaries, labels, n_samples, data, rng, masks, **kwargs):
        calls.update(summaries=summaries, labels=labels, n=n_samples, data=data, masks=masks)

    monkeypatch.setattr('metabeta.evaluation.evaluate.plot_comparison', capture)
    oracle.go()

    assert calls['labels'] == ['MB$^0$', 'NUTS', 'ADVI']
    assert calls['n'] == [S, 30, 20]
    assert [int(mask.sum()) for mask in calls['masks']] == [4, 4, 3]
    truth = scores.truths(calls['data'])
    for summary, mask in zip(calls['summaries'], calls['masks'], strict=True):
        ag, own = summary.aggregated, {key: x[mask] for key, x in truth.items()}
        rescored = scores.parameter_scores(ag.ranks, ag.estimates, own)
        torch.testing.assert_close(rescored['corr']['ffx'], ag.corr['ffx'])
        torch.testing.assert_close(rescored['nrmse']['rfx'], ag.nrmse['rfx'])


def test_oracle_summaries_draw_a_figure(oracle):
    oracle.go()

    path = oracle.plot_dir / 'comparison_latest.pdf'
    assert path.read_bytes().startswith(b'%PDF')


@pytest.mark.parametrize('fault', ['missing', 'stale'])
def test_missing_or_stale_oracle_summary_raises(oracle, plotted, tmp_path, fault):
    (path,) = tmp_path.glob('summary_test_advi1_*.bv.pt')
    if fault == 'missing':
        path.unlink()
    else:
        os.utime(path, (0, 0))

    with pytest.raises(FileNotFoundError, match='advi1'):
        oracle.go()
    assert plotted == []


def test_oracle_summaries_exist_for_the_test_partition_only(monkeypatch):
    argv = ['evaluate.py', '--data_path_test', 'test.npz', '--models', 'NUTS']
    argv += ['--oracle_summaries', '--partition', 'all']
    monkeypatch.setattr('sys.argv', argv)

    with pytest.raises(ValueError, match='test partition'):
        setup()
