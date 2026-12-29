"""Tests for plotting/comparison.py, the grid that compares inference methods."""

import matplotlib

matplotlib.use('Agg', force=True)

import numpy as np
import pytest
import torch
from matplotlib import pyplot as plt

from metabeta.evaluation import scores
from metabeta.evaluation.point import get_point_estimates
from metabeta.plotting import plot_comparison
from metabeta.utils.evaluation import AggregatedMetrics, EvaluationSummary, PerDatasetMetrics
from metabeta.utils.results import Proposal

B, M, S = 6, 3, 50

GLOBALS = [r'$\beta_{0}$', r'$\beta_{1}$', r'$\sigma_0$', r'$\sigma_1$', r'$\sigma_\epsilon$']
RHO = [r'$\rho_{01}$']
LOCALS = [r'$\alpha_{0}$', r'$\alpha_{1}$']


def _data(d: int = 2, q: int = 2) -> dict[str, torch.Tensor]:
    """Six datasets, where the first one lacks its last group."""
    torch.manual_seed(0)
    mask_mq = torch.ones(B, M, q, dtype=torch.bool)
    mask_mq[0, -1] = False
    corr = torch.eye(q).repeat(B, 1, 1)
    corr[:, 0, 1] = corr[:, 1, 0] = 2 * torch.rand(B) - 1
    return {
        'ffx': torch.randn(B, d),
        'sigma_rfx': torch.rand(B, q),
        'sigma_eps': torch.rand(B),
        'corr_rfx': corr,
        'rfx': torch.randn(B, M, q),
        'mask_d': torch.ones(B, d, dtype=torch.bool),
        'mask_q': torch.ones(B, q, dtype=torch.bool),
        'mask_mq': mask_mq,
    }


def _summary(data: dict[str, torch.Tensor], seed: int) -> EvaluationSummary:
    torch.manual_seed(seed)
    d, q = data['ffx'].shape[-1], data['rfx'].shape[-1]
    corr = torch.eye(q).repeat(B, S, 1, 1)
    corr[..., 0, 1] = corr[..., 1, 0] = 2 * torch.rand(B, S) - 1
    proposal = Proposal(
        {
            'global': {'samples': torch.randn(B, S, d + q + 1)},
            'local': {'samples': torch.randn(B, M, S, q)},
        },
        has_sigma_eps=True,
        corr_rfx=corr,
    )
    ranks, means = scores.ranks(proposal, data), get_point_estimates(proposal, 'mean')
    return EvaluationSummary(
        per_dataset=PerDatasetMetrics(posterior_nll=torch.zeros(B)),
        aggregated=AggregatedMetrics(
            **scores.parameter_scores(ranks, means, scores.truths(data)),
            ranks=ranks,
            estimates=means,
        ),
    )


@pytest.mark.parametrize(
    ('show_corr_rfx', 'expected'), [(False, GLOBALS + LOCALS), (True, GLOBALS + RHO + LOCALS)]
)
def test_grid_of_two_methods_is_a_pdf_whose_legend_only_names_parameters(
    monkeypatch, tmp_path, show_corr_rfx, expected
):
    data = _data()
    closed = []
    monkeypatch.setattr(plt, 'close', closed.append)

    path = plot_comparison(
        [_summary(data, seed=1), _summary(data, seed=2)],
        ['MB', 'NUTS'],
        [S, S],
        data,
        np.random.default_rng(0),
        plot_dir=tmp_path,
        show_corr_rfx=show_corr_rfx,
    )

    assert path.suffix == '.pdf'
    assert path.read_bytes().startswith(b'%PDF')
    (figure,) = closed
    (legend,) = figure.legends
    assert [text.get_text() for text in legend.get_texts()] == expected
    monkeypatch.undo()
    plt.close(figure)


def test_legend_of_a_large_model_leaves_the_height_of_one_row(monkeypatch):
    """The 27 names of the largest model stand beside a single row, as in training."""
    closed = []
    monkeypatch.setattr(plt, 'close', closed.append)

    for d, q in ((2, 2), (16, 5)):
        data = _data(d, q)
        plot_comparison([_summary(data, seed=1)], ['MB'], [S], data, np.random.default_rng(0))

    small, large = closed
    (legend,) = large.legends
    assert len(legend.get_texts()) == 27
    assert large.get_figheight() == small.get_figheight()
    height = legend.get_window_extent(large.canvas.get_renderer()).height / large.dpi
    assert height < large.get_figheight()
    monkeypatch.undo()
    for figure in closed:
        plt.close(figure)
