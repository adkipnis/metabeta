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
from metabeta.utils.dataloader import subset_batch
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
    (b, d), q = data['ffx'].shape, data['rfx'].shape[-1]
    corr = torch.eye(q).repeat(b, S, 1, 1)
    corr[..., 0, 1] = corr[..., 1, 0] = 2 * torch.rand(b, S) - 1
    proposal = Proposal(
        {
            'global': {'samples': torch.randn(b, S, d + q + 1)},
            'local': {'samples': torch.randn(b, M, S, q)},
        },
        has_sigma_eps=True,
        corr_rfx=corr,
    )
    ranks, means = scores.ranks(proposal, data), get_point_estimates(proposal, 'mean')
    return EvaluationSummary(
        per_dataset=PerDatasetMetrics(posterior_nll=torch.zeros(b)),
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


def test_masks_pair_each_method_with_its_own_datasets(monkeypatch):
    data = _data()
    masks = [np.arange(B) < 4, np.arange(B) != 2]
    targets = []

    def capture(ax, estimates, truth, *args, **kwargs):
        assert estimates.shape == truth.shape
        targets.append(truth)

    monkeypatch.setattr('bayesvet.plotting.recovery_from_scores', capture)
    summaries = [_summary(subset_batch(data, mask), seed=1) for mask in masks]
    plot_comparison(summaries, ['MB', 'ADVI'], [S, S], data, np.random.default_rng(0), masks=masks)

    fixed_effects = targets[0], targets[3]  # the first of the three recovery panels per method
    for truth, mask in zip(fixed_effects, masks):
        np.testing.assert_allclose(truth, data['ffx'][mask].numpy())


@pytest.mark.parametrize('show_corr_rfx', [False, True])
def test_coverage_box_averages_over_the_plotted_classes(monkeypatch, show_corr_rfx):
    data = _data()
    summary = _summary(data, seed=1)
    ag = summary.aggregated
    for errors, value in ((ag.ece, 0.1), (ag.eace, 0.2)):
        for key in errors:
            errors[key] = torch.full_like(errors[key], value)
        errors['corr_rfx'] = torch.full_like(errors['corr_rfx'], 0.9)
    boxes = []

    def capture(*args, annotations, **kwargs):
        boxes.append(annotations)

    monkeypatch.setattr('bayesvet.plotting.coverage_from_scores', capture)
    plot_comparison(
        [summary], ['MB'], [S], data, np.random.default_rng(0), show_corr_rfx=show_corr_rfx
    )

    # 2 fixed effects, 3 scales and 2 random effects, then the one correlation
    expected = {'ECE': 0.1, 'EACE': 0.2}
    if show_corr_rfx:
        expected = {'ECE': (7 * 0.1 + 0.9) / 8, 'EACE': (7 * 0.2 + 0.9) / 8}
    assert boxes == [pytest.approx(expected)]


def test_tick_labels_of_a_wide_range_stay_apart(monkeypatch):
    """Random effects between -30 and 23, about the range of the huge Gaussian test set."""
    data = _data()
    data['rfx'] = torch.linspace(-30, 23, data['rfx'].numel()).reshape(data['rfx'].shape)
    closed = []
    monkeypatch.setattr(plt, 'close', closed.append)

    plot_comparison([_summary(data, seed=1)], ['MB'], [S], data, np.random.default_rng(0))

    (figure,) = closed
    renderer = figure.canvas.get_renderer()
    ax = next(ax for ax in figure.axes if ax.get_title() == 'Random Effects')
    figure.draw(renderer)
    low, high = ax.get_xlim()
    labels = [
        label.get_window_extent(renderer)
        for tick, label in zip(ax.get_xticks(), ax.get_xticklabels())
        if low <= tick <= high
    ]
    assert len(labels) >= 3
    gaps = [right.x0 - left.x1 for left, right in zip(labels, labels[1:])]
    assert min(gaps) > 0.2 * labels[0].height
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
