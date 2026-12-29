"""Smoke test for the plot step of training/train.py."""

import argparse

import matplotlib

matplotlib.use('Agg', force=True)

import pytest
import torch
from PIL import Image

from metabeta.evaluation import scores
from metabeta.evaluation.point import get_point_estimates
from metabeta.training import train
from metabeta.utils.evaluation import AggregatedMetrics, EvaluationSummary, PerDatasetMetrics
from metabeta.utils.results import Proposal

B, M, S = 6, 3, 40


def _batch() -> dict[str, torch.Tensor]:
    """Six Gaussian datasets with d = 2 and q = 1."""
    torch.manual_seed(0)
    return {
        'ffx': torch.randn(B, 2),
        'sigma_rfx': torch.rand(B, 1),
        'sigma_eps': torch.rand(B),
        'rfx': torch.randn(B, M, 1),
        'mask_d': torch.ones(B, 2, dtype=torch.bool),
        'mask_q': torch.ones(B, 1, dtype=torch.bool),
        'mask_mq': torch.ones(B, M, 1, dtype=torch.bool),
    }


def _summary(batch: dict[str, torch.Tensor]) -> EvaluationSummary:
    proposal = Proposal(
        {
            'global': {'samples': torch.randn(B, S, 4)},
            'local': {'samples': torch.randn(B, M, S, 1)},
        },
        has_sigma_eps=True,
    )
    ranks, means = scores.ranks(proposal, batch), get_point_estimates(proposal, 'mean')
    return EvaluationSummary(
        per_dataset=PerDatasetMetrics(posterior_nll=torch.zeros(B)),
        aggregated=AggregatedMetrics(
            **scores.parameter_scores(ranks, means, scores.truths(batch)),
            ranks=ranks,
            estimates=means,
        ),
    )


@pytest.fixture
def trainer(tmp_path) -> train.Trainer:
    """A trainer without data or a model, which the plot step does not need."""
    trainer = train.Trainer.__new__(train.Trainer)
    trainer.cfg = argparse.Namespace(wandb=True, n_samples=S, seed=0)
    trainer.model = argparse.Namespace(d_corr=0)
    trainer.plot_dir = tmp_path
    return trainer


@pytest.mark.filterwarnings('error:constrained_layout not applied')  # a label outgrew the row
def test_each_epoch_plots_one_png_and_logs_it_as_one_image(trainer, monkeypatch, tmp_path):
    logged = []
    monkeypatch.setattr(train.wandb, 'log', logged.append)
    batch = _batch()
    summary = _summary(batch)

    for epoch in (1, 2):
        trainer.current_epoch = epoch
        trainer.plot(summary, batch)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        'comparison_e1.png',
        'comparison_e2.png',
        'comparison_latest.png',
    ]
    assert Image.open(tmp_path / 'comparison_e1.png').format == 'PNG'
    assert [log['step/epoch'] for log in logged] == [1, 2]
    for log in logged:
        images = [value for value in log.values() if isinstance(value, train.wandb.Image)]
        assert len(images) == 1
