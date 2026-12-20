import torch
import pytest

from metabeta.plotting.coverage import plot_coverage
from metabeta.utils.evaluation import AggregatedMetrics, dict_mean
from metabeta.utils.results import Proposal


def _make_proposal() -> Proposal:
    proposed = {
        'global': {
            'samples': torch.zeros((1, 2, 4)),
            'log_prob': torch.zeros((1, 2)),
        },
        'local': {
            'samples': torch.zeros((1, 1, 2, 2)),
            'log_prob': torch.zeros((1, 1, 2)),
        },
    }
    return Proposal(proposed, has_sigma_eps=False, d_corr=1)


def _make_aggregated(**overrides) -> AggregatedMetrics:
    defaults = dict(
        corr={},
        nrmse={},
        ece={},
        eace={},
        ranks={},
        estimates={},
    )
    defaults.update(overrides)
    return AggregatedMetrics(**defaults)


def test_dict_mean_includes_corr_rfx() -> None:
    values = {
        'ffx': torch.tensor([0.1]),
        'sigma_rfx': torch.tensor([0.2]),
        'corr_rfx': torch.tensor([0.9]),
        'rfx': torch.tensor([0.3]),
    }

    assert dict_mean(values) == pytest.approx(0.375)


@pytest.mark.xfail(
    raises=TypeError,
    strict=True,
    reason='plot_coverage reads aggregated.coverage, which the summary no longer stores (#101)',
)
def test_plot_coverage_stats_include_corr_rfx(monkeypatch) -> None:
    proposal = _make_proposal()
    summary = type('Summary', (), {})()
    summary.aggregated = _make_aggregated(
        coverage={
            0.1: {
                'ffx': torch.tensor([0.90]),
                'sigma_rfx': torch.tensor([0.80, 0.80]),
                'corr_rfx': torch.tensor([0.99]),
                'rfx': torch.tensor([0.70, 0.70]),
            }
        },
        ece={
            'ffx': torch.tensor([0.10]),
            'sigma_rfx': torch.tensor([0.20, 0.20]),
            'corr_rfx': torch.tensor([0.90]),
            'rfx': torch.tensor([0.30, 0.30]),
        },
        eace={
            'ffx': torch.tensor([0.11]),
            'sigma_rfx': torch.tensor([0.21, 0.21]),
            'corr_rfx': torch.tensor([0.91]),
            'rfx': torch.tensor([0.31, 0.31]),
        },
    )

    captured: dict[str, float] = {}

    def fake_niceify(_ax, info):
        captured.update(info['stats'])

    monkeypatch.setattr('metabeta.plotting.coverage.niceify', fake_niceify)

    plot_coverage(summary, proposal, show=False, show_corr_rfx=False)

    # mean over all 6 parameter values (ffx, sigma_rfx×2, corr_rfx, rfx×2)
    assert captured['ECE'] == pytest.approx(100 * (0.10 + 0.20 + 0.20 + 0.90 + 0.30 + 0.30) / 6)
    assert captured['EACE'] == pytest.approx(100 * (0.11 + 0.21 + 0.21 + 0.91 + 0.31 + 0.31) / 6)
