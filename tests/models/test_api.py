"""Public-`MetaBeta` tests on DataFrames: sample -> posterior_summary / rfx_summary /
plot_parameters.

Every test goes through `MetaBeta` on the tiny-Approximator joint checkpoint, never a private
helper.
"""

import copy
import dataclasses
import functools
import inspect
import logging
import os
from pathlib import Path
import re
import sys
import warnings

import matplotlib

matplotlib.use('Agg', force=True)
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest
from bayesvet import plotting
from scipy import special, stats
import torch

from metabeta.datasets.preprocessor import DataPreprocessor
from metabeta.models.api import MetaBeta
from metabeta.posthoc.metropolis import LocalMoves
from metabeta.utils.dataloader import chunk_rows, concat_batches
from test_router import _write_tiny_approximator_checkpoint, _write_two_submodel_checkpoint


@pytest.fixture(scope='module')
def api(tmp_path_factory: pytest.TempPathFactory) -> MetaBeta:
    path: Path = tmp_path_factory.mktemp('api') / 'joint.pt'
    torch.manual_seed(0)
    _write_tiny_approximator_checkpoint(
        path, max_d=4, max_q=2, likelihood_family=0, analytical_refinement='light'
    )
    return MetaBeta(path, warmup=False)


@pytest.fixture(scope='module')
def wide_api(tmp_path_factory: pytest.TempPathFactory) -> MetaBeta:
    """The tiny checkpoint with room for products beside three main effects and for random
    interaction slopes, (a*b | g)."""
    path: Path = tmp_path_factory.mktemp('wide') / 'joint.pt'
    torch.manual_seed(0)
    _write_tiny_approximator_checkpoint(
        path, max_d=8, max_q=4, likelihood_family=0, analytical_refinement='light'
    )
    return MetaBeta(path, warmup=False)


def _sleepstudy(m: int = 12, n_i: int = 10, seed: int = 0, **extra: np.ndarray) -> pd.DataFrame:
    """Reaction times over Days for m subjects, plus the columns given in `extra`."""
    rng = np.random.default_rng(seed)
    days = np.tile(np.arange(n_i, dtype=float), m)
    intercepts = np.repeat(rng.normal(0, 25, m), n_i)
    slopes = np.repeat(rng.normal(0, 6, m), n_i)
    reaction = 250 + 10 * days + intercepts + slopes * days + rng.normal(0, 25, m * n_i)
    subject = np.repeat([f's{i}' for i in range(m)], n_i)
    return pd.DataFrame({'Reaction': reaction, 'Days': days, 'Subject': subject, **extra})


def test_column_names_keep_the_dataframe_spelling(api: MetaBeta):
    rng = np.random.default_rng(1)
    treatment = np.where(rng.random(120) < 0.3, 'drug', 'ctrl')
    df = _sleepstudy(Treatment=treatment)

    result = api.sample(
        df,
        formula='Reaction ~ Days + Treatment + (1 + Days | Subject)',
        n_samples=8,
        fit_preprocessor=True,
    )

    assert result.param_names == {
        'ffx': ['Intercept', 'Days', 'Treatment_drug'],
        'sigma_rfx': ['Intercept', 'Days'],
    }
    summary = api.posterior_summary(result)
    assert '| Days ' in summary and '| Treatment_drug ' in summary
    assert 'days' not in summary and 'treatment' not in summary
    rfx = api.rfx_summary(result)
    assert '\nDays:\n' in rfx and 'days' not in rfx


def test_formula_without_fixed_terms_fits_the_intercept_only(api: MetaBeta):
    df = _sleepstudy(Noise=np.random.default_rng(1).normal(size=120))

    result = api.sample(
        df, formula='Reaction ~ 1 + (1 | Subject)', n_samples=8, fit_preprocessor=True
    )

    assert result.param_names == {'ffx': ['Intercept'], 'sigma_rfx': ['Intercept']}


def test_no_formula_uses_every_other_column_as_a_fixed_effect(api: MetaBeta):
    df = _sleepstudy(Noise=np.random.default_rng(1).normal(size=120))

    result = api.sample(
        df.rename(columns={'Reaction': 'y'}),
        group_name='Subject',
        n_samples=8,
        fit_preprocessor=True,
    )

    assert result.param_names == {'ffx': ['Intercept', 'Days', 'Noise'], 'sigma_rfx': ['Intercept']}


def test_formula_without_a_group_lets_the_preprocessor_detect_it(api: MetaBeta):
    df = _sleepstudy(m=18)  # more subjects than DataPreprocessor's max_categories

    result = api.sample(df, formula='Reaction ~ Days', n_samples=8, fit_preprocessor=True)

    assert result.param_names == {'ffx': ['Intercept', 'Days'], 'sigma_rfx': ['Intercept']}
    assert result.proposal.rfx.shape[1] == 18


def test_preprocessing_ignores_a_collinear_column_the_formula_does_not_name(
    api: MetaBeta, caplog: pytest.LogCaptureFixture
):
    df = _sleepstudy()
    days2 = 2 * df['Days'] + np.random.default_rng(1).normal(0, 0.01, len(df))
    formula = 'Reaction ~ Days + (1 + Days | Subject)'

    torch.manual_seed(0)
    reference = api.sample(df, formula=formula, n_samples=8, fit_preprocessor=True)
    torch.manual_seed(0)
    with warnings.catch_warnings(record=True) as caught, caplog.at_level(logging.INFO):
        warnings.simplefilter('always')
        result = api.sample(
            df.assign(Days2=days2), formula=formula, n_samples=8, fit_preprocessor=True
        )

    assert result.param_names == reference.param_names
    for key in ('ffx', 'sigma_rfx', 'rfx'):
        assert torch.equal(getattr(result.proposal, key), getattr(reference.proposal, key))
    messages = [str(w.message) for w in caught] + [r.getMessage() for r in caplog.records]
    assert not any('days2' in message.lower() for message in messages)


@pytest.mark.parametrize(
    ('formula', 'term'),
    [
        ('Reaction ~ Noise + (1 + Days | Subject)', 'Days'),
        ('Reaction ~ 0 + Days + (1 | Subject)', '(?i)intercept'),
        ('Reaction ~ Days + (0 + Days | Subject)', '(?i)intercept'),
        ('Reaction ~ 0 + Days', 'added because the formula has no random term'),
    ],
)
def test_random_terms_the_fixed_terms_cannot_lead_with_raise(
    api: MetaBeta, formula: str, term: str
):
    df = _sleepstudy(Noise=np.random.default_rng(1).normal(size=120))

    with pytest.raises(ValueError, match=term):
        api.sample(df, formula=formula, n_samples=8, fit_preprocessor=True)


def test_fixed_term_order_does_not_change_the_fit(api: MetaBeta):
    df = _sleepstudy(Noise=np.random.default_rng(1).normal(size=120))
    kwargs = dict(n_samples=64, fit_preprocessor=True)

    torch.manual_seed(0)
    first = api.sample(df, formula='Reaction ~ Days + Noise + (1 + Days | Subject)', **kwargs)
    torch.manual_seed(0)
    later = api.sample(df, formula='Reaction ~ Noise + Days + (1 + Days | Subject)', **kwargs)

    assert first.param_names['ffx'] == ['Intercept', 'Days', 'Noise']
    assert later.param_names['ffx'] == ['Intercept', 'Noise', 'Days']
    # both build the same batch internally, so under one seed the draws are equal after
    # permutation, not just within Monte Carlo noise
    perm = [later.param_names['ffx'].index(name) for name in first.param_names['ffx']]
    assert torch.equal(later.proposal.ffx[..., perm], first.proposal.ffx[..., :3])
    for key in ('sigma_rfx', 'rfx'):
        assert torch.equal(getattr(later.proposal, key), getattr(first.proposal, key))

    first_rows = _table_rows(api.posterior_summary(first), 'Fixed Effects:')
    later_rows = _table_rows(api.posterior_summary(later), 'Fixed Effects:')
    assert list(later_rows) == ['Intercept', 'Noise', 'Days']
    assert later_rows == first_rows


def test_prior_assigned_by_name_follows_the_term_in_both_orderings(api: MetaBeta):
    df = _sleepstudy(Noise=np.random.default_rng(1).normal(size=120))
    kwargs = dict(n_samples=64, fit_preprocessor=True, priors={'fixed': {'Days': {'tau': 0.123}}})

    torch.manual_seed(0)
    first = api.sample(df, formula='Reaction ~ Days + Noise + (1 + Days | Subject)', **kwargs)
    torch.manual_seed(0)
    later = api.sample(df, formula='Reaction ~ Noise + Days + (1 + Days | Subject)', **kwargs)

    sd_y = df['Reaction'].std(ddof=0)
    for result in (first, later):
        tau = dict(zip(result.param_names['ffx'], result.prior_params['tau_ffx'][0]))
        assert tau['Days'] == pytest.approx(0.123)
        assert tau['Noise'] == tau['Intercept'] != pytest.approx(0.123)
        summary = api.posterior_summary(result, x_scale='standardized')
        assert f'  Days ~ N(0, {0.123 * sd_y:.4g})' in summary
    perm = [later.param_names['ffx'].index(name) for name in first.param_names['ffx']]
    assert torch.equal(later.proposal.ffx[..., perm], first.proposal.ffx[..., :3])


def test_prior_array_follows_the_formula_order(api: MetaBeta):
    df = _sleepstudy(Noise=np.random.default_rng(1).normal(size=120))
    result = api.sample(
        df,
        formula='Reaction ~ Noise + Days + (1 + Days | Subject)',
        n_samples=8,
        fit_preprocessor=True,
        priors={'tau_ffx': [1.0, 10.0, 0.1]},
    )

    assert result.param_names['ffx'] == ['Intercept', 'Noise', 'Days']
    np.testing.assert_allclose(result.prior_params['tau_ffx'][0, :3], [1.0, 10.0, 0.1])
    # the model sees the random slope first: Intercept, Days, Noise
    np.testing.assert_allclose(result.batch['tau_ffx'][0, :3].cpu(), [1.0, 0.1, 10.0])


def _table_rows(summary: str, title: str) -> dict[str, list[float]]:
    """The numbers of one posterior_summary table, one row per parameter name."""
    lines = summary.splitlines()
    start = lines.index(title) + 3  # header and separator
    rows = [row.split('|')[1:-1] for row in lines[start : lines.index('', start)]]
    return {row[0].strip(): [float(cell) for cell in row[1:]] for row in rows}


def _random_slope_draws(result) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """σ_Intercept, σ_Days and their correlation per draw, on the standardized scale."""
    sigma = result.proposal.sigma_rfx[0].double().numpy()  # (S, q)
    rho = result.proposal.corr_rfx[0, :, 1, 0].double().numpy()  # (S,)
    return sigma[:, 0], sigma[:, 1], rho


def _intercept_at_days_zero(sd0, sd1, rho, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """σ_Intercept and ρ on the original scale from their standardized draws.

    b0 + b1 (x - mu) / s = (b0 - c b1) + (b1 / s) x with c = mu / s, so per draw the covariance of
    (b0', b1') follows from Var(b0 - c b1), Var(b1) / s^2 and Cov(b0 - c b1, b1 / s).
    """
    mu, s = df['Days'].mean(), df['Days'].std(ddof=0)
    c = mu / s
    sd0_orig = np.sqrt(sd0**2 - 2 * c * rho * sd0 * sd1 + c**2 * sd1**2)
    rho_orig = (rho * sd0 * sd1 - c * sd1**2) / s / (sd0_orig * sd1 / s)
    return sd0_orig, rho_orig


def test_default_summary_reports_random_effects_at_days_zero(api: MetaBeta):
    df = _sleepstudy()
    result = api.sample(
        df, formula='Reaction ~ Days + (1 + Days | Subject)', n_samples=64, fit_preprocessor=True
    )

    s = df['Days'].std(ddof=0)
    sd0, sd1, rho = _random_slope_draws(result)
    sd0_orig, rho_orig = _intercept_at_days_zero(sd0, sd1, rho, df)

    summary = api.posterior_summary(result)
    sds = _table_rows(summary, 'Standard Deviations:')
    corr = _table_rows(summary, 'Correlations:')
    assert sds['Intercept'][0] == pytest.approx(sd0_orig.mean(), abs=1e-3)
    assert sds['Days'][0] == pytest.approx(sd1.mean() / s, abs=1e-3)
    assert corr['Days'][0] == pytest.approx(rho_orig.mean(), abs=1e-3)
    assert corr['Intercept'][1] == corr['Days'][0]
    tau = result.prior_params['tau_rfx'][0, 1] * df['Reaction'].std(ddof=0) / s
    assert f'  σ_Days ~ HN({tau:.4g})' in summary


def test_default_summary_states_the_intercept_prior_at_days_zero(api: MetaBeta):
    df = _sleepstudy()
    result = api.sample(
        df,
        formula='Reaction ~ Days + (1 + Days | Subject)',
        n_samples=64,
        fit_preprocessor=True,
        priors={'fixed': {'Days': {'nu': 0.3}}},
    )

    # the intercept at Days = 0 is b0 - b1 mu / s, so independent normal priors on b0 and b1
    # give a normal prior with the variances added
    sd_y, mu, s = df['Reaction'].std(ddof=0), df['Days'].mean(), df['Days'].std(ddof=0)
    nu, tau = result.prior_params['nu_ffx'][0, :2], result.prior_params['tau_ffx'][0, :2]
    loc = df['Reaction'].mean() + sd_y * (nu[0] - nu[1] * mu / s)
    scale = sd_y * np.hypot(tau[0], tau[1] * mu / s)
    tau_sd0 = result.prior_params['tau_rfx'][0, 0] * sd_y

    summary = api.posterior_summary(result)
    lines = summary.splitlines()
    sd, contraction = (_table_rows(summary, 'Fixed Effects:')['Intercept'][i] for i in (1, -1))
    assert f'  Intercept ~ N({loc:.4g}, {scale:.4g})' in lines
    assert f'  Days ~ N({sd_y * nu[1] / s:.4g}, {sd_y * tau[1] / s:.4g})' in lines
    assert contraction == pytest.approx(1 - sd**2 / scale**2, abs=2e-3)
    # the random intercept's SD and the correlation have no closed form at Days = 0
    assert f'  σ_Intercept ~ HN({tau_sd0:.4g}) at mean Days' in lines
    assert any(
        line.startswith('  Corr ~ LKJ(') and line.endswith(') at mean Days') for line in lines
    )


def test_summary_states_where_a_prior_without_closed_form_applies(api: MetaBeta):
    df = _sleepstudy()
    result = api.sample(
        df,
        formula='Reaction ~ Days + (1 | Subject)',
        n_samples=64,
        fit_preprocessor=True,
        priors={'fixed': {'family': 'student'}},
    )

    # a sum of Student-t terms is no Student-t, so the specified prior is stated at mean Days;
    # with no random slope the random intercept's SD is the same at every Days
    sd_y = df['Reaction'].std(ddof=0)
    nu, tau = result.prior_params['nu_ffx'][0, 0], result.prior_params['tau_ffx'][0, 0]
    loc = df['Reaction'].mean() + sd_y * nu
    tau_sd0 = result.prior_params['tau_rfx'][0, 0] * sd_y

    lines = api.posterior_summary(result).splitlines()
    assert f'  Intercept ~ t₅({loc:.4g}, {sd_y * tau:.4g}) at mean Days' in lines
    assert f'  σ_Intercept ~ HN({tau_sd0:.4g})' in lines


def test_standardized_summary_states_the_priors_in_reaction_units(api: MetaBeta):
    df = _sleepstudy()
    result = api.sample(
        df, formula='Reaction ~ Days + (1 + Days | Subject)', n_samples=64, fit_preprocessor=True
    )

    # the standardized summary prints the draws in Reaction units, per SD of Days for a slope,
    # and the intercept as the deviation from mean Reaction at mean Days
    sd_y, pp = df['Reaction'].std(ddof=0), result.prior_params
    lines = api.posterior_summary(result, x_scale='standardized').splitlines()
    assert f'  Intercept ~ N(0, {sd_y * pp["tau_ffx"][0, 0]:.4g})' in lines
    assert f'  Days ~ N(0, {sd_y * pp["tau_ffx"][0, 1]:.4g})' in lines
    assert f'  σ_Intercept ~ HN({sd_y * pp["tau_rfx"][0, 0]:.4g})' in lines
    tau_eps = sd_y * np.asarray(pp['tau_eps']).ravel()[0]
    assert any(l.startswith('  σ_Residual ~ ') and l.endswith(f'({tau_eps:.4g})') for l in lines)


def test_random_intercept_sd_does_not_depend_on_the_predictor_scale(api: MetaBeta):
    result = api.sample(
        _sleepstudy(),
        formula='Reaction ~ Days + (1 | Subject)',
        n_samples=64,
        fit_preprocessor=True,
    )

    original = _table_rows(api.posterior_summary(result), 'Standard Deviations:')
    standardized = _table_rows(
        api.posterior_summary(result, x_scale='standardized'), 'Standard Deviations:'
    )
    assert list(original) == ['Intercept', 'Residual']
    assert original == standardized


def _rfx_rows(rfx_summary: str, name: str) -> tuple[dict[str, list[float]], float]:
    """One component's table of an rfx_summary, one row per group, and its SD ratio."""
    lines = rfx_summary.splitlines()
    start = lines.index(f'{name}:') + 3  # header and separator
    end = next(i for i in range(start, len(lines)) if lines[i].startswith('SD ratio = '))
    rows = [row.split('|')[1:-1] for row in lines[start:end]]
    ratio = float(lines[end].removeprefix('SD ratio = '))
    return {row[0].strip(): [float(cell) for cell in row[1:]] for row in rows}, ratio


def test_standardized_summaries_print_the_standardized_draws(api: MetaBeta):
    result = api.sample(
        _sleepstudy(),
        formula='Reaction ~ Days + (1 + Days | Subject)',
        n_samples=64,
        fit_preprocessor=True,
    )
    sd0, sd1, rho = _random_slope_draws(result)
    rfx = result.proposal.rfx[0].double().numpy()  # (m, S, q)

    summary = api.posterior_summary(result, x_scale='standardized')
    sds = _table_rows(summary, 'Standard Deviations:')
    assert sds['Intercept'][0] == pytest.approx(sd0.mean(), abs=1e-3)
    assert sds['Days'][0] == pytest.approx(sd1.mean(), abs=1e-3)
    assert _table_rows(summary, 'Correlations:')['Days'][0] == pytest.approx(rho.mean(), abs=1e-3)

    rfx_summary = api.rfx_summary(result, x_scale='standardized')
    for k, (name, sd) in enumerate([('Intercept', sd0), ('Days', sd1)]):
        rows, ratio = _rfx_rows(rfx_summary, name)
        means = rfx[:, :, k].mean(axis=1)  # (m,)
        assert [row[1] for row in rows.values()] == pytest.approx(means, abs=1e-3)
        assert ratio == pytest.approx(means.std(ddof=1) / sd.mean(), abs=0.01)


def test_default_rfx_summary_reports_group_effects_at_days_zero(api: MetaBeta):
    df = _sleepstudy()
    result = api.sample(
        df, formula='Reaction ~ Days + (1 + Days | Subject)', n_samples=64, fit_preprocessor=True
    )
    mu, s = df['Days'].mean(), df['Days'].std(ddof=0)
    rfx = result.proposal.rfx[0].double().numpy()  # (m, S, q)
    b0 = rfx[..., 0] - mu / s * rfx[..., 1]  # (m, S), the group's deviation at Days = 0
    b1 = rfx[..., 1] / s  # (m, S), per day
    sd_rows = _table_rows(api.posterior_summary(result), 'Standard Deviations:')

    rfx_summary = api.rfx_summary(result)
    for name, b in [('Intercept', b0), ('Days', b1)]:
        rows, ratio = _rfx_rows(rfx_summary, name)
        means = b.mean(axis=1)  # (m,)
        assert [row[1] for row in rows.values()] == pytest.approx(means, abs=1e-3)
        assert [row[2] for row in rows.values()] == pytest.approx(b.std(axis=1, ddof=1), abs=1e-3)
        assert ratio == pytest.approx(means.std(ddof=1) / sd_rows[name][0], abs=0.01)


def test_integer_group_ids_label_their_own_rows(api: MetaBeta):
    df = _sleepstudy()
    df['Subject'] = np.repeat(np.arange(12), 10)  # ids 0-11; as strings '10' sorts before '2'
    df.loc[df['Subject'] == 10, 'Reaction'] += 300

    result = api.sample(
        df, formula='Reaction ~ Days + (1 | Subject)', n_samples=64, fit_preprocessor=True
    )

    rows, _ = _rfx_rows(api.rfx_summary(result), 'Intercept')
    assert list(rows) == [str(i) for i in range(12)]
    assert max(rows, key=lambda group: rows[group][1]) == '10'


def test_a_group_without_responses_takes_no_label(api: MetaBeta):
    df = _sleepstudy()
    df['Subject'] = np.repeat(np.arange(12), 10)
    df.loc[df['Subject'] == 3, 'Reaction'] = np.nan  # the preprocessor drops these rows
    df.loc[df['Subject'] == 10, 'Reaction'] += 300

    result = api.sample(
        df, formula='Reaction ~ Days + (1 | Subject)', n_samples=64, fit_preprocessor=True
    )

    labels = [str(i) for i in range(12) if i != 3]
    rows, _ = _rfx_rows(api.rfx_summary(result), 'Intercept')
    assert list(rows) == labels
    assert max(rows, key=lambda group: rows[group][1]) == '10'
    assert api.group_draws(result).columns.get_level_values('group').unique().tolist() == labels


@pytest.fixture
def plotted(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[tuple]]:
    """The arguments after the Axes that each BayesVet plot receives, call by call."""
    calls = {
        name: []
        for name in ('posterior_density', 'posterior_pairs', 'marginal', 'predictive_density')
    }

    def record(name: str, plot):
        def call(axes, *args, **kwargs):
            calls[name].append(args)
            plot(axes, *args, **kwargs)

        return call

    for name in calls:
        monkeypatch.setattr(plotting, name, record(name, getattr(plotting, name)))
    yield calls
    plt.close('all')


def _titles(figure) -> list[str]:
    """The cells' titles on a drawn figure (matplotlib parses mathtext on drawing)."""
    figure.canvas.draw()
    return [ax.get_title() for ax in figure.axes]


def test_parameter_plots_show_the_posterior_draws(api: MetaBeta, plotted):
    drug = np.where(np.random.default_rng(1).random(120) < 0.4, 'yes', 'no')
    result = api.sample(
        _sleepstudy(Drug=drug),
        formula='Reaction ~ Drug + (Drug | Subject)',
        priors={'wide': None, 'narrow': {'fixed': {'Drug': {'tau': 0.5}}}},
        n_samples=64,
        fit_preprocessor=True,
    )

    densities = api.plot_parameters(result, prior_id='narrow')
    pairs = api.plot_parameters(result, prior_id='narrow', pairs=True)

    draws = api.posterior_draws(result, prior_id='narrow').to_numpy()
    np.testing.assert_array_equal(plotted['posterior_density'][0][0], draws)
    np.testing.assert_array_equal(plotted['posterior_pairs'][0][0], draws)
    assert isinstance(densities, Figure) and isinstance(pairs, Figure)
    titles = _titles(densities)
    assert len(titles) == 6
    pairs.canvas.draw()
    assert [ax.get_ylabel() for ax in pairs.axes[:36:6]] == titles  # the first of each row
    assert (pairs.get_size_inches() * pairs.dpi).max() < 1500  # moderate in a notebook


def test_parameter_plot_labels_render_the_summary_names(wide_api: MetaBeta):
    df = _interaction_study().rename(columns={'Dose': 'Dose$'})
    df['Drug'] = np.where(df['Drug'] == 1, r'5\day {$}', 'none')
    result = wide_api.sample(
        df,
        formula='Reaction ~ Dose$ + Days*Drug + (Days*Drug | Subject)',
        n_samples=64,
        fit_preprocessor=True,
    )

    titles = _titles(wide_api.plot_parameters(result, with_prior=False))

    drug = r'\text{Drug}_{\text{5\\day \{\$\}}}'
    assert titles == [
        'Intercept',
        r'Dose\$',
        'Days',
        f'${drug}$',
        rf'$\text{{Days}}\text{{:}}{drug}$',
        r'$\sigma_{\text{Intercept}}$',
        r'$\sigma_{\text{Days}}$',
        rf'$\sigma_{{{drug}}}$',
        rf'$\sigma_{{\text{{Days}}\text{{:}}{drug}}}$',
        r'$\sigma_{\text{Residual}}$',
        'Corr(Intercept, Days)',
        rf'$\text{{Corr(}}\text{{Intercept}}\text{{, }}{drug}\text{{)}}$',
        rf'$\text{{Corr(}}\text{{Intercept}}\text{{, }}\text{{Days}}\text{{:}}{drug}\text{{)}}$',
        rf'$\text{{Corr(}}\text{{Days}}\text{{, }}{drug}\text{{)}}$',
        rf'$\text{{Corr(}}\text{{Days}}\text{{, }}\text{{Days}}\text{{:}}{drug}\text{{)}}$',
        rf'$\text{{Corr(}}{drug}\text{{, }}\text{{Days}}\text{{:}}{drug}\text{{)}}$',
    ]


def _assert_follows(draws: np.ndarray, cdf, name: str) -> None:
    """The draws' quantiles sit at their levels under `cdf`, a function or draws of the same
    distribution."""
    levels = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    quantiles = np.quantile(draws, levels)
    if isinstance(cdf, np.ndarray):
        found = np.searchsorted(np.sort(cdf), quantiles) / len(cdf)
    else:
        found = cdf(quantiles)
    np.testing.assert_allclose(found, levels, atol=0.015, err_msg=name)


@pytest.mark.parametrize('fixed', ['normal', 'student'])
@pytest.mark.parametrize('sd', ['halfnormal', 'halfstudent', 'exponential'])
def test_parameter_plot_draws_each_prior_family_at_days_zero(
    api: MetaBeta, plotted, fixed: str, sd: str
):
    df = _sleepstudy()
    result = api.sample(
        df,
        formula='Reaction ~ Days + (1 + Days | Subject)',
        priors={
            'fixed': {'family': fixed, 'Days': {'nu': 0.3, 'tau': 0.5}},
            'random_sd': {'family': sd, 'Days': {'tau': 0.7}},
            'sigma_eps': {'family': sd, 'tau': 0.4},
        },
        n_samples=64,
        fit_preprocessor=True,
    )
    sd_y, mu, s = df['Reaction'].std(ddof=0), df['Days'].mean(), df['Days'].std(ddof=0)

    api.plot_parameters(result)

    prior = dict(zip(api.posterior_draws(result), plotted['posterior_density'][0][1].T))
    assert {len(draws) for draws in prior.values()} == {20_000}
    # a slope, its SD and σ_Residual keep their family, rescaled
    family = stats.norm() if fixed == 'normal' else stats.t(5)
    sd_cdf = {
        'halfnormal': stats.halfnorm.cdf,
        'halfstudent': lambda x: 2 * stats.t(5).cdf(x) - 1,
        'exponential': stats.expon.cdf,
    }[sd]
    _assert_follows(prior['Days'], lambda x: family.cdf((x * s / sd_y - 0.3) / 0.5), 'Days')
    _assert_follows(prior['σ_Days'], lambda x: sd_cdf(x * s / sd_y / 0.7), 'σ_Days')
    _assert_follows(prior['σ_Residual'], lambda x: sd_cdf(x / sd_y / 0.4), 'σ_Residual')
    # the rest have no closed form for every family: push the priors to Days = 0 by hand, with
    # an LKJ(eta) correlation of 2 Beta(eta, eta) - 1 for q = 2
    rng = np.random.default_rng(1)
    n = 200_000
    pp = {key: value[0] for key, value in result.prior_params.items()}
    b0, b1 = pp['nu_ffx'][:2, None] + pp['tau_ffx'][:2, None] * family.rvs((2, n), rng)
    sd_draws = {
        'halfnormal': lambda: np.abs(rng.normal(size=(2, n))),
        'halfstudent': lambda: np.abs(rng.standard_t(5, size=(2, n))),
        'exponential': lambda: rng.exponential(size=(2, n)),
    }[sd]()
    sd0, sd1 = sd_y * pp['tau_rfx'][:2, None] * sd_draws
    rho = 2 * rng.beta(pp['eta_rfx'], pp['eta_rfx'], n) - 1
    sd0_orig, rho_orig = _intercept_at_days_zero(sd0, sd1, rho, df)
    intercept = df['Reaction'].mean() + sd_y * (b0 - b1 * mu / s)
    _assert_follows(prior['Intercept'], intercept, 'Intercept')
    _assert_follows(prior['σ_Intercept'], sd0_orig, 'σ_Intercept')
    _assert_follows(prior['Corr(Intercept, Days)'], rho_orig, 'Corr(Intercept, Days)')


def test_correlation_prior_takes_the_number_of_random_effects(wide_api: MetaBeta, plotted):
    result = wide_api.sample(
        _interaction_study(),
        formula='Reaction ~ Days + Dose + (Days + Dose | Subject)',
        priors={'corr_rfx': {'eta': 1.0}},
        n_samples=64,
        fit_preprocessor=True,
    )

    wide_api.plot_parameters(result)

    # one correlation of q = 3 effects under LKJ(1) is 2 Beta(1.5, 1.5) - 1, although the model
    # pads to q = 4; that of two slopes stays so in the data's units
    names = list(wide_api.posterior_draws(result))
    draws = plotted['posterior_density'][0][1][:, names.index('Corr(Days, Dose)')]
    _assert_follows(draws, lambda x: stats.beta(1.5, 1.5).cdf((x + 1) / 2), 'Corr(Days, Dose)')


def _warnings_of(call) -> tuple[object, list[warnings.WarningMessage]]:
    """The result of `call()` and every warning it emits."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = call()
    return result, caught


def _listed_rows(message: str) -> list[str]:
    """The labels a safeguard warning lists under its opening line, one per line."""
    lines = message.split('\n')[1:]
    rows = lines[: next(i for i, line in enumerate(lines) if not line.startswith('  '))]
    return [row.strip().rsplit(': ', 1)[0] for row in rows]


_NUTS_REMEDY = 'Remedy: check against NUTS, MetaBeta.nuts(result).'


@pytest.mark.parametrize(
    ('kwargs', 'lead', 'remedy'),
    [
        ({}, 'Low IMH acceptance', '\n  2. NUTS: MetaBeta.nuts(result)'),
        ({}, 'Low effective sample size', '\n  3. NUTS: MetaBeta.nuts(result)'),
        (dict(refine='is'), 'PSIS check failed', '\n  2. NUTS: MetaBeta.nuts(result)'),
        (dict(map_z_threshold=0.0), 'MAP check failed', _NUTS_REMEDY),
        (
            dict(evidence=True),
            'Evidence check failed',
            'Treat those values with caution and consider bridge sampling on exact MCMC '
            '(e.g. NUTS) draws instead.',
        ),
    ],
    ids=['acceptance', 'ess', 'psis', 'map', 'evidence'],
)
def test_safeguard_warnings_end_with_the_nuts_call(api: MetaBeta, kwargs, lead: str, remedy: str):
    _, caught = _warnings_of(
        lambda: api.sample(_sleepstudy(), formula=_FORMULA, n_samples=64, seed=0, **kwargs)
    )

    (warning,) = [w for w in caught if str(w.message).startswith(lead)]
    assert str(warning.message).endswith(remedy)


def test_low_ess_warning_suggests_more_draws_and_points_at_the_call(api: MetaBeta):
    _, caught = _warnings_of(
        lambda: api.sample(
            _sleepstudy(),
            formula='Reaction ~ Days + (1 + Days | Subject)',
            n_samples=64,
            fit_preprocessor=True,
        )
    )

    (ess,) = [w for w in caught if 'effective sample size' in str(w.message)]
    assert 'n_samples' in str(ess.message)
    assert '\n  1. ' in str(ess.message)  # the remedies, one per numbered line
    assert 'random_walk=True' in str(ess.message)
    assert 'do not fix' not in str(ess.message)
    assert ess.filename == __file__


def test_low_ess_warning_names_the_gate_that_left_a_dataset_unmoved(api: MetaBeta):
    gated = LocalMoves(gate_ess=1)  # below every min ESS, so no dataset moves
    result, caught = _warnings_of(
        lambda: api.sample(
            _sleepstudy(),
            formula='Reaction ~ Days + (1 + Days | Subject)',
            n_samples=64,
            fit_preprocessor=True,
            random_walk=gated,
        )
    )

    assert not result.safeguards['random_walk_ran'][0]
    (ess,) = [w for w in caught if 'effective sample size' in str(w.message)]
    assert 'gate_ess' in str(ess.message)
    assert 'random_walk=True' not in str(ess.message)


def test_random_walk_rows_still_warn_with_a_nuts_check(api: MetaBeta):
    df = _sleepstudy()
    kwargs = dict(
        formula='Reaction ~ Days + (1 + Days | Subject)', n_samples=64, fit_preprocessor=True
    )
    # load the routed model first: its initialization draws from the seeded stream
    api.model(api.route(df, formula=kwargs['formula'])[0])
    torch.manual_seed(0)
    reference = api.sample(df, **kwargs)
    torch.manual_seed(0)
    result, caught = _warnings_of(lambda: api.sample(df, random_walk=True, **kwargs))

    safeguards = result.safeguards
    assert safeguards['random_walk_ran'][0]
    chain = [w for w in caught if 'ESS' in str(w.message) or 'acceptance' in str(w.message)]
    (line,) = chain
    assert 'Random-walk moves ran' in str(line.message)
    assert str(line.message).endswith(_NUTS_REMEDY)
    assert 'random_walk=True' not in str(line.message)
    assert line.filename == __file__
    assert _footer(api.posterior_summary(result))['min ESS'].endswith('(random-walk moves ran)')
    for key in ('accept_rate', 'accept_flag', 'suggested_n_samples', 'ess', 'ess_min', 'ess_flag'):
        np.testing.assert_array_equal(safeguards[key], reference.safeguards[key], err_msg=key)


def _imh_safeguards(accept: list[float], ess_min: list[float], ran: list[bool]) -> dict:
    accept_rate, ess = np.array(accept), np.array(ess_min)
    inside = np.full(len(accept), '')  # every row in the trained size and prior range
    return {
        'prior_flag': inside != '',
        'prior_outside': inside,
        'size_flag': inside != '',
        'size_outside': inside,
        'refine_method': 'imhMarginal',
        'accept_rate': accept_rate,
        'accept_threshold': 0.1,
        'accept_flag': accept_rate < 0.1,
        'suggested_n_samples': np.full(len(accept), 4000),
        'ess_min': ess,
        'ess_threshold': 150,
        'ess_flag': ess < 150,
        'random_walk_ran': np.array(ran),
    }


def test_random_walk_mode_flags_the_rows_the_default_mode_flags():
    # rows: ESS in [10, 150), ESS below 10, low acceptance, low acceptance unmoved, neither
    accept, ess_min = [0.4, 0.4, 0.05, 0.05, 0.4], [50, 5, 50, 500, 500]
    labels = ['ess', 'very low ess', 'low acceptance', 'unmoved', 'fine']

    def warned(ran: list[bool]) -> dict[str, str]:
        _, caught = _warnings_of(
            lambda: MetaBeta._warn_safeguards(_imh_safeguards(accept, ess_min, ran), None, labels)
        )
        return {str(w.message).split(' for ')[0]: str(w.message) for w in caught}

    default = warned([False] * 5)
    assert set(default) == {'Low IMH acceptance', 'Low effective sample size (ESS)'}
    assert _listed_rows(default['Low IMH acceptance']) == ['low acceptance', 'unmoved']
    ess = default['Low effective sample size (ESS)']
    assert _listed_rows(ess) == ['ess', 'very low ess', 'low acceptance']
    assert 'may not suffice below min ESS 10' in ess

    moves = warned([True, True, True, False, False])
    assert set(moves) == {'Random-walk moves ran after a weak IMH', 'Low IMH acceptance'}
    message = moves['Random-walk moves ran after a weak IMH']
    assert _listed_rows(message) == ['ess', 'very low ess', 'low acceptance']
    assert 'least of all below min ESS 10' in message
    assert message.endswith(_NUTS_REMEDY) and 'random_walk=True' not in message
    assert _listed_rows(moves['Low IMH acceptance']) == ['unmoved']


def test_default_priors_stay_quiet_and_out_of_range_priors_warn(api: MetaBeta):
    df = _sleepstudy()
    kwargs = dict(
        formula='Reaction ~ Days + (1 + Days | Subject)', n_samples=8, fit_preprocessor=True
    )
    default, caught = _warnings_of(lambda: api.sample(df, **kwargs))
    assert not default.safeguards['prior_flag'][0]
    assert default.validation[0]['prior_outside'] == ''
    assert not [w for w in caught if 'trained on' in str(w.message)]

    wide, caught = _warnings_of(lambda: api.sample(df, priors={'tau_ffx': [1.0, 100.0]}, **kwargs))
    assert wide.safeguards['prior_flag'][0]
    assert wide.validation[0]['prior_outside'] == 'tau_ffx 100 outside [0.0015, 44.35]'
    (prior,) = [w for w in caught if 'trained on' in str(w.message)]
    assert 'tau_ffx 100 outside [0.0015, 44.35]' in str(prior.message)
    assert str(prior.message).endswith(_NUTS_REMEDY[:-1] + ', or a prior inside it.')
    assert prior.filename == __file__


@pytest.fixture(scope='module')
def poisson_api(tmp_path_factory: pytest.TempPathFactory) -> MetaBeta:
    path: Path = tmp_path_factory.mktemp('api-poisson') / 'joint.pt'
    torch.manual_seed(0)
    _write_tiny_approximator_checkpoint(
        path, max_d=4, max_q=2, likelihood_family=2, analytical_refinement='light'
    )
    return MetaBeta(path, warmup=False)


_COUNT_FORMULA = 'Count ~ Days + (1 | Subject)'


def _counts(mean: float) -> pd.DataFrame:
    return _sleepstudy().assign(Count=np.random.default_rng(0).poisson(mean, 120))


def _poisson_prior(api: MetaBeta, df: pd.DataFrame, **kwargs) -> np.ndarray:
    """The prior means of the intercept and the Days slope."""
    dataset = api.prepare_data(
        df, formula=_COUNT_FORMULA, likelihood_family='poisson', stage='dataset', **kwargs
    )
    return dataset['nu_ffx']


def test_default_poisson_intercept_is_centered_at_the_log_mean_count(api: MetaBeta):
    df = _counts(20.0)
    log_mean = np.log(df['Count'].mean())

    np.testing.assert_allclose(_poisson_prior(api, df), [log_mean, 0.0])
    slope_set = {'fixed': {'Days': {'mu': 0.5}}}
    np.testing.assert_allclose(_poisson_prior(api, df, priors=slope_set), [log_mean, 0.5])


@pytest.mark.parametrize(('mean', 'bound'), [(1e5, 3.71), (0.001, -3.71)])
def test_default_poisson_intercept_stays_in_the_trained_range(
    poisson_api: MetaBeta, mean: float, bound: float
):
    result = poisson_api.sample(
        _counts(mean), formula=_COUNT_FORMULA, likelihood_family='poisson', n_samples=8
    )

    assert result.prior_params['nu_ffx'][0, 0] == pytest.approx(bound)
    assert not result.safeguards['prior_flag'][0]


def test_a_set_poisson_intercept_mean_is_kept(api: MetaBeta):
    df = _counts(20.0)

    intercept_set = {'fixed': {'Intercept': {'mu': 0.0}}}
    np.testing.assert_allclose(_poisson_prior(api, df, priors=intercept_set), [0.0, 0.0])
    np.testing.assert_allclose(_poisson_prior(api, df, priors={'nu_ffx': [1.0, 0.2]}), [1.0, 0.2])


def test_poisson_counts_without_a_zero_stay_counts(api: MetaBeta):
    df = _sleepstudy().assign(Count=np.random.default_rng(0).poisson(20, 120))
    assert df['Count'].min() > 0

    dataset = api.prepare_data(
        df, formula=_COUNT_FORMULA, likelihood_family='poisson', stage='dataset'
    )

    np.testing.assert_array_equal(np.sort(dataset['y']), np.sort(df['Count']))


def test_a_poisson_fit_refuses_a_response_that_is_not_counts(api: MetaBeta):
    df = _sleepstudy().assign(Count=np.random.default_rng(0).poisson(20, 120) + 0.5)
    with pytest.raises(ValueError, match='count'):
        api.prepare_data(df, formula=_COUNT_FORMULA, likelihood_family='poisson')

    rng = np.random.default_rng(0)
    preprocessed = _preprocessed(rng.normal(size=(120, 2)), rng.normal(size=120))
    with pytest.raises(ValueError, match='count'):
        api.prepare_data(preprocessed, likelihood_family='poisson')


def test_data_larger_than_the_training_data_is_fitted_and_warns(api: MetaBeta):
    kwargs = dict(
        formula='Reaction ~ Days + (1 + Days | Subject)', n_samples=8, fit_preprocessor=True
    )
    large, caught = _warnings_of(lambda: api.sample(_sleepstudy(m=210, n_i=5), **kwargs))
    assert large.safeguards['size_flag'][0]
    assert large.validation[0]['size_outside'] == 'm=210 > max_m=200'
    (size,) = [w for w in caught if 'larger than the network' in str(w.message)]
    assert 'm=210 > max_m=200' in str(size.message)
    assert str(size.message).endswith(_NUTS_REMEDY)
    assert size.filename == __file__

    small, caught = _warnings_of(lambda: api.sample(_sleepstudy(), **kwargs))
    assert not small.safeguards['size_flag'][0]
    assert not [w for w in caught if 'larger than the network' in str(w.message)]


@pytest.mark.parametrize('call', ['route', 'forward', 'log_prob'])
def test_routed_calls_flag_data_larger_than_the_training_data(api: MetaBeta, call: str):
    large = _sleepstudy(m=210, n_i=5)

    result, caught = _warnings_of(lambda: getattr(api, call)(large, formula=_FORMULA))

    (size,) = [w for w in caught if 'larger than the network' in str(w.message)]
    assert 'm=210 > max_m=200' in str(size.message)
    assert size.filename == __file__
    if call != 'route':
        assert result.safeguards['size_flag'][0]


@pytest.mark.parametrize(
    ('formula', 'syntax'),
    [
        ('Reaction ~ Days + (1 | Subject/Site)', '(1 | Subject/Site)'),
        ('Reaction ~ Days:Noise:Dose + (1 | Subject)', 'Days:Noise:Dose'),
        ('Reaction ~ Days*Noise*Dose + (1 | Subject)', 'Days*Noise*Dose'),
        ('Reaction ~ Days + Days:Days + (1 | Subject)', 'Days:Days'),
        ('Reaction ~ log(Days) + (1 | Subject)', 'log(Days)'),
        ('Reaction ~ factor(Days) + (1 | Subject)', 'factor(Days)'),
        ('Reaction ~ C(Days) + (1 | Subject)', 'C(Days)'),
    ],
)
def test_unsupported_formula_syntax_is_named(api: MetaBeta, formula: str, syntax: str):
    df = _sleepstudy(Noise=np.random.default_rng(1).normal(size=120))

    with pytest.raises(NotImplementedError, match=re.escape(syntax)):
        api.sample(df, formula=formula, n_samples=8, fit_preprocessor=True)


def test_double_bar_fits_random_effects_uncorrelated_at_the_predictors_means(api: MetaBeta):
    df = _sleepstudy()
    kwargs = dict(n_samples=64, fit_preprocessor=True, seed=0)

    double = api.sample(df, formula='Reaction ~ Days + (1 + Days || Subject)', **kwargs)
    single = api.sample(
        df,
        formula='Reaction ~ Days + (1 + Days | Subject)',
        priors={'corr_rfx': {'eta': 0}},
        **kwargs,
    )

    assert double.prior_params['eta_rfx'][0] == 0
    for key in ('ffx', 'sigma_rfx', 'rfx'):
        assert torch.equal(getattr(double.proposal, key), getattr(single.proposal, key))
    with pytest.raises(ValueError, match=r'\|\|'):
        api.sample(
            df,
            formula='Reaction ~ Days + (1 + Days || Subject)',
            priors={'corr_rfx': {'eta': 1.0}},
            n_samples=8,
            fit_preprocessor=True,
        )


@pytest.mark.parametrize('x_scale', ['original', 'standardized'])
@pytest.mark.parametrize(('slope', 'name'), [('Days', 'Days'), ('Drug', 'Drug_yes')])
def test_uncorrelated_random_effects_report_no_correlation(
    api: MetaBeta, slope: str, name: str, x_scale: str
):
    drug = np.where(np.random.default_rng(1).random(120) < 0.4, 'yes', 'no')
    result = api.sample(
        _sleepstudy(Drug=drug),
        formula=f'Reaction ~ {slope} + ({slope} || Subject)',
        n_samples=64,
        fit_preprocessor=True,
    )

    draws = api.posterior_draws(result, x_scale=x_scale)
    assert list(draws) == ['Intercept', name, 'σ_Intercept', f'σ_{name}', 'σ_Residual']
    assert 'Corr' not in api.posterior_summary(result, x_scale=x_scale)
    titles = _titles(api.plot_parameters(result))
    assert len(titles) == 5 and not any('Corr' in title for title in titles)
    plt.close('all')


@pytest.mark.parametrize('partner', ['a_b', 'c'])
def test_named_column_the_correlation_filter_drops_raises(api: MetaBeta, partner: str):
    df = _sleepstudy().rename(columns={'Days': 'a'})
    df[partner] = 2 * df['a'] + np.random.default_rng(1).normal(0, 0.01, len(df))

    with pytest.raises(ValueError, match=r"(?s)'a'.*collinear"):
        api.sample(
            df,
            formula=f'Reaction ~ a + {partner} + (1 | Subject)',
            n_samples=8,
            fit_preprocessor=True,
        )


def test_too_few_groups_raise_one_concise_error(api: MetaBeta):
    df = _sleepstudy(m=3)

    with warnings.catch_warnings(record=True) as caught, pytest.raises(ValueError) as error:
        warnings.simplefilter('always')
        api.sample(
            df, formula='Reaction ~ Days + (1 | Subject)', n_samples=8, fit_preprocessor=True
        )

    assert '3 groups (supported: 5 to 200)' in str(error.value)
    assert 'tiny' not in str(error.value)  # no failure list per submodel
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_binary_outcome_on_the_normal_checkpoint_suggests_bernoulli(api: MetaBeta):
    df = _sleepstudy()
    df['Reaction'] = (df['Reaction'] > df['Reaction'].median()).astype(int)
    kwargs = dict(formula='Reaction ~ Days + (1 | Subject)', n_samples=8, fit_preprocessor=True)

    with pytest.raises(ValueError, match="'bernoulli'"):
        api.sample(df, **kwargs)
    _, caught = _warnings_of(lambda: api.sample(df, likelihood_family='normal', **kwargs))
    (hint,) = [w for w in caught if "'bernoulli'" in str(w.message)]
    assert hint.filename == __file__


def _footer(summary: str) -> dict[str, str]:
    """The fields of a posterior_summary footer, by label."""
    fields = summary.splitlines()[-1].split('   ')
    return dict(field.split(' = ', 1) for field in fields)


def test_imh_footer_reports_safeguards_then_fit_metrics(api: MetaBeta):
    df = _sleepstudy()
    kwargs = dict(formula='Reaction ~ Days + (1 | Subject)', n_samples=64, fit_preprocessor=True)
    refined = api.sample(df, **kwargs)
    with_loo = api.sample(df, loo=True, **kwargs)
    raw = api.sample(df, refine=False, **kwargs)

    footer = _footer(api.posterior_summary(refined))
    safeguards = refined.safeguards
    assert footer['acceptance'] == f"{safeguards['accept_rate'][0]:.2f}"
    assert footer['min ESS'] == f"{safeguards['ess_min'][0]:.0f}"
    assert footer['PSIS k̂'].startswith(f"{safeguards['psis_k'][0]:.3f}")
    safeguards_then_fit = ['draws', 'acceptance', 'min ESS', 'PSIS k̂', 'MAP z', 'R²']
    assert list(footer) == safeguards_then_fit
    loo_footer = _footer(api.posterior_summary(with_loo))
    assert list(loo_footer) == safeguards_then_fit + ['LOO-NLL', 'LOO k̂ > 0.7']
    assert list(_footer(api.posterior_summary(raw))) == ['draws', 'MAP z', 'R²']


def test_a_fit_with_an_infinite_draw_leaves_the_other_fits(
    api: MetaBeta, monkeypatch: pytest.MonkeyPatch
):
    """Two priors make one batch of two rows, whose second row holds an infinite draw."""
    run = MetaBeta._run_routed

    def fail(self, *args, **kwargs):
        proposal, stats = run(self, *args, **kwargs)
        proposal.samples_g[1, 0, 0] = float('inf')
        return proposal, stats

    monkeypatch.setattr(MetaBeta, '_run_routed', fail)
    priors = {'default': None, 'narrow': {'fixed': {'Days': {'tau': 0.5}}}}

    result = api.sample(
        _sleepstudy(),
        formula='Reaction ~ Days + (1 | Subject)',
        priors=priors,
        n_samples=64,
        fit_preprocessor=True,
        refine=False,
    )

    assert torch.isnan(result.diagnostics['fit_vals']).tolist() == [False, True]


def test_plot_ppd_shows_the_posterior_predictive_of_each_prior(api: MetaBeta, plotted):
    result = api.sample(
        _sleepstudy(),
        formula='Reaction ~ Days + (1 | Subject)',
        priors={'wide_1': None, 'narrow': {'fixed': {'Days': {'tau': 0.5}}}},
        n_samples=128,
        fit_preprocessor=True,
    )

    both = api.plot_ppd(result, seed=0)
    one = api.plot_ppd(result, ['narrow'], seed=0)

    cells = plotted['predictive_density']
    draws = np.linspace(0, 127, 64, dtype=int)  # 64 of the 128, evenly spaced
    for cell, prior in zip(cells, ['wide_1', 'narrow', 'narrow'], strict=True):
        y, y_rep = api.posterior_predictive(result, prior_id=prior, seed=0)
        np.testing.assert_array_equal(cell[0], y_rep[:, draws].T)
        np.testing.assert_array_equal(cell[1], y)
    assert _titles(both) == ['wide_1', 'narrow']
    assert _titles(one) == ['narrow']
    assert (both.get_size_inches() * both.dpi).max() < 1000  # moderate in a notebook


def test_plot_ppd_of_one_prior_needs_no_title(api: MetaBeta):
    result = api.sample(_sleepstudy(), formula=_FORMULA, n_samples=8, fit_preprocessor=True)

    figure = api.plot_ppd(result)  # fewer draws than replications

    assert _titles(figure) == ['']
    plt.close(figure)


@pytest.mark.parametrize('family', [1, 2], ids=['bernoulli', 'poisson'])
def test_plots_of_a_discrete_outcome_return_figures(tmp_path: Path, plotted, family: int):
    path = tmp_path / 'joint.pt'
    _write_tiny_approximator_checkpoint(
        path, max_d=4, max_q=2, likelihood_family=family, analytical_refinement='light'
    )
    api = MetaBeta(path, warmup=False)
    y = np.random.default_rng(0).poisson(2.0, 120)
    df = _sleepstudy().assign(y=np.minimum(y, 1) if family == 1 else y)
    result = api.sample(
        df,
        formula='y ~ Days + (Days | Subject)',
        likelihood_family=family,
        n_samples=64,
        fit_preprocessor=True,
    )

    assert isinstance(api.plot_ppd(result), Figure)
    assert isinstance(api.plot_parameters(result), Figure)

    ((y_rep, y_obs),) = plotted['predictive_density']
    assert set(np.unique(y_obs)) == set(np.unique(df['y']))
    assert (y_rep % 1 == 0).all() and (family == 2 or y_rep.max() <= 1)
    assert plotted['posterior_density'][0][1].shape == (20_000, 5)  # no σ_Residual


def test_agreement_plot_shows_the_draws_of_both_results(api: MetaBeta, plotted):
    priors = {'wide': None, 'narrow': {'fixed': {'Days': {'tau': 0.5}}}}
    kwargs = dict(priors=priors, fit_preprocessor=True, formula='Reaction ~ Days + (1 | Subject)')
    result = api.sample(_sleepstudy(), n_samples=64, **kwargs)
    reference = api.sample(_sleepstudy(), n_samples=128, **kwargs)

    figure = api.plot_agreement(result, reference, prior_id='narrow')

    ((candidate, baseline),) = plotted['marginal']
    expected = api.posterior_draws(result, prior_id='narrow')
    np.testing.assert_array_equal(candidate, expected)
    np.testing.assert_array_equal(baseline, api.posterior_draws(reference, prior_id='narrow'))
    assert len(_titles(figure)) == len(expected.columns)


def test_agreement_plot_refuses_results_with_different_parameters(api: MetaBeta):
    df = _sleepstudy(Noise=np.random.default_rng(1).normal(size=120))
    kwargs = dict(n_samples=8, fit_preprocessor=True)
    result = api.sample(df, formula='Reaction ~ Days + (1 | Subject)', **kwargs)
    other = api.sample(df, formula='Reaction ~ Noise + (1 | Subject)', **kwargs)

    with pytest.raises(ValueError, match='Days.*Noise'):
        api.plot_agreement(result, other)


def test_no_plot_moves_the_callers_random_stream(api: MetaBeta):
    result = api.sample(
        _sleepstudy(),
        formula='Reaction ~ Days + (1 + Days | Subject)',
        n_samples=64,
        fit_preprocessor=True,
    )
    torch.manual_seed(1)
    expected = torch.rand(3)

    torch.manual_seed(1)
    api.plot_parameters(result)
    api.plot_parameters(result, pairs=True)
    api.plot_agreement(result, result)
    api.plot_ppd(result, seed=0)

    assert torch.equal(torch.rand(3), expected)
    plt.close('all')


def test_posterior_draws_match_the_summary(api: MetaBeta):
    result = api.sample(
        _sleepstudy(),
        formula='Reaction ~ Days + (1 + Days | Subject)',
        n_samples=64,
        fit_preprocessor=True,
    )

    draws = api.posterior_draws(result)

    assert list(draws.columns) == [
        'Intercept',
        'Days',
        'σ_Intercept',
        'σ_Days',
        'σ_Residual',
        'Corr(Intercept, Days)',
    ]
    assert len(draws) == 64
    summary = api.posterior_summary(result)
    for name, mean in draws.mean().items():
        assert f'{mean:.3f}' in summary, name


def test_prior_id_takes_a_prior_name(api: MetaBeta):
    priors = {'wide': None, 'narrow': {'fixed': {'Days': {'tau': 0.5}}}}
    result = api.sample(
        _sleepstudy(),
        formula='Reaction ~ Days + (1 | Subject)',
        priors=priors,
        n_samples=64,
        fit_preprocessor=True,
    )

    assert api.posterior_summary(result, prior_id='narrow') == api.posterior_summary(
        result, prior_id=1
    )
    assert api.rfx_summary(result, prior_id='narrow') == api.rfx_summary(result, prior_id=1)
    by_name = api.posterior_draws(result, prior_id='narrow')
    assert by_name.equals(api.posterior_draws(result, prior_id=1))
    with pytest.raises(KeyError, match="'wide', 'narrow'"):
        api.posterior_summary(result, prior_id='medium')


def test_sample_seed_reproduces_the_draws_and_keeps_the_callers_stream(api: MetaBeta):
    df, formula = _sleepstudy(), 'Reaction ~ Days + (1 | Subject)'
    torch.manual_seed(0)
    seeded_globally = api.sample(df, formula=formula, n_samples=64, fit_preprocessor=True)
    torch.manual_seed(1)
    expected = torch.rand(3)

    torch.manual_seed(1)
    seeded = api.sample(df, formula=formula, n_samples=64, fit_preprocessor=True, seed=0)

    assert torch.equal(torch.rand(3), expected)
    assert torch.equal(seeded.proposal.samples_g, seeded_globally.proposal.samples_g)


def test_sample_seed_reproduces_the_first_call_without_warmup(api: MetaBeta):
    cold = MetaBeta(api.joint_checkpoint, warmup=False)
    df, formula = _sleepstudy(), 'Reaction ~ Days + (1 | Subject)'

    first, second = (
        cold.sample(df, formula=formula, n_samples=64, fit_preprocessor=True, seed=0)
        for _ in range(2)
    )

    assert torch.equal(first.proposal.samples_g, second.proposal.samples_g)


def test_group_draws_add_each_group_deviation_to_the_fixed_effect(api: MetaBeta):
    result = api.sample(
        _sleepstudy(),
        formula='Reaction ~ Days + (1 + Days | Subject)',
        n_samples=64,
        fit_preprocessor=True,
    )

    coef = api.group_draws(result)

    assert list(coef.columns.unique('group')) == result.group_names
    assert list(coef.columns.unique('term')) == ['Intercept', 'Days']
    si, post = result.scale_info, result.proposal
    days = si.to_original_scale(post.ffx[0])[:, 1] + si.rfx_to_original(post.rfx[0])[2, :, 1]
    np.testing.assert_allclose(coef[(result.group_names[2], 'Days')], days.numpy(), rtol=1e-6)


def test_posterior_predictive_returns_the_data_and_replicates_in_its_units(api: MetaBeta):
    df = _sleepstudy()
    result = api.sample(
        df, formula='Reaction ~ Days + (1 | Subject)', n_samples=64, fit_preprocessor=True
    )

    y, y_rep = api.posterior_predictive(result, seed=0)

    np.testing.assert_allclose(np.sort(y), np.sort(df['Reaction']), rtol=1e-5)
    assert y_rep.shape == (len(df), 64)
    assert abs(y_rep.mean() - y.mean()) < y.std()
    assert np.array_equal(api.posterior_predictive(result, seed=0)[1], y_rep)


def test_bayes_factor_pairs_one_row_with_every_prior_and_refuses_other_data(api: MetaBeta):
    df, kwargs = _sleepstudy(), dict(n_samples=64, fit_preprocessor=True, evidence=True)
    priors = {'wide': None, 'narrow': {'fixed': {'Days': {'tau': 0.5}}}}
    with_days = api.sample(df, formula='Reaction ~ Days + (1 | Subject)', priors=priors, **kwargs)
    without = api.sample(df, formula='Reaction ~ 1 + (1 | Subject)', **kwargs)

    bf = api.bayes_factor(without, with_days)

    assert list(bf.index) == ['wide', 'narrow']
    expected = without.evidence['log_evidence'][0] - with_days.evidence['log_evidence']
    np.testing.assert_allclose(bf['log BF'], expected)
    assert set(bf['strength']) <= {'weak', 'positive', 'strong', 'very strong'}
    other = api.sample(_sleepstudy(seed=1), formula='Reaction ~ 1 + (1 | Subject)', **kwargs)
    with pytest.raises(ValueError, match='same data'):
        api.bayes_factor(other, with_days)
    with pytest.raises(ValueError, match='evidence=True'):
        api.bayes_factor(
            without, api.sample(df, formula='Reaction ~ 1 + (1 | Subject)', n_samples=64)
        )


def test_from_pretrained_writes_its_status_to_stdout(
    api: MetaBeta, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    monkeypatch.setattr(
        'huggingface_hub.hf_hub_download', lambda **kwargs: str(api.joint_checkpoint)
    )

    MetaBeta.from_pretrained('normal', warmup=False, verbose=True)

    out, err = capsys.readouterr()
    assert 'checkpoint' in out
    assert err == ''


def test_from_pretrained_takes_gaussian_for_normal(api: MetaBeta, monkeypatch: pytest.MonkeyPatch):
    files = []

    def download(**kwargs):
        files.append(kwargs['filename'])
        return str(api.joint_checkpoint)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', download)

    MetaBeta.from_pretrained('Gaussian', warmup=False, verbose=False)

    assert files == ['metabeta-normal.pt']
    with pytest.raises(ValueError, match="'gaussian'"):
        MetaBeta.from_pretrained('gauss', warmup=False, verbose=False)


def _preprocessed(X: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """A preprocessed dict of 12 groups by 10 rows with columns x1, x2, which skips the
    preprocessor and its checks."""
    return {
        'X': X,
        'y': y,
        'groups': np.repeat(np.arange(12), 10),
        'columns': np.array(['x1', 'x2']),
        'd': np.array(3),
        'n': np.array(120),
        'ns': np.full(12, 10),
        'm': np.array(12),
        'y_type': np.array('continuous'),
    }


_RNG = np.random.default_rng(1)
_X1, _NOISE, _Z = _RNG.normal(size=120), _RNG.normal(0, 1e-3, 120), _RNG.normal(size=120)
_FORMULA = 'Reaction ~ Days + (1 | Subject)'


@pytest.mark.parametrize(
    ('call', 'message'),
    [
        (
            lambda api: api.sample(_sleepstudy(), formula=_FORMULA, n_samples=64, refine='is'),
            'PSIS',
        ),
        (
            lambda api: api.sample(
                _sleepstudy(), formula=_FORMULA, n_samples=64, map_z_threshold=0.0
            ),
            'MAP check failed',
        ),
        (
            lambda api: api.sample(_sleepstudy(), formula=_FORMULA, n_samples=64, evidence=True),
            'Evidence check failed',
        ),
        (
            lambda api: api.sample(
                _preprocessed(np.column_stack([_X1, _X1 + _NOISE]), _Z),
                formula='y ~ x1 + x2 + (1 | group)',
                n_samples=8,
            ),
            'highly correlated',
        ),
        (
            lambda api: api.sample(
                _preprocessed(np.column_stack([_X1, 0.5 + _NOISE]), _Z),
                formula='y ~ x1 + x2 + (1 | group)',
                n_samples=8,
            ),
            'near-constant',
        ),
        (
            lambda api: api.sample(
                _preprocessed(np.column_stack([_X1, _Z]), 5 + 3 * _Z),
                formula='y ~ x1 + x2 + (1 | group)',
                n_samples=8,
            ),
            'unstandardized',
        ),
        (
            lambda api: api.posterior_summary(
                # a collated batch carries no scale information
                api.sample(api.prepare_data(_sleepstudy(), formula=_FORMULA), n_samples=8)
            ),
            'requires scale_info',
        ),
    ],
    ids=['psis', 'map', 'evidence', 'collinear', 'near-constant', 'raw-y', 'scale-info'],
)
def test_warnings_point_at_the_call(api: MetaBeta, call, message: str):
    _, caught = _warnings_of(lambda: call(api))

    (warning,) = [w for w in caught if message in str(w.message)]
    assert warning.filename == __file__


def test_sample_returns_1000_refined_draws_by_default(api: MetaBeta):
    result = api.sample(_sleepstudy(), formula=_FORMULA)

    assert result.proposal.n_samples == 1000
    assert result.safeguards['accept_rate'].shape == (1,)  # the IMH ran


@pytest.mark.parametrize(
    'warm',
    [
        lambda path: MetaBeta(path, warmup=True),
        lambda path: MetaBeta(path, warmup=False).warmup(
            formula='Reaction ~ Days + (1 + Days | Subject)'
        ),
    ],
    ids=['construction', 'formula'],
)
def test_warmup_emits_no_warnings(api: MetaBeta, warm):
    _, caught = _warnings_of(lambda: warm(api.joint_checkpoint))

    assert [str(w.message) for w in caught] == []


@pytest.mark.parametrize('family', [1, 2], ids=['bernoulli', 'poisson'])
def test_warmup_from_a_formula_alone_works_on_every_family(tmp_path: Path, family: int):
    path = tmp_path / 'joint.pt'
    _write_tiny_approximator_checkpoint(
        path, max_d=4, max_q=2, likelihood_family=family, analytical_refinement='light'
    )
    cold = MetaBeta(path, warmup=False)

    _, caught = _warnings_of(lambda: cold.warmup(formula='y ~ a + b + (1 + a | g)'))

    assert [str(w.message) for w in caught] == []


def test_from_pretrained_documents_every_argument():
    doc = inspect.getdoc(MetaBeta.from_pretrained)

    for name in inspect.signature(MetaBeta.from_pretrained).parameters:
        assert re.search(rf'^{name}:$', doc, re.MULTILINE), name


def test_docstrings_name_only_methods_the_api_has():
    module = inspect.getmodule(MetaBeta)
    objects = [obj for _, obj in inspect.getmembers(module) if inspect.getmodule(obj) is module]
    objects += [member for _, member in inspect.getmembers(MetaBeta)]
    docs = [inspect.getdoc(obj) or '' for obj in objects]
    named = {name for doc in docs for name in re.findall(r'``(?:MetaBeta\.)?(\w+)\(\)``', doc)}

    assert 'sample' in named
    assert named - set(dir(MetaBeta)) == set()


def test_categorical_reference_is_the_most_frequent_level(api: MetaBeta):
    rng = np.random.default_rng(1)
    treatment = np.where(rng.random(120) < 0.3, 'ctrl', 'drug')  # 'drug' is the modal level

    result = api.sample(
        _sleepstudy(Treatment=treatment),
        formula='Reaction ~ Days + Treatment + (1 | Subject)',
        n_samples=8,
    )

    assert result.param_names['ffx'] == ['Intercept', 'Days', 'Treatment_ctrl']


def _prior_grid(k: int) -> list[dict]:
    """k priors on the Days slope, so one DataFrame yields k rows."""
    return [{'fixed': {'Days': {'tau': 0.5 + 0.5 * i}}} for i in range(k)]


def test_chunked_call_matches_the_unchunked_call(api: MetaBeta):
    df = _sleepstudy()
    # the raw flow draws are i.i.d., so the means agree within their Monte Carlo error
    kwargs = dict(
        formula=_FORMULA,
        priors=_prior_grid(5),
        n_samples=1000,
        refine=False,
        evidence=True,
        loo=True,
    )
    chunked = MetaBeta(api.joint_checkpoint, warmup=False, batch_size=2)

    torch.manual_seed(0)
    whole = api.sample(df, **kwargs)
    torch.manual_seed(0)
    parts = chunked.sample(df, **kwargs)

    assert parts.proposal.samples_g.shape == whole.proposal.samples_g.shape == (5, 1000, 8)
    assert parts.proposal.samples_l.shape == whole.proposal.samples_l.shape
    assert parts.param_names == whole.param_names
    assert parts.routes == whole.routes
    assert parts.safeguards.keys() == whole.safeguards.keys()
    assert parts.evidence.keys() == whole.evidence.keys()
    assert parts.diagnostics.keys() == whole.diagnostics.keys()
    assert parts.safeguards['map_z'].shape == (5,)
    assert parts.evidence['log_evidence'].shape == (5,)
    for key in ('fit_vals', 'loo_nll_vals', 'loo_k_share_vals'):
        assert parts.diagnostics[key].shape == (5,), key
    assert parts.diagnostics['param_summary']['ffx']['mean'].shape == (5, 4)
    assert parts.diagnostics['fit_label'] == 'Mean R²'
    assert parts.diagnostics['fit'] == pytest.approx(parts.diagnostics['fit_vals'].mean().item())
    np.testing.assert_allclose(
        parts.prior_params['tau_ffx'][:, 1], [0.5, 1.0, 1.5, 2.0, 2.5], rtol=1e-6
    )
    mean_parts = parts.proposal.ffx.mean(dim=-2)  # (5, d)
    mean_whole = whole.proposal.ffx.mean(dim=-2)
    sd = whole.proposal.ffx.std(dim=-2)
    assert ((mean_parts - mean_whole).abs() < 0.25 * sd + 1e-6).all()  # ≈ 5 standard errors
    assert 'pp' not in parts.diagnostics  # built on demand
    y_rep = api.posterior_predictive(parts, prior_id=4, seed=0)[1]
    assert y_rep.shape == api.posterior_predictive(whole, prior_id=4, seed=0)[1].shape


def test_warnings_fire_once_per_type_after_all_chunks(api: MetaBeta):
    chunked = MetaBeta(api.joint_checkpoint, warmup=False, batch_size=2)
    result, caught = _warnings_of(
        lambda: chunked.sample(
            _sleepstudy(),
            formula=_FORMULA,
            priors=_prior_grid(5),
            n_samples=64,
            evidence=True,
            map_z_threshold=0.0,
        )
    )

    for lead in (
        'Low IMH acceptance',
        'Low effective sample size',
        'Evidence check',
        'MAP check',
    ):
        assert 'for 5 of 5 fits' in _the_warning(caught, lead), lead  # rows of every chunk, once
    assert all(w.filename == __file__ for w in caught)
    for key in ('accept_rate', 'ess_min', 'ess_flag', 'random_walk_ran', 'psis_k', 'map_z'):
        assert result.safeguards[key].shape == (5,), key
    assert result.safeguards['ess'].shape == (5, 8)
    assert result.safeguards['refine_method'] == 'imhMarginal'


# tqdm reads TQDM_DISABLE when it is imported, so the bar can only be checked without it
_BAR_SHOWS = pytest.mark.skipif(os.environ.get('TQDM_DISABLE'), reason='TQDM_DISABLE is set')


@_BAR_SHOWS
def test_progress_bar_shows_only_for_more_than_one_chunk(
    api: MetaBeta, capsys: pytest.CaptureFixture
):
    df, kwargs = _sleepstudy(), dict(formula=_FORMULA, priors=_prior_grid(5), n_samples=8)

    api.sample(df, **kwargs)
    assert capsys.readouterr().err == ''

    MetaBeta(api.joint_checkpoint, warmup=False, batch_size=2).sample(df, **kwargs)
    err = capsys.readouterr().err
    assert '/5 [' in err and 'dataset/s' in err


@pytest.fixture
def passes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, ...]]:
    """The shape of each chunk's network pass: rows, groups, observations, draws."""
    shapes = []
    run = MetaBeta._run_routed

    def recording(self, batch, routes, *, n_samples, **kwargs):
        shapes.append((*batch['mask_n'].shape, n_samples))
        return run(self, batch, routes, n_samples=n_samples, **kwargs)

    monkeypatch.setattr(MetaBeta, '_run_routed', recording)
    return shapes


def test_chunks_stay_within_the_element_budget(
    api: MetaBeta, passes: list[tuple[int, ...]], monkeypatch: pytest.MonkeyPatch
):
    # the largest dataset's rows (12 groups of 10) fit two to a chunk, at the IMH pool of 164
    budget = 2 * 12 * 10 * 164
    monkeypatch.setattr(
        'metabeta.models.api.chunk_rows', functools.partial(chunk_rows, max_elements=budget)
    )
    dfs = [_sleepstudy(m=12), _sleepstudy(m=8, n_i=6, seed=2), _sleepstudy(m=6, seed=3)]

    results = api.sample(dfs, formula=_FORMULA, priors=_prior_grid(3), n_samples=64)

    assert [b for b, _, _, _ in passes] == [3, 3, 2, 1]  # by size; the largest spans two
    for b, m, n, pool in passes:
        assert pool == 164 and b * m * n * pool <= budget
    for result, df in zip(results, dfs):
        assert result.proposal.samples_g.shape[:2] == (3, 64)
        assert result.proposal.rfx.shape[1] == df['Subject'].nunique()


@_BAR_SHOWS
def test_default_chunk_is_64_rows(api: MetaBeta, capsys: pytest.CaptureFixture):
    df, kwargs = _sleepstudy(), dict(formula=_FORMULA, n_samples=8)

    api.sample(df, priors=_prior_grid(64), **kwargs)
    assert capsys.readouterr().err == ''

    api.sample(df, priors=_prior_grid(65), **kwargs)
    assert '/65 [' in capsys.readouterr().err


def test_a_list_of_mixed_sizes_splits_into_chunks_of_similar_sizes(
    api: MetaBeta, passes: list[tuple[int, ...]]
):
    kwargs = dict(formula=_FORMULA, n_samples=8)
    mixed = [_sleepstudy(m=m) for m in (40, 5, 12, 40, 11, 5, 12)]

    api.sample(mixed, **kwargs)
    assert [(b, m) for b, m, _, _ in passes] == [(2, 5), (3, 12), (2, 40)]

    passes.clear()
    MetaBeta(api.joint_checkpoint, warmup=False, batch_size=64).sample(mixed, **kwargs)
    assert [(b, m) for b, m, _, _ in passes] == [(7, 40)]


def test_priors_and_collated_input_keep_their_chunks(api: MetaBeta, passes: list[tuple[int, ...]]):
    api.sample(_sleepstudy(), formula=_FORMULA, priors=_prior_grid(5), n_samples=8)
    assert [(b, m) for b, m, _, _ in passes] == [(5, 12)]

    passes.clear()
    batches = [
        api.prepare_data(_sleepstudy(m=m), formula=_FORMULA, stage='batch') for m in (40, 5, 40)
    ]
    api.sample(concat_batches(batches), n_samples=8)
    assert [(b, m) for b, m, _, _ in passes] == [(3, 40)]


def test_from_pretrained_says_batch_size_counts_rows():
    doc = inspect.getdoc(MetaBeta.from_pretrained)
    section = doc.split('batch_size:')[1].split('warmup:')[0]

    assert 'rows' in section and '64' in section and 'CUDA' in section
    assert 'padding' in section and '5%' in section


def _two_studies() -> list[pd.DataFrame]:
    """Two sleepstudy datasets of different sizes."""
    return [_sleepstudy(m=12, seed=1), _sleepstudy(m=8, n_i=6, seed=2)]


def _assert_same_scale_info(a, b) -> None:
    fields, other = dataclasses.asdict(a), dataclasses.asdict(b)
    assert fields.keys() == other.keys()
    for key in fields:
        np.testing.assert_array_equal(fields[key], other[key], err_msg=key)


def test_a_list_or_dict_of_dataframes_returns_one_result_per_dataset(api: MetaBeta):
    dfs = _two_studies()
    kwargs = dict(formula=_FORMULA, n_samples=1000, refine=False, fit_preprocessor=True)
    separate = [api.sample(df, **kwargs) for df in dfs]

    as_list = api.sample(dfs, **kwargs)
    as_tuple = api.sample(tuple(dfs), **kwargs)
    as_dict = api.sample({'a': dfs[0], (2, 'b'): dfs[1]}, **kwargs)

    assert isinstance(as_list, list) and isinstance(as_tuple, list) and isinstance(as_dict, dict)
    assert list(as_dict) == ['a', (2, 'b')]
    assert len(as_list) == len(as_tuple) == 2
    for results in (as_list, as_tuple, list(as_dict.values())):
        for result, alone in zip(results, separate):
            assert result.param_names == alone.param_names
            _assert_same_scale_info(result.scale_info, alone.scale_info)
            assert result.group_names == alone.group_names
            assert result.prior_params.keys() == alone.prior_params.keys()
            for key in alone.prior_params:
                np.testing.assert_array_equal(result.prior_params[key], alone.prior_params[key])
            assert result.routes == alone.routes
            assert result.formula == alone.formula
            assert result.proposal.samples_g.shape == alone.proposal.samples_g.shape
            assert result.proposal.rfx.shape == alone.proposal.rfx.shape  # its own group count
            assert result.batch['y'].shape == alone.batch['y'].shape  # its own padding
            assert torch.equal(result.batch['y'], alone.batch['y'])
            assert result.ns.shape == alone.ns.shape
            assert result.diagnostics['fit_label'] == 'R²'
            y_rep = api.posterior_predictive(result)[1]
            assert y_rep.shape == api.posterior_predictive(alone)[1].shape
            mean, mean_alone = result.proposal.ffx.mean(dim=-2), alone.proposal.ffx.mean(dim=-2)
            sd = alone.proposal.ffx.std(dim=-2)
            assert ((mean - mean_alone).abs() < 0.25 * sd + 1e-6).all()  # ≈ 5 standard errors


def test_each_dataset_names_its_own_reference_level(api: MetaBeta):
    rng = np.random.default_rng(1)
    mostly_drug = np.where(rng.random(120) < 0.3, 'ctrl', 'drug')
    mostly_ctrl = np.where(rng.random(120) < 0.3, 'drug', 'ctrl')
    dfs = {
        'drug': _sleepstudy(Treatment=mostly_drug),
        'ctrl': _sleepstudy(Treatment=mostly_ctrl),
    }

    results = api.sample(dfs, formula='Reaction ~ Days + Treatment + (1 | Subject)', n_samples=8)

    assert results['drug'].param_names['ffx'] == ['Intercept', 'Days', 'Treatment_ctrl']
    assert results['ctrl'].param_names['ffx'] == ['Intercept', 'Days', 'Treatment_drug']
    assert '| Treatment_ctrl ' in api.posterior_summary(results['drug'])
    assert '| Treatment_drug ' in api.posterior_summary(results['ctrl'])
    assert 'Treatment_drug' not in api.posterior_summary(results['drug'])


def test_a_dataset_outside_the_limits_is_skipped_and_the_others_fitted(api: MetaBeta):
    dfs = [_sleepstudy(seed=1), _sleepstudy(m=3), _sleepstudy(seed=2)]

    results, caught = _warnings_of(lambda: api.sample(dfs, formula=_FORMULA, n_samples=8))

    assert results[1] is None
    assert results[0].proposal is not None and results[2].proposal is not None
    (skipped,) = [w for w in caught if 'Skipped' in str(w.message)]
    assert 'Skipped 1 of 3 dataset(s)' in str(skipped.message)
    assert "\n  1: the dataset is outside the checkpoint's limits: 3 groups" in str(skipped.message)
    assert '3 groups (supported: 5 to 200)' in str(skipped.message)
    assert skipped.filename == __file__


def test_a_skipped_dataset_without_an_error_message_is_named_by_its_error_type(
    api: MetaBeta, monkeypatch: pytest.MonkeyPatch
):
    dfs = _two_studies()
    original = MetaBeta._prepare

    def failing(self, data, **kwargs):
        if data is dfs[1]:
            raise ValueError()
        return original(self, data, **kwargs)

    monkeypatch.setattr(MetaBeta, '_prepare', failing)
    results, caught = _warnings_of(lambda: api.sample(dfs, formula=_FORMULA, n_samples=8))

    assert results[1] is None
    (skipped,) = [w for w in caught if 'Skipped' in str(w.message)]
    assert str(skipped.message).endswith('\n  1: ValueError')


_QUIET = dict(
    formula=_FORMULA, n_samples=64, refine='is', k_threshold=np.inf, map_z_threshold=np.inf
)


@pytest.mark.parametrize(
    'check', [dict(k_threshold=0.0), dict(map_z_threshold=0.0)], ids=['psis', 'map']
)
def test_flagged_returns_the_datasets_whose_fit_failed_a_check(api: MetaBeta, check: dict):
    dfs = {
        'clean': _sleepstudy(seed=1),
        'flagged': _sleepstudy(seed=2),
        'skipped': _sleepstudy(m=3),
    }
    results, _ = _warnings_of(lambda: api.sample(dfs, **_QUIET))
    results['flagged'], _ = _warnings_of(lambda: api.sample(dfs['flagged'], **_QUIET | check))

    subset = api.flagged(results, dfs)

    assert list(subset) == ['flagged']
    assert subset['flagged'] is dfs['flagged']


def test_flagged_keys_a_list_by_position_and_leaves_out_flags_a_refit_keeps(api: MetaBeta):
    dfs = [_sleepstudy(seed=1), _sleepstudy(seed=2)]
    wide = _QUIET | dict(priors={'tau_ffx': [1.0, 100.0]})  # outside the trained range
    results, _ = _warnings_of(lambda: api.sample(dfs, **wide))
    results[1], _ = _warnings_of(lambda: api.sample(dfs[1], **wide | dict(k_threshold=0.0)))

    subset = api.flagged(results, dfs)

    assert results[0].safeguards['prior_flag'][0]
    assert list(subset) == [1]
    assert subset[1] is dfs[1]


def test_the_limits_error_of_one_dataset_names_no_row(api: MetaBeta):
    priors = {'a': None, 'b': {'fixed': {'Days': {'tau': 0.5}}}}

    with pytest.raises(
        ValueError, match=r"^the dataset is outside the checkpoint's limits: 3 groups"
    ):
        api.sample(_sleepstudy(m=3), formula=_FORMULA, priors=priors, n_samples=8)


def test_every_dataset_failing_raises_the_first_error_naming_its_dataset(api: MetaBeta):
    dfs = {'x': _sleepstudy(m=3), 'y': _sleepstudy(m=4)}

    with pytest.raises(ValueError, match='3 groups') as error:
        api.sample(dfs, formula=_FORMULA, n_samples=8)

    assert error.value.__notes__ == ["raised while preparing dataset 'x'"]
    with pytest.raises(ValueError, match='3 groups') as error:
        api.sample(_sleepstudy(m=3), formula=_FORMULA, n_samples=8)
    assert not hasattr(error.value, '__notes__')


def test_unsupported_syntax_raises_at_once_for_a_container(api: MetaBeta):
    with pytest.raises(NotImplementedError, match=r'\(1 \| Subject/Site\)'):
        api.sample(_two_studies(), formula='Reaction ~ Days + (1 | Subject/Site)', n_samples=8)


@pytest.mark.parametrize(
    ('data', 'error', 'match'),
    [
        ([], ValueError, 'at least one'),
        ({}, ValueError, 'at least one'),
        ([_sleepstudy(), 'sleepstudy.parquet'], TypeError, r'dataset\(s\) \[1\] are not'),
        ({'a': _sleepstudy(), 'b': None}, TypeError, r"dataset\(s\) \['b'\] are not"),
    ],
    ids=['empty-list', 'empty-dict', 'list', 'dict'],
)
def test_empty_containers_and_non_dataframe_elements_raise(api: MetaBeta, data, error, match):
    with pytest.raises(error, match=match):
        api.sample(data, formula=_FORMULA, n_samples=8)


def _binary_studies() -> list[pd.DataFrame]:
    """Two studies whose response is 0/1, which the Normal checkpoint fits with a hint."""
    dfs = _two_studies()
    for df in dfs:
        df['Reaction'] = (df['Reaction'] > df['Reaction'].median()).astype(int)
    return dfs


def test_preparation_warnings_fire_once_per_message_naming_the_datasets(api: MetaBeta):
    dfs = _binary_studies()

    _, caught = _warnings_of(
        lambda: api.sample(dfs, formula=_FORMULA, n_samples=8, likelihood_family='normal')
    )
    _, alone = _warnings_of(
        lambda: api.sample(dfs[0], formula=_FORMULA, n_samples=8, likelihood_family='normal')
    )

    (hint,) = [w for w in caught if "'bernoulli'" in str(w.message)]
    assert str(hint.message).startswith('the outcome is binary')
    assert str(hint.message).endswith('\nIn dataset(s) [0, 1].')
    assert hint.filename == __file__
    (hint,) = [w for w in alone if "'bernoulli'" in str(w.message)]
    assert 'dataset(s)' not in str(hint.message)


def test_a_message_filter_silences_a_preparation_warning(api: MetaBeta):
    dfs = _binary_studies()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        warnings.filterwarnings('ignore', message='the outcome is binary')
        api.sample(dfs, formula=_FORMULA, n_samples=8, likelihood_family='normal')

    assert not [w for w in caught if "'bernoulli'" in str(w.message)]


def _pandas_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preparation raises a DeprecationWarning from pandas, as a pandas call would."""
    original = MetaBeta._preprocess_tabular

    def noisy(self, *args, **kwargs):
        warnings.warn_explicit('pandas says', DeprecationWarning, pd.__file__, 1, 'pandas')
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MetaBeta, '_preprocess_tabular', noisy)


def test_a_library_warning_raised_while_preparing_keeps_its_origin(api: MetaBeta, monkeypatch):
    _pandas_warns(monkeypatch)
    _, caught = _warnings_of(lambda: api.sample(_two_studies(), formula=_FORMULA, n_samples=8))

    noise = [w for w in caught if str(w.message) == 'pandas says']
    assert len(noise) == 2  # neither grouped nor prefixed: not metabeta's to rewrite
    assert all(w.filename == pd.__file__ and w.category is DeprecationWarning for w in noise)


def test_a_module_filter_silences_a_library_warning_raised_while_preparing(
    api: MetaBeta, monkeypatch
):
    _pandas_warns(monkeypatch)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        warnings.filterwarnings('ignore', module='pandas')
        api.sample(_two_studies(), formula=_FORMULA, n_samples=8)

    assert not [w for w in caught if str(w.message) == 'pandas says']


def test_prepare_data_warns_at_the_call_and_returns_the_batch_alone(api: MetaBeta):
    df = _binary_studies()[0]

    batch, caught = _warnings_of(
        lambda: api.prepare_data(df, formula=_FORMULA, likelihood_family='normal')
    )

    (hint,) = [w for w in caught if "'bernoulli'" in str(w.message)]
    assert hint.filename == __file__
    assert not [key for key in batch if key.startswith('_router_metadata')]


def _the_warning(caught: list[warnings.WarningMessage], lead: str) -> str:
    """The one caught warning whose message starts with `lead`."""
    (message,) = [str(w.message) for w in caught if str(w.message).startswith(lead)]
    return message


def _map_warning(caught: list[warnings.WarningMessage]) -> str:
    return _the_warning(caught, 'MAP check')


def test_safeguard_warnings_name_datasets_by_key_or_index(api: MetaBeta):
    dfs = _two_studies()
    kwargs = dict(formula=_FORMULA, n_samples=64, map_z_threshold=0.0)

    _, by_index = _warnings_of(lambda: api.sample(dfs, **kwargs))
    _, by_key = _warnings_of(lambda: api.sample({'a': dfs[0], (2, 'b'): dfs[1]}, **kwargs))

    assert _listed_rows(_map_warning(by_index)) == ['0', '1']
    assert _listed_rows(_map_warning(by_key)) == ["'a'", "(2, 'b')"]


def test_safeguard_warnings_pair_dataset_and_prior_under_several_priors(api: MetaBeta):
    dfs = {'a': _sleepstudy(seed=1), 'b': _sleepstudy(seed=2)}
    priors = {'wide': None, 'narrow': {'fixed': {'Days': {'tau': 0.5}}}}
    kwargs = dict(formula=_FORMULA, n_samples=64, map_z_threshold=0.0)

    _, named = _warnings_of(lambda: api.sample(dfs, priors=priors, **kwargs))
    _, indexed = _warnings_of(lambda: api.sample(dfs, priors=_prior_grid(2), **kwargs))
    _, single = _warnings_of(lambda: api.sample(dfs['a'], priors=priors, **kwargs))

    pairs = ["'a', 'wide'", "'a', 'narrow'", "'b', 'wide'", "'b', 'narrow'"]
    assert _listed_rows(_map_warning(named)) == pairs
    assert _listed_rows(_map_warning(indexed)) == ["'a', 0", "'a', 1", "'b', 0", "'b', 1"]
    assert _listed_rows(_map_warning(single)) == ["'wide'", "'narrow'"]


def test_safeguard_warnings_count_the_fits_and_list_the_first_five(api: MetaBeta):
    dfs = [_sleepstudy(seed=i) for i in range(12)]

    _, caught = _warnings_of(
        lambda: api.sample(dfs, formula=_FORMULA, n_samples=64, map_z_threshold=0.0)
    )

    message = _map_warning(caught)
    assert message.startswith('MAP check failed for 12 of 12 fits (MAP z > 0):\n  0: MAP z = ')
    assert _listed_rows(message) == ['0', '1', '2', '3', '4', '... and 7 more']


def test_a_single_fit_warns_with_its_value_in_the_opening_line(api: MetaBeta):
    _, caught = _warnings_of(
        lambda: api.sample(_sleepstudy(), formula=_FORMULA, n_samples=64, map_z_threshold=0.0)
    )

    assert re.match(r'MAP check failed: MAP z = \d+\.\d \(MAP z > 0\)\.\n', _map_warning(caught))


def test_seed_reproduces_a_container_call(api: MetaBeta):
    dfs = dict(zip(['a', 'b'], _two_studies()))
    kwargs = dict(formula=_FORMULA, n_samples=64, seed=0)
    # load the routed model first: its initialization draws from the seeded stream
    api.model(api.route(dfs['a'], formula=_FORMULA)[0])
    torch.manual_seed(1)
    expected = torch.rand(3)

    torch.manual_seed(1)
    first = api.sample(dfs, **kwargs)
    again = api.sample(dfs, **kwargs)
    alone = api.sample(dfs['a'], **kwargs)  # the larger dataset, so its chunk runs second

    assert torch.equal(torch.rand(3), expected)
    for key in dfs:
        assert torch.equal(first[key].proposal.samples_g, again[key].proposal.samples_g)
    assert not torch.equal(first['a'].proposal.samples_g, alone.proposal.samples_g)


def test_validation_entries_carry_their_dataset_label(api: MetaBeta):
    dfs = {'a': _sleepstudy(seed=1), (2, 'b'): _sleepstudy(seed=2)}

    results = api.sample(dfs, formula=_FORMULA, priors=_prior_grid(2), n_samples=8)
    alone = api.sample(dfs['a'], formula=_FORMULA, n_samples=8)

    for key, result in results.items():
        assert [entry['dataset'] for entry in result.validation] == [key, key]
        assert [entry['index'] for entry in result.validation] == [0, 1]
        assert [entry['prior_index'] for entry in result.validation] == [0, 1]
        assert 'source_index' not in result.validation[0]
    assert alone.validation[0]['dataset'] == 0


def test_reports_work_on_each_result_of_a_container(api: MetaBeta):
    dfs = dict(zip(['a', 'b'], _two_studies()))
    priors = {'wide': None, 'narrow': {'fixed': {'Days': {'tau': 0.5}}}}
    kwargs = dict(n_samples=64, evidence=True)
    with_days = api.sample(dfs, formula=_FORMULA, priors=priors, **kwargs)
    without = api.sample(dfs, formula='Reaction ~ 1 + (1 | Subject)', **kwargs)

    for key, df in dfs.items():
        bf = api.bayes_factor(without[key], with_days[key])
        assert list(bf.index) == ['wide', 'narrow']
        draws = api.posterior_draws(with_days[key], prior_id='narrow')
        assert list(draws.columns) == ['Intercept', 'Days', 'σ_Intercept', 'σ_Residual']
        assert len(draws) == 64
        summary = api.posterior_summary(with_days[key], prior_id='narrow')
        assert f'n = {len(df)}' in summary and f'm = {df["Subject"].nunique()}' in summary
        rows, _ = _rfx_rows(api.rfx_summary(with_days[key]), 'Intercept')
        assert list(rows) == sorted(df['Subject'].unique())
    with pytest.raises(ValueError, match='same data'):
        api.bayes_factor(without['a'], with_days['b'])


def test_a_dataset_with_more_priors_than_the_chunk_keeps_all_its_rows(api: MetaBeta):
    dfs = [*_two_studies(), _sleepstudy(m=6, seed=3)]
    kwargs = dict(formula=_FORMULA, n_samples=64, evidence=True, loo=True)
    chunked = MetaBeta(api.joint_checkpoint, warmup=False, batch_size=3)

    grid = chunked.sample(dfs, priors=_prior_grid(5), **kwargs)
    one = chunked.sample(dfs, **kwargs)

    for result in grid:
        assert result.proposal.samples_g.shape[0] == 5
        np.testing.assert_allclose(result.prior_params['tau_ffx'][:, 1], [0.5, 1, 1.5, 2, 2.5])
        assert result.safeguards['ess'].shape[0] == 5
        assert result.evidence['log_evidence'].shape == (5,)
        assert result.diagnostics['fit_label'] == 'Mean R²'
        assert result.diagnostics['loo_nll_vals'].shape == (5,)
        assert api.posterior_predictive(result, prior_id=4)[1].shape[1] == 64
    for result, df in zip(one, dfs):
        assert result.proposal.samples_g.shape[0] == 1
        assert result.diagnostics['fit_label'] == 'R²'
        assert result.proposal.rfx.shape[1] == df['Subject'].nunique()


def test_datasets_routed_to_different_submodels_run_in_one_call(tmp_path: Path):
    path = tmp_path / 'joint.pt'
    torch.manual_seed(0)
    _write_two_submodel_checkpoint(path)
    api = MetaBeta(path, warmup=False)
    rng = np.random.default_rng(1)
    two = rng.choice(['a', 'b'], 120)
    six = rng.choice(list('abcdef'), 120)
    dfs = {'six': _sleepstudy(Treatment=six), 'two': _sleepstudy(Treatment=two)}
    formula = 'Reaction ~ Days + Treatment + (1 | Subject)'

    results, caught = _warnings_of(lambda: api.sample(dfs, formula=formula, n_samples=64))

    assert list(results) == ['six', 'two']
    assert results['two'].routes == ['tiny'] and results['six'].routes == ['tiny-8']
    assert results['two'].routes == api.route(dfs['two'], formula=formula)
    assert results['six'].routes == api.route(dfs['six'], formula=formula)
    assert len(results['two'].param_names['ffx']) == 3
    assert len(results['six'].param_names['ffx']) == 7
    assert results['two'].batch['X'].shape[-1] == 4 and results['six'].batch['X'].shape[-1] == 8
    assert results['two'].proposal.ffx.shape[-1] == 4 and results['six'].proposal.ffx.shape[-1] == 8
    assert results['two'].safeguards['ess'].shape == (1, 4 + 2 + 1 + 1)
    assert results['six'].safeguards['ess'].shape == (1, 8 + 2 + 1 + 1)
    for key, result in results.items():
        assert result.param_names['ffx'][:2] == ['Intercept', 'Days']
        assert all(name.startswith('Treatment_') for name in result.param_names['ffx'][2:])
        assert len(api.posterior_draws(result).columns) == len(result.param_names['ffx']) + 2
    assert all(w.filename == __file__ for w in caught)


def test_submodels_with_and_without_analytical_statistics_run_in_one_call(tmp_path: Path):
    path = tmp_path / 'joint.pt'
    torch.manual_seed(0)
    _write_two_submodel_checkpoint(path, wide_refinement='none')  # tiny-8: no MAP check
    api = MetaBeta(path, warmup=False)
    rng = np.random.default_rng(1)
    dfs = {
        'two': _sleepstudy(Treatment=rng.choice(['a', 'b'], 120)),
        'six': _sleepstudy(Treatment=rng.choice(list('abcdef'), 120)),
    }
    kwargs = dict(formula='Reaction ~ Days + Treatment + (1 | Subject)', n_samples=64)

    for order in (['two', 'six'], ['six', 'two']):
        results, caught = _warnings_of(
            lambda: api.sample({k: dfs[k] for k in order}, map_z_threshold=0.0, **kwargs)
        )
        message = _map_warning(caught)
        assert message.startswith('MAP check failed for 1 of 2 fits'), order
        assert _listed_rows(message) == ["'two'"], order

    assert np.isnan(results['six'].safeguards['map_z'][0])
    assert not results['six'].safeguards['map_z_flag'][0]
    assert 'MAP z' not in _footer(api.posterior_summary(results['six']))
    assert 'MAP z' in _footer(api.posterior_summary(results['two']))


def test_sample_documents_containers_the_skip_rule_and_seed():
    doc = inspect.getdoc(MetaBeta.sample)

    assert 'list' in doc and 'dict' in doc
    assert '``None``' in doc and 'skipped' in doc
    assert 'seed' in doc and 'batched and a separate call' in doc


def test_sample_documents_interactions_and_their_reading():
    doc = ' '.join(inspect.getdoc(MetaBeta.sample).split())  # independent of the line breaks

    assert '``a:b``' in doc and '``a*b``' in doc and '``(a*b | g)``' in doc
    assert '``a`` is the slope at ``b = 0``' in doc and '``f_B:b``' in doc
    assert '``(x || g)``' in doc and 'at the mean of ``x``, not at ``x = 0``' in doc


# ----------------------------------------------------------------------------------------
# MetaBeta.nuts
# ----------------------------------------------------------------------------------------


def test_nuts_without_pymc_names_the_extra(api: MetaBeta, monkeypatch: pytest.MonkeyPatch):
    result = api.sample(_sleepstudy(), formula=_FORMULA, n_samples=8, fit_preprocessor=True)
    monkeypatch.setitem(sys.modules, 'pymc', None)  # `import pymc` raises ImportError

    with pytest.raises(ImportError, match=re.escape('pip install "metabeta[nuts]"')):
        api.nuts(result)


def test_nuts_rejects_a_non_result_and_a_result_without_draws(api: MetaBeta):
    pytest.importorskip('pymc')
    df = _sleepstudy()

    with pytest.raises(TypeError, match='RouterResult'):
        api.nuts(df)
    with pytest.raises(ValueError, match='sample'):
        api.nuts(api.forward(df, formula=_FORMULA))


_NUTS_FORMULA = 'Reaction ~ Noise + Days + (1 + Days | Subject)'  # the slope after Noise
_NUTS_SMALL = dict(warmup=50, draws=50, chains=2, seed=0)


_NUTS_PRIORS = {'default': None, 'noise': {'fixed': {'Noise': {'tau': 0.5}}}}


@pytest.fixture(scope='module')
def nuts_fit(api: MetaBeta) -> tuple[object, object, dict]:
    """A sample result under two priors, its NUTS refit with small settings, and the result's
    draws and safeguards before the refit."""
    pytest.importorskip('pymc')
    df = _sleepstudy(Noise=np.random.default_rng(1).normal(size=120))
    result = api.sample(
        df, formula=_NUTS_FORMULA, priors=_NUTS_PRIORS, n_samples=64, fit_preprocessor=True, seed=0
    )
    before = {
        'draws': {prior: api.posterior_draws(result, prior_id=prior) for prior in _NUTS_PRIORS},
        'safeguards': copy.deepcopy(result.safeguards),
    }
    return result, api.nuts(result, **_NUTS_SMALL), before


def test_nuts_returns_chains_times_draws_per_prior_in_the_formula_order(api: MetaBeta, nuts_fit):
    result, nuts, _ = nuts_fit

    assert nuts.proposal.samples_g.shape[0] == 2
    for prior in _NUTS_PRIORS:
        draws = api.posterior_draws(nuts, prior_id=prior)
        assert len(draws) == 2 * 50
        assert list(draws.columns) == list(api.posterior_draws(result, prior_id=prior).columns)
    means = api.posterior_draws(nuts).mean()
    assert means['Days'] == pytest.approx(10, abs=5)  # _sleepstudy's slope
    assert means['Noise'] == pytest.approx(0, abs=5)


def test_nuts_safeguards_hold_the_nuts_diagnostics_in_place_of_the_checks(nuts_fit):
    _, nuts, _ = nuts_fit

    per_row = {'rhat_max', 'ess_bulk_min', 'ess_tail_min', 'divergences'}
    assert set(nuts.safeguards) == {'refine_method'} | per_row
    assert nuts.safeguards['refine_method'] == 'nuts'
    assert all(nuts.safeguards[key].shape == (2,) for key in per_row)
    assert 'loo_nll' not in nuts.diagnostics


def test_nuts_recomputes_loo_and_drops_the_evidence(api: MetaBeta):
    pytest.importorskip('pymc')
    result = api.sample(
        _sleepstudy(),
        formula=_FORMULA,
        n_samples=64,
        fit_preprocessor=True,
        loo=True,
        evidence=True,
        seed=0,
    )

    nuts = api.nuts(result, **_NUTS_SMALL)

    assert result.evidence is not None and nuts.evidence is None
    assert {'loo_nll', 'loo_k_share'} <= set(nuts.diagnostics)
    assert nuts.diagnostics['loo_nll'] != result.diagnostics['loo_nll']


def test_nuts_leaves_the_input_unchanged(api: MetaBeta, nuts_fit):
    result, _, before = nuts_fit

    for prior, draws in before['draws'].items():
        assert api.posterior_draws(result, prior_id=prior).equals(draws), prior
    assert set(result.safeguards) == set(before['safeguards'])
    for key, value in before['safeguards'].items():
        np.testing.assert_array_equal(result.safeguards[key], value, err_msg=key)


def test_nuts_footer_prints_the_nuts_diagnostics_and_every_report_runs(api: MetaBeta, nuts_fit):
    result, nuts, _ = nuts_fit

    footer = _footer(api.posterior_summary(nuts, prior_id='noise'))
    assert list(footer) == ['draws', 'max R-hat', 'min ESS', 'divergences', 'R²']
    sg = nuts.safeguards
    assert footer['draws'] == '100'
    assert footer['max R-hat'] == f"{sg['rhat_max'][1]:.3f}"
    assert (
        footer['min ESS'] == f"{sg['ess_bulk_min'][1]:.0f} bulk, {sg['ess_tail_min'][1]:.0f} tail"
    )
    assert footer['divergences'] == str(sg['divergences'][1])
    assert api.group_draws(nuts).shape == (100, 12 * 2)
    assert 'Days' in api.rfx_summary(nuts)
    for figure in (
        api.plot_parameters(nuts),
        api.plot_ppd(nuts),
        api.plot_agreement(result, nuts, prior_id='noise'),
    ):
        assert isinstance(figure, Figure)
        plt.close(figure)
    y, y_rep = api.posterior_predictive(nuts, prior_id='noise')
    assert y_rep.shape == (len(y), 100)


def test_nuts_with_one_seed_gives_the_same_draws(api: MetaBeta, nuts_fit):
    result, _, _ = nuts_fit

    # the fixture's call compiled the model, and on a cold PyTensor cache the compiling call
    # draws differently from every later one
    once = api.nuts(result, **_NUTS_SMALL)
    again = api.nuts(result, **_NUTS_SMALL)
    other = api.nuts(result, **(_NUTS_SMALL | {'seed': 1}))

    for prior in _NUTS_PRIORS:
        draws = api.posterior_draws(once, prior_id=prior)
        assert api.posterior_draws(again, prior_id=prior).equals(draws), prior
        assert not api.posterior_draws(other, prior_id=prior).equals(draws), prior


def test_nuts_documents_the_extra_the_warm_start_and_the_remedies():
    doc = inspect.getdoc(MetaBeta.nuts)

    assert 'pip install "metabeta[nuts]"' in doc and 'warm start' in doc
    assert 'CPU' in doc and 'compiling' in doc
    assert 'R-hat above 1.01' in doc and 'target_accept' in doc
    assert '(``nuts``' in inspect.getdoc(MetaBeta.sample)


# ----------------------------------------------------------------------------------------
# Interactions
# ----------------------------------------------------------------------------------------


def _interaction_study(seed: int = 1) -> pd.DataFrame:
    """sleepstudy plus a continuous Dose away from 0, a 0/1 Drug, a three-level Diet whose most
    frequent level is 'none', and a Noise column."""
    rng = np.random.default_rng(seed)
    diet = rng.choice(['none', 'low', 'high'], size=120, p=[0.5, 0.25, 0.25])
    return _sleepstudy(
        Dose=rng.normal(2.0, 0.5, 120),
        Drug=(rng.random(120) < 0.4).astype(float),
        Diet=diet,
        Noise=rng.normal(size=120),
    )


@pytest.mark.parametrize(
    'spelling', ['Days*Dose', 'Days + Dose + Days:Dose', 'Days + Days*Dose + Days:Dose']
)
def test_a_product_and_its_expansion_fit_the_same_model(api: MetaBeta, spelling: str):
    df = _interaction_study()
    kwargs = dict(n_samples=8, fit_preprocessor=True, seed=0)

    star = api.sample(df, formula='Reaction ~ Days*Dose + (1 | Subject)', **kwargs)
    other = api.sample(df, formula=f'Reaction ~ {spelling} + (1 | Subject)', **kwargs)

    assert other.param_names['ffx'] == ['Intercept', 'Days', 'Dose', 'Days:Dose']
    assert torch.equal(other.proposal.ffx, star.proposal.ffx)


def test_main_effects_come_before_products(wide_api: MetaBeta):
    result = wide_api.sample(
        _interaction_study(),
        formula='Reaction ~ Days*Dose + Noise + (1 | Subject)',
        n_samples=8,
        fit_preprocessor=True,
    )

    assert result.param_names['ffx'] == ['Intercept', 'Days', 'Dose', 'Noise', 'Days:Dose']


def _raw_column(df: pd.DataFrame, name: str) -> np.ndarray:
    """The column a fixed-effect name stands for, built from the DataFrame's raw columns."""
    if name == 'Intercept':
        return np.ones(len(df))
    if ':' in name:
        a, b = name.split(':')
        return _raw_column(df, a) * _raw_column(df, b)
    if name in df:
        return df[name].to_numpy(dtype=float)
    column, level = name.rsplit('_', 1)
    return (df[column] == level).to_numpy(dtype=float)


def _sorted_predictors(X: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Each draw's linear predictors over the rows, sorted, as the preprocessor reorders the
    rows by group: (n, S) from X (n, d) and draws (S, d)."""
    return np.sort(X @ draws.T, axis=0)


@pytest.mark.parametrize(
    ('formula', 'names'),
    [
        ('Dose*Days', ['Dose', 'Days', 'Dose:Days']),
        ('Diet*Dose', ['Diet_high', 'Diet_low', 'Dose', 'Diet_high:Dose', 'Diet_low:Dose']),
        ('Dose*Diet', ['Dose', 'Diet_high', 'Diet_low', 'Dose:Diet_high', 'Dose:Diet_low']),
    ],
)
def test_products_are_named_by_their_columns_in_the_written_order(
    wide_api: MetaBeta, formula: str, names: list[str]
):
    result = wide_api.sample(
        _interaction_study(),
        formula=f'Reaction ~ {formula} + (1 | Subject)',
        n_samples=8,
        fit_preprocessor=True,
    )

    assert result.param_names['ffx'] == ['Intercept', *names]


@pytest.mark.parametrize('formula', ['Days*Dose', 'Drug*Dose', 'Dose*Diet'])
def test_original_scale_draws_give_the_linear_predictor_of_the_model_draws(
    wide_api: MetaBeta, formula: str
):
    df = _interaction_study()
    result = wide_api.sample(
        df, formula=f'Reaction ~ {formula} + (1 | Subject)', n_samples=64, fit_preprocessor=True
    )

    # the formula's order is the model's here (no random slopes come first)
    names = result.param_names['ffx']
    X_raw = np.column_stack([_raw_column(df, name) for name in names])  # (n, d)
    mask = result.batch['mask_n'][0].numpy()  # (m, n_i)
    X_model = result.batch['X'][0].numpy()[mask][:, : len(names)]  # (n, d)
    original = wide_api.posterior_draws(result)[names].to_numpy(dtype=float)  # (S, d)
    standardized = wide_api.posterior_draws(result, x_scale='standardized')[names]
    standardized = standardized.to_numpy(dtype=float)

    np.testing.assert_allclose(
        _sorted_predictors(X_raw, original),
        df['Reaction'].mean() + _sorted_predictors(X_model, standardized),
        rtol=1e-4,
    )


@pytest.mark.parametrize(
    ('formula', 'message'),
    [
        (
            'Days + Days:Dose + (1 | Subject)',
            'the interaction Days:Dose needs the main effect Dose: write Days*Dose',
        ),
        (
            'Days + Dose:Drug + (1 | Subject)',
            'the interaction Dose:Drug needs the main effects Dose and Drug',
        ),
        (
            'Days*Dose + (1 + Days:Dose | Subject)',
            'the random interaction Days:Dose needs the random effects Days and Dose',
        ),
        (
            'Days*Dose + (0 + Days*Dose | Subject)',
            'the random interaction Days:Dose needs the random effect 1',
        ),
        (
            'Days*Dose + Noise + (1 + Days*Noise | Subject)',
            'random slope Days:Noise is not a fixed term',
        ),
        (
            'Days*Dose + Drug + Noise + (1 + Days*Dose + Drug + Noise | Subject)',
            '6 effects: 1, Days, Dose, Drug, Noise, Days:Dose',
        ),
    ],
)
def test_an_interaction_without_its_main_effects_or_beyond_the_limit_raises(
    api: MetaBeta, formula: str, message: str
):
    formula = f'Reaction ~ {formula}'

    with pytest.raises(ValueError, match=re.escape(message)):
        api.sample(_interaction_study(), formula=formula, n_samples=8, fit_preprocessor=True)


_PRODUCTS = 'Reaction ~ Diet*Dose + Days*Dose + (1 + Days*Dose | Subject)'


def test_priors_address_a_product_by_the_name_the_summary_prints(wide_api: MetaBeta):
    priors = {
        'fixed': {
            'Days:Dose': {'tau': 0.11},
            'Diet:Dose': {'tau': 0.22},
            'Diet_low:Dose': {'nu': 0.33},
            'Diet': {'tau': 0.44},
        },
        'random_sd': {'Days:Dose': {'tau': 0.55}},
    }

    default, result = (
        wide_api.sample(_interaction_study(), formula=_PRODUCTS, priors=p, n_samples=8, seed=0)
        for p in (None, priors)
    )

    pp, names = result.prior_params, result.param_names
    tau, nu = (dict(zip(names['ffx'], pp[key][0])) for key in ('tau_ffx', 'nu_ffx'))
    default_tau = dict(zip(names['ffx'], default.prior_params['tau_ffx'][0]))
    assert default_tau['Days:Dose'] == default_tau['Days']
    assert tau == pytest.approx(
        default_tau
        | {'Days:Dose': 0.11, 'Diet_high:Dose': 0.22, 'Diet_low:Dose': 0.22}
        | {'Diet_high': 0.44, 'Diet_low': 0.44}
    )
    assert nu == pytest.approx({name: 0.33 if name == 'Diet_low:Dose' else 0 for name in nu})
    assert names['sigma_rfx'] == ['Intercept', 'Days', 'Dose', 'Days:Dose']
    assert pp['tau_rfx'][0, 3] == pytest.approx(0.55)
    with pytest.raises(KeyError, match='Dose:Days'):
        wide_api.sample(
            _interaction_study(),
            formula=_PRODUCTS,
            priors={'fixed': {'Dose:Days': {'tau': 0.1}}},
            n_samples=8,
        )


def _degenerate(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """df with a product Fast_yes:Dose that is 0 in 97% of the rows (a rare cell), or with Dose
    constant where Drug is 1, so Drug:Dose is collinear with Drug (an empty cell)."""
    if kind == 'rare':
        return df.assign(Fast=np.where(np.arange(len(df)) % 30 == 0, 'yes', 'no'))
    return df.assign(Dose=df['Dose'].where(df['Drug'] == 0, 2.0))


@pytest.mark.parametrize(
    ('formula', 'kind', 'reason'),
    [
        ('Fast*Dose', 'rare', 'the product Fast_yes:Dose is near-constant: its most frequent '),
        (
            'Drug*Dose',
            'collinear',
            'the product Drug:Dose is nearly collinear with Drug (|r| = 1.00',
        ),
    ],
)
def test_a_degenerate_product_raises_naming_it_and_the_reason(
    api: MetaBeta, formula: str, kind: str, reason: str
):
    df = _degenerate(_interaction_study(), kind)

    with pytest.raises(ValueError, match=re.escape(reason)):
        api.sample(
            df, formula=f'Reaction ~ {formula} + (1 | Subject)', n_samples=8, fit_preprocessor=True
        )


def test_a_dataset_with_a_degenerate_product_is_skipped_and_the_others_fitted(api: MetaBeta):
    dfs = [_interaction_study(1), _degenerate(_interaction_study(2), 'collinear')]
    formula = 'Reaction ~ Drug*Dose + (1 | Subject)'

    results, caught = _warnings_of(lambda: api.sample(dfs, formula=formula, n_samples=8))

    assert results[0].proposal is not None and results[1] is None
    (skipped,) = [w for w in caught if 'Skipped' in str(w.message)]
    assert '\n  1: the product Drug:Dose is nearly collinear with Drug' in str(skipped.message)


@pytest.mark.parametrize('formula', ['Days*Dose', 'Drug*Dose'])
def test_group_draws_give_each_groups_linear_predictor_of_the_model_draws(
    wide_api: MetaBeta, formula: str
):
    df = _interaction_study()
    result = wide_api.sample(
        df,
        formula=f'Reaction ~ {formula} + (1 + {formula} | Subject)',
        n_samples=64,
        fit_preprocessor=True,
    )

    # every fixed effect has a random one, so the formula's order is the model's
    terms = result.param_names['sigma_rfx']
    assert terms == result.param_names['ffx']
    original = wide_api.group_draws(result)
    standardized = wide_api.group_draws(result, x_scale='standardized')
    X = result.batch['X'][0].numpy()  # (m, n_i, d)
    mask = result.batch['mask_n'][0].numpy()  # (m, n_i)
    for g, group in enumerate(result.group_names):
        rows = df[df['Subject'] == group]
        X_raw = np.column_stack([_raw_column(rows, term) for term in terms])  # (n_g, q)
        X_model = X[g][mask[g]][:, : len(terms)]  # (n_g, q)
        np.testing.assert_allclose(
            _sorted_predictors(X_raw, original[group][terms].to_numpy(dtype=float)),
            df['Reaction'].mean()
            + _sorted_predictors(X_model, standardized[group][terms].to_numpy(dtype=float)),
            rtol=1e-4,
        )


def test_normal_prior_lines_are_the_pushforward_of_a_product(api: MetaBeta):
    df = _interaction_study()
    result = api.sample(
        df,
        formula='Reaction ~ Days*Dose + (1 | Subject)',
        priors={'fixed': {'Days': {'nu': -0.2}, 'Days:Dose': {'nu': 0.3}}},
        n_samples=8,
        fit_preprocessor=True,
    )

    # with z = (x - μ) / s and the product p = (z_Days z_Dose - m) / s_p, the coefficient of
    # Days Dose is γ = β_p / (s_p s_Days s_Dose), and Days takes -γ μ_Dose besides β_Days / s_Days
    sd_y = df['Reaction'].std(ddof=0)
    (mu_a, s_a), (mu_b, s_b) = ((df[c].mean(), df[c].std(ddof=0)) for c in ('Days', 'Dose'))
    p = (df['Days'] - mu_a) / s_a * (df['Dose'] - mu_b) / s_b
    g = 1 / (p.std(ddof=0) * s_a * s_b)
    nu, tau = result.prior_params['nu_ffx'][0], result.prior_params['tau_ffx'][0]
    days = (
        sd_y * (nu[1] / s_a - g * mu_b * nu[3]),
        sd_y * np.hypot(tau[1] / s_a, g * mu_b * tau[3]),
    )
    product = (sd_y * g * nu[3], sd_y * g * tau[3])

    lines = api.posterior_summary(result).splitlines()
    assert f'  Days ~ N({days[0]:.4g}, {days[1]:.4g})' in lines
    assert f'  Days:Dose ~ N({product[0]:.4g}, {product[1]:.4g})' in lines


def test_prior_lines_without_closed_form_hold_at_mean_of_the_partner(wide_api: MetaBeta):
    df = _interaction_study()
    result = wide_api.sample(
        df,
        formula='Reaction ~ Drug*Dose + (1 + Drug*Dose | Subject)',
        priors={'fixed': {'family': 'student'}},
        n_samples=8,
        fit_preprocessor=True,
    )

    # Drug is 0/1, so Drug moves with the product at mean Dose, and Dose and the product do not
    sd_y, s_b = df['Reaction'].std(ddof=0), df['Dose'].std(ddof=0)
    tau, tau_r = result.prior_params['tau_ffx'][0], result.prior_params['tau_rfx'][0] * sd_y

    lines = wide_api.posterior_summary(result).splitlines()
    assert f'  Drug ~ t₅(0, {sd_y * tau[1]:.4g}) at mean Dose' in lines
    assert f'  Dose ~ t₅(0, {sd_y * tau[2] / s_b:.4g})' in lines
    assert f'  σ_Intercept ~ HN({tau_r[0]:.4g}) at mean Dose' in lines
    assert f'  σ_Drug ~ HN({tau_r[1]:.4g}) at mean Dose' in lines
    assert f'  σ_Dose ~ HN({tau_r[2] / s_b:.4g})' in lines
    assert f'  σ_Drug:Dose ~ HN({tau_r[3] / s_b:.4g})' in lines
    assert any(
        line.startswith('  Corr ~ LKJ(') and line.endswith(') at mean Dose') for line in lines
    )


_RANDOM_PRODUCT = 'Reaction ~ Days*Dose + (1 + Days*Dose | Subject)'


def test_every_report_runs_on_an_interaction_fit(wide_api: MetaBeta):
    df = _interaction_study()
    priors = {'wide': None, 'narrow': {'fixed': {'Days:Dose': {'tau': 0.5}}}}
    kwargs = dict(n_samples=64, fit_preprocessor=True, evidence=True)
    result = wide_api.sample(df, formula=_RANDOM_PRODUCT, priors=priors, **kwargs)
    without = wide_api.sample(df, formula='Reaction ~ Days + Dose + (1 | Subject)', **kwargs)

    assert list(wide_api.bayes_factor(without, result).index) == ['wide', 'narrow']
    y, y_rep = wide_api.posterior_predictive(result, prior_id='narrow')
    assert y_rep.shape == (len(df), 64)
    assert '\nDays:Dose:\n' in wide_api.rfx_summary(result)
    titles = _titles(wide_api.plot_parameters(result))
    assert 'Days:Dose' in titles
    assert r'$\sigma_{\text{Days}\text{:}\text{Dose}}$' in titles
    assert _titles(wide_api.plot_ppd(result)) == ['wide', 'narrow']
    plt.close('all')


def test_nuts_refits_an_interaction_fit(wide_api: MetaBeta):
    pytest.importorskip('pymc')
    result = wide_api.sample(
        _interaction_study(), formula=_RANDOM_PRODUCT, n_samples=64, fit_preprocessor=True, seed=0
    )

    nuts = wide_api.nuts(result, **_NUTS_SMALL)

    draws = wide_api.posterior_draws(nuts)
    assert list(draws.columns[:4]) == ['Intercept', 'Days', 'Dose', 'Days:Dose']
    assert len(draws) == 100


def test_warmup_from_an_interaction_formula_alone_runs(wide_api: MetaBeta):
    _, caught = _warnings_of(lambda: wide_api.warmup(formula='y ~ a*b + (a*b | g)'))

    assert [str(w.message) for w in caught] == []


def test_a_saved_preprocessor_gives_the_fit_a_fresh_one_gives(api: MetaBeta, tmp_path: Path):
    df = _interaction_study()[['Reaction', 'Days', 'Dose', 'Subject']]
    path = tmp_path / 'preprocessor.joblib'
    DataPreprocessor(group_name='subject').fit(df.rename(columns={'Reaction': 'y'})).save(path)
    kwargs = dict(formula='Reaction ~ Days*Dose + (1 | Subject)', n_samples=8, seed=0)

    fresh = api.sample(df, fit_preprocessor=True, **kwargs)
    saved = api.sample(df, preprocessor=path, **kwargs)

    assert saved.param_names == fresh.param_names
    _assert_same_scale_info(saved.scale_info, fresh.scale_info)
    assert torch.equal(saved.proposal.ffx, fresh.proposal.ffx)


@pytest.mark.parametrize('interaction', ['a:b', 'a*b'])
def test_product_of_two_dummies_raises_with_the_product_column_workaround(
    api: MetaBeta, interaction: str
):
    rng = np.random.default_rng(1)
    df = _sleepstudy(a=(rng.random(120) < 0.5) * 1.0, b=(rng.random(120) < 0.5) * 1.0)

    with pytest.raises(NotImplementedError) as error:
        api.sample(
            df,
            formula=f'Reaction ~ a + b + {interaction} + (1 | Subject)',
            n_samples=8,
            fit_preprocessor=True,
        )

    assert 'a:b' in str(error.value)
    assert "df['a_b'] = (df['a'] - df['a'].mean()) * (df['b'] - df['b'].mean())" in str(error.value)
    df['a_b'] = (df['a'] - df['a'].mean()) * (df['b'] - df['b'].mean())
    result = api.sample(
        df, formula='Reaction ~ a + b + a_b + (1 | Subject)', n_samples=8, fit_preprocessor=True
    )
    assert result.param_names['ffx'] == ['Intercept', 'a', 'b', 'a_b']


# ----------------------------------------------------------------------------------------
# Priors in the data's units
# ----------------------------------------------------------------------------------------


def _prior_params(result, key: str, names: list[str] | None = None) -> np.ndarray:
    """A result's prior array on the standardized scale, by parameter name if given."""
    values = np.asarray(result.prior_params[key][0], dtype=float)
    if names is None:
        return values
    order = result.param_names['ffx' if key.endswith('ffx') else 'sigma_rfx']
    return values[[order.index(name) for name in names]]


def test_original_priors_reach_the_model_divided_by_the_data_units(api: MetaBeta):
    df = _sleepstudy()
    priors = {
        'fixed': {'Days': {'nu': 5.0, 'tau': 2.0}},
        'random_sd': {'Days': {'tau': 3.0}},
        'sigma_eps': {'tau': 20.0},
        'corr_rfx': {'eta': 2.0},
    }
    result = api.sample(
        df,
        formula='Reaction ~ Days + (Days | Subject)',
        priors=priors,
        prior_scale='original',
        n_samples=8,
    )

    # a slope and a random slope's SD in Reaction per day are s_Days / s_Reaction times theirs
    # on the standardized scale; σ_Residual is in Reaction, and η has no units
    factor = df['Days'].std(ddof=0) / df['Reaction'].std(ddof=0)
    assert _prior_params(result, 'nu_ffx', ['Days']) == pytest.approx([5.0 * factor])
    assert _prior_params(result, 'tau_ffx', ['Days']) == pytest.approx([2.0 * factor])
    assert _prior_params(result, 'tau_rfx', ['Days']) == pytest.approx([3.0 * factor])
    assert float(result.prior_params['tau_eps'][0]) == pytest.approx(
        20.0 / df['Reaction'].std(ddof=0)
    )
    assert float(result.prior_params['eta_rfx'][0]) == pytest.approx(2.0)


def _z(column: pd.Series) -> np.ndarray:
    return ((column - column.mean()) / column.std(ddof=0)).to_numpy()


def test_original_priors_on_a_product_a_dummy_and_an_exponential_sd(wide_api: MetaBeta):
    df = _interaction_study()
    priors = {
        'fixed': {'Days:Dose': {'tau': 4.0}, 'Diet_low': {'nu': 10.0, 'tau': 6.0}},
        'random_sd': {'family': 'exponential', 'Days': {'tau': 3.0}},
    }
    result = wide_api.sample(
        df,
        formula='Reaction ~ Days*Dose + Diet + (Days | Subject)',
        priors=priors,
        prior_scale='original',
        n_samples=8,
    )

    # the product's column is (z_Days z_Dose - m) / s, so its coefficient per day and dose is
    # s_Reaction / (s s_Days s_Dose) times the model's; a dummy's is s_Reaction times the model's
    sd_y = df['Reaction'].std(ddof=0)
    s = (_z(df['Days']) * _z(df['Dose'])).std()
    product = sd_y / (s * df['Days'].std(ddof=0) * df['Dose'].std(ddof=0))
    assert _prior_params(result, 'tau_ffx', ['Days:Dose']) == pytest.approx([4.0 / product])
    assert _prior_params(result, 'nu_ffx', ['Diet_low']) == pytest.approx([10.0 / sd_y])
    assert _prior_params(result, 'tau_ffx', ['Diet_low']) == pytest.approx([6.0 / sd_y])
    assert _prior_params(result, 'tau_rfx', ['Days']) == pytest.approx(
        [3.0 * df['Days'].std(ddof=0) / sd_y]
    )
    assert int(result.prior_params['family_sigma_rfx'][0]) == 2  # exponential


def test_original_priors_on_the_intercept_and_a_main_effect_apply_at_the_means(wide_api: MetaBeta):
    df = _interaction_study()
    priors = {'fixed': {'Intercept': {'nu': 300.0, 'tau': 50.0}, 'Days': {'nu': 10.0, 'tau': 5.0}}}
    result = wide_api.sample(
        df,
        formula='Reaction ~ Days*Dose + Diet + (1 | Subject)',
        priors=priors,
        prior_scale='original',
        n_samples=8,
    )

    # the model's intercept is the mean response at mean Days and Dose with the Diet dummies at
    # 0, and its Days slope the one at mean Dose: the priors apply there
    y_mean, sd_y, s_days = df['Reaction'].mean(), df['Reaction'].std(ddof=0), df['Days'].std(ddof=0)
    nu = _prior_params(result, 'nu_ffx', ['Intercept', 'Days'])
    tau = _prior_params(result, 'tau_ffx', ['Intercept', 'Days'])
    assert nu == pytest.approx([(300.0 - y_mean) / sd_y, 10.0 * s_days / sd_y])
    assert tau == pytest.approx([50.0 / sd_y, 5.0 * s_days / sd_y])


def test_each_of_several_original_priors_keeps_its_own_values(api: MetaBeta):
    df = _sleepstudy()
    priors = {
        'tight': {'fixed': {'Days': {'tau': 1.0}}, 'random_sd': {'Days': {'tau': 2.0}}},
        'default': None,
        'wide': {'fixed': {'Days': {'nu': 5.0, 'tau': 20.0}}, 'sigma_eps': {'tau': 40.0}},
    }
    formula = 'Reaction ~ Days + (Days | Subject)'
    call = dict(formula=formula, prior_scale='original', n_samples=8)
    together = api.sample(df, priors=priors, **call)

    for row, prior in enumerate(priors.values()):
        alone = api.sample(df, priors=prior, **call)
        for key, values in alone.prior_params.items():
            assert together.prior_params[key][row] == pytest.approx(values[0]), key


@pytest.mark.parametrize('stage', ['dataset', 'batch'])
def test_original_priors_need_data_with_its_units(api: MetaBeta, stage: str):
    prepared = api.prepare_data(_sleepstudy(), formula=_FORMULA, stage=stage)

    with pytest.raises(ValueError, match="prior_scale='original' needs a DataFrame"):
        api.sample(prepared, prior_scale='original', n_samples=8)
    with pytest.raises(ValueError, match="prior_scale must be 'standardized' or 'original'"):
        api.sample(_sleepstudy(), formula=_FORMULA, prior_scale='data', n_samples=8)


_PRIOR_COLUMNS = ['prior', 'parameter', 'family', 'location', 'scale', 'df', 'eta', 'at']


def test_prior_table_lists_every_default_in_the_data_units_before_a_fit(wide_api: MetaBeta):
    df = _interaction_study()

    table = wide_api.prior_table(df, formula='Reaction ~ Days*Dose + Diet + (Days | Subject)')

    # the defaults are N(0, 2.5), HN(2.5), HT₅(1) and LKJ(1) on the standardized scale, each on
    # the model's parameter, so the intercept and the main effects of the product apply at the
    # means of the predictors they are centered at, and so do σ_Intercept and the correlation
    y_mean, sd_y = df['Reaction'].mean(), df['Reaction'].std(ddof=0)
    s_days, s_dose = df['Days'].std(ddof=0), df['Dose'].std(ddof=0)
    product = sd_y / ((_z(df['Days']) * _z(df['Dose'])).std() * s_days * s_dose)
    nan = float('nan')
    expected = pd.DataFrame(
        [
            (0, 'Intercept', 'normal', y_mean, 2.5 * sd_y, nan, nan, 'mean Days, Dose'),
            (0, 'Days', 'normal', 0.0, 2.5 * sd_y / s_days, nan, nan, 'mean Dose'),
            (0, 'Dose', 'normal', 0.0, 2.5 * sd_y / s_dose, nan, nan, 'mean Days'),
            (0, 'Diet_high', 'normal', 0.0, 2.5 * sd_y, nan, nan, ''),
            (0, 'Diet_low', 'normal', 0.0, 2.5 * sd_y, nan, nan, ''),
            (0, 'Days:Dose', 'normal', 0.0, 2.5 * product, nan, nan, ''),
            (0, 'σ_Intercept', 'halfnormal', 0.0, 2.5 * sd_y, nan, nan, 'mean Days'),
            (0, 'σ_Days', 'halfnormal', 0.0, 2.5 * sd_y / s_days, nan, nan, ''),
            (0, 'σ_Residual', 'halfstudent', 0.0, sd_y, 5.0, nan, ''),
            (0, 'Corr(Intercept, Days)', 'lkj', nan, nan, nan, 1.0, 'mean Days'),
        ],
        columns=_PRIOR_COLUMNS,
    )
    pd.testing.assert_frame_equal(table, expected, check_dtype=False, rtol=1e-9)


def test_prior_table_values_passed_back_give_the_model_the_same_priors(wide_api: MetaBeta):
    df = _interaction_study()
    formula = 'Reaction ~ Days*Dose + Diet + (Days | Subject)'
    table = wide_api.prior_table(df, formula=formula).set_index('parameter')

    ffx = ['Intercept', 'Days', 'Dose', 'Diet_high', 'Diet_low', 'Days:Dose']
    priors = {
        'fixed': {name: {'nu': table.location[name], 'tau': table.scale[name]} for name in ffx},
        'random_sd': {name: {'tau': table.scale[f'σ_{name}']} for name in ('Intercept', 'Days')},
        'sigma_eps': {'tau': table.scale['σ_Residual']},
        'corr_rfx': {'eta': table.eta['Corr(Intercept, Days)']},
    }
    passed = wide_api.prepare_data(
        df, formula=formula, priors=priors, prior_scale='original', stage='dataset'
    )
    default = wide_api.prepare_data(df, formula=formula, stage='dataset')

    for key in ('nu_ffx', 'tau_ffx', 'tau_rfx', 'tau_eps', 'eta_rfx'):
        np.testing.assert_allclose(passed[key], default[key], rtol=1e-12, atol=1e-12, err_msg=key)


def _prior_line(row) -> str:
    """The summary's prior line for one row of prior_table."""
    note = f' at {row.at}' if row.at else ''
    if row.family == 'lkj':
        return f'  Corr ~ LKJ({row.eta:.2g}){note}'
    symbol = {'normal': 'N', 'student': 't₅', 'halfnormal': 'HN', 'halfstudent': 'HT₅'}
    if row.parameter.startswith('σ_'):
        return f'  {row.parameter} ~ {symbol[row.family]}({row.scale:.4g}){note}'
    loc = f'{row.location:.4g}' if abs(row.location) > 1e-9 else '0'
    return f'  {row.parameter} ~ {symbol[row.family]}({loc}, {row.scale:.4g}){note}'


@pytest.mark.parametrize('family', ['student', 'normal'])
def test_prior_table_agrees_with_the_summary_of_a_fit(wide_api: MetaBeta, family: str):
    df = _interaction_study()
    kwargs = dict(
        formula='Reaction ~ Days*Dose + Diet + (Days | Subject)',
        priors={'fixed': {'family': family, 'Days': {'nu': 10.0, 'tau': 5.0}}},
        prior_scale='original',
    )

    table = wide_api.prior_table(df, **kwargs)
    lines = wide_api.posterior_summary(wide_api.sample(df, n_samples=8, **kwargs)).splitlines()

    # a normal prior on the intercept or a product's main effect is pushed to the predictors at 0
    # in the summary, so only the table states it at their means
    rows = (
        table if family == 'student' else table[table['at'].eq('') | table['family'].ne('normal')]
    )
    assert len(rows) == {'student': 10, 'normal': 7}[family]
    for row in rows.itertuples():
        assert _prior_line(row) in lines
    assert table.loc[table['parameter'].eq('Days'), ['location', 'scale']].values.tolist() == [
        [10.0, 5.0]
    ]


def test_sample_documents_priors_in_the_data_units_and_where_they_apply():
    doc = ' '.join(inspect.getdoc(MetaBeta.sample).split())

    assert "``prior_scale='original'``" in doc and '``prior_table``' in doc
    assert 'the response at the means with dummies at 0' in doc
    assert 'the slope at the mean of ``b``' in doc
    assert "the random intercept's SD and the correlations hold at the means" in doc


# ----------------------------------------------------------------------------------------
# Predictions and log-likelihood
# ----------------------------------------------------------------------------------------


def _shuffled(df: pd.DataFrame) -> pd.DataFrame:
    """The rows out of group order, as a user's data may come."""
    return df.sample(frac=1.0, random_state=0)


def _original_predictor(api: MetaBeta, result, df: pd.DataFrame, group: str) -> np.ndarray:
    """(S, n) linear predictors of df's rows from the raw columns and the draws in the data's
    units: the fixed effects plus, per row, its group's deviation on each random term."""
    names, terms = result.param_names['ffx'], result.param_names['sigma_rfx']
    draws = api.posterior_draws(result)
    coef = api.group_draws(result)
    X = np.column_stack([_raw_column(df, name) for name in names])  # (n, d)
    Z = np.column_stack([_raw_column(df, term) for term in terms])  # (n, q)
    linear = X @ draws[names].to_numpy(dtype=float).T  # (n, S)
    for label in result.group_names:
        rows = (df[group] == label).to_numpy()
        deviation = coef[label][terms].to_numpy(dtype=float) - draws[terms].to_numpy(dtype=float)
        linear[rows] += Z[rows] @ deviation.T
    return linear.T


def test_linear_predictor_is_the_raw_design_times_the_draws_plus_the_group_effects(api: MetaBeta):
    df = _shuffled(_interaction_study())
    # the random slope on Days puts it first in the model's layout, before Dose
    result = api.sample(df, formula='Reaction ~ Dose*Days + (1 + Days | Subject)', n_samples=64)

    linear = api.predict(result, kind='linear')

    assert list(linear.columns) == list(df.index)
    np.testing.assert_allclose(
        linear.to_numpy(), _original_predictor(api, result, df, 'Subject'), rtol=1e-4
    )


@pytest.fixture(scope='module')
def bernoulli_api(tmp_path_factory: pytest.TempPathFactory) -> MetaBeta:
    path: Path = tmp_path_factory.mktemp('api-bernoulli') / 'joint.pt'
    torch.manual_seed(0)
    _write_tiny_approximator_checkpoint(
        path, max_d=4, max_q=2, likelihood_family=1, analytical_refinement='light'
    )
    return MetaBeta(path, warmup=False)


# each family's checkpoint and response, with a random slope
_FAMILY_FITS = {
    'gaussian': ('api', 'Reaction ~ Days + (1 + Days | Subject)'),
    'bernoulli': ('bernoulli_api', 'Slow ~ Days + (1 + Days | Subject)'),
    'poisson': ('poisson_api', 'Count ~ Days + (1 + Days | Subject)'),
}


def _family_fit(
    request: pytest.FixtureRequest, family: str
) -> tuple[MetaBeta, object, pd.DataFrame]:
    """A family's fit of sleepstudy with a binary Slow and a Count, rows out of group order."""
    df = _sleepstudy()
    rng = np.random.default_rng(1)
    df['Slow'] = (df['Reaction'] > df['Reaction'].median()).astype(float)
    df['Count'] = rng.poisson(np.exp(0.5 + 0.1 * df['Days']))
    df = _shuffled(df)
    name, formula = _FAMILY_FITS[family]
    api = request.getfixturevalue(name)
    return api, api.sample(df, formula=formula, n_samples=64, seed=0), df


@pytest.mark.parametrize(
    ('family', 'inverse_link'),
    [('gaussian', lambda eta: eta), ('bernoulli', special.expit), ('poisson', np.exp)],
)
def test_mean_is_the_inverse_link_of_the_linear_predictor(
    request: pytest.FixtureRequest, family: str, inverse_link
):
    api, result, _ = _family_fit(request, family)

    linear = api.predict(result, kind='linear')
    mean = api.predict(result, kind='mean')

    np.testing.assert_allclose(mean.to_numpy(), inverse_link(linear.to_numpy()), rtol=1e-5)


@pytest.mark.parametrize('family', ['gaussian', 'bernoulli', 'poisson'])
def test_response_draws_from_the_family_at_the_mean_under_the_seed(
    request: pytest.FixtureRequest, family: str
):
    api, result, _ = _family_fit(request, family)

    response = api.predict(result, seed=1)

    assert response.equals(api.predict(result, seed=1))
    assert not response.equals(api.predict(result, seed=2))
    mean = api.predict(result, kind='mean').to_numpy()
    sd = {
        'gaussian': lambda: api.posterior_draws(result)[['σ_Residual']].to_numpy(),
        'bernoulli': lambda: np.sqrt(mean * (1 - mean)),
        'poisson': lambda: np.sqrt(mean),
    }[family]()
    z = (response.to_numpy() - mean) / sd  # (S, n)
    assert abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.1
    if family != 'gaussian':
        assert np.isin(response.to_numpy(), np.arange(2 if family == 'bernoulli' else 1000)).all()


@pytest.mark.parametrize('family', ['gaussian', 'bernoulli', 'poisson'])
def test_log_lik_is_the_family_log_density_at_the_response_in_its_units(
    request: pytest.FixtureRequest, family: str
):
    api, result, df = _family_fit(request, family)
    y = df[_FAMILY_FITS[family][1].split(' ~')[0]].to_numpy(dtype=float)  # (n,)

    log_lik = api.log_lik(result)

    mean = api.predict(result, kind='mean').to_numpy()
    expected = {
        'gaussian': lambda: stats.norm.logpdf(
            y, mean, api.posterior_draws(result)[['σ_Residual']].to_numpy()
        ),
        'bernoulli': lambda: stats.bernoulli.logpmf(y, mean),
        'poisson': lambda: stats.poisson.logpmf(y, mean),
    }[family]()
    assert list(log_lik.columns) == list(df.index)
    np.testing.assert_allclose(log_lik.to_numpy(), expected, rtol=1e-4, atol=1e-5)


def test_new_rows_give_what_the_same_rows_give_within_the_fitted_data(wide_api: MetaBeta):
    df = _shuffled(_interaction_study())
    result = wide_api.sample(
        df, formula='Reaction ~ Dose*Days + Diet + (1 + Days | Subject)', n_samples=64
    )
    # a subset in another order and without one subject, so its group codes are not the fit's
    new = df[df['Subject'] != 's0'].sample(n=30, random_state=1)

    for call in (functools.partial(wide_api.predict, kind='linear'), wide_api.log_lik):
        values = call(result, new)

        assert list(values.columns) == list(new.index)
        np.testing.assert_allclose(values.to_numpy(), call(result)[new.index].to_numpy(), rtol=1e-5)


def test_a_new_group_draws_its_effects_and_random_false_drops_every_groups(api: MetaBeta):
    df = _shuffled(_sleepstudy())
    result = api.sample(df, formula='Reaction ~ Days + (1 | Subject)', n_samples=256, seed=0)
    new = df[df['Subject'] == 's0'].assign(Subject='new')

    linear = api.predict(result, new, kind='linear', seed=0).to_numpy()  # (S, n_new)
    fixed = api.predict(result, new, kind='linear', random=False).to_numpy()

    # one draw of the new group's intercept per posterior draw, from N(0, σ²) of that draw
    effect = linear - fixed
    np.testing.assert_allclose(effect, effect[:, :1].repeat(effect.shape[1], 1), atol=1e-3)
    z = effect[:, 0] / api.posterior_draws(result)['σ_Intercept'].to_numpy()
    assert abs(np.mean(z**2) - 1) < 0.35
    draws = api.posterior_draws(result)[['Intercept', 'Days']].to_numpy(dtype=float)
    np.testing.assert_allclose(
        api.predict(result, kind='linear', random=False).to_numpy(),
        draws @ np.column_stack([np.ones(len(df)), df['Days']]).T,
        rtol=1e-4,
    )


def test_a_level_the_fit_did_not_see_raises_naming_it(wide_api: MetaBeta):
    df = _interaction_study()
    result = wide_api.sample(df, formula='Reaction ~ Days + Diet + (1 | Subject)', n_samples=8)

    with pytest.raises(ValueError, match=r"level\(s\) the fit did not see: \['extreme'\]"):
        wide_api.predict(result, df.head(3).assign(Diet=['none', 'extreme', 'low']))


@pytest.mark.parametrize(
    'drop', [lambda df: df.drop(columns='Reaction'), lambda df: df.assign(Reaction=np.nan)]
)
def test_log_lik_without_the_response_raises(api: MetaBeta, drop):
    df = _sleepstudy()
    result = api.sample(df, formula='Reaction ~ Days + (1 | Subject)', n_samples=8)

    with pytest.raises(ValueError, match='log_lik needs the response Reaction in every row'):
        api.log_lik(result, drop(df.head(5)))


def test_a_missing_value_in_new_rows_takes_its_groups_fitted_median(api: MetaBeta):
    df = _sleepstudy()
    df['Dose'] = df['Subject'].str[1:].astype(float) + np.random.default_rng(2).normal(0, 0.1, 120)
    df.loc[55, 'Dose'] = np.nan  # subject s5
    result = api.sample(df, formula='Reaction ~ Days + Dose + (1 | Subject)', n_samples=8)
    # without s0, the new rows' group codes are not the fit's
    new = df[df['Subject'] != 's0']

    np.testing.assert_allclose(
        api.predict(result, new, kind='linear')[55],
        api.predict(result, kind='linear')[55],
        rtol=1e-5,
    )


def test_a_result_of_a_batch_scores_its_own_rows_and_refuses_new_data(api: MetaBeta):
    df = _sleepstudy()
    batch = api.prepare_data(df, formula='Reaction ~ Days + (1 | Subject)')
    result = api.sample(batch, n_samples=8)

    assert api.predict(result).shape == (8, len(df))
    assert api.log_lik(result).shape == (8, len(df))
    with pytest.raises(ValueError, match='new data need a result of a DataFrame call'):
        api.predict(result, df)


def test_predict_and_log_lik_document_the_kinds_new_groups_and_units():
    predict = ' '.join(inspect.getdoc(MetaBeta.predict).split())
    log_lik = ' '.join(inspect.getdoc(MetaBeta.log_lik).split())

    assert all(f"``'{kind}'``" in predict for kind in ('linear', 'mean', 'response'))
    for doc in (predict, log_lik):
        assert 'a group the fit did not see draws its effects from N(0, Σ)' in doc
        assert "in the data's units" in doc
    assert '-log s_y' in log_lik
