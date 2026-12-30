"""The calls R-package/R/python.R makes into metabeta, so that a change that breaks the R package
fails here first: brm() hands MetaBeta.sample a DataFrame with priors in the data's units, reads the
draws back by name, and lists the preprocessing audit and the prior table."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from metabeta.models.api import MetaBeta
from metabeta.posthoc import metropolis
from test_router import _write_tiny_approximator_checkpoint

# what brm() hands Python for y ~ x * dose + diet + (x | g) with brms priors on a slope, a random
# slope's SD, sigma and the correlation; the family as its code
FORMULA = 'Reaction ~ Days*Dose + Diet + (Days | Subject)'
PRIORS = {
    'fixed': {'family': 'student', 'Days': {'nu': 10.0, 'tau': 5.0}},
    'random_sd': {'Days': {'tau': 3.0}},
    'sigma_eps': {'tau': 20.0},
    'corr_rfx': {'eta': 2.0},
}
N_SAMPLES = 200


@pytest.fixture(scope='module')
def api(tmp_path_factory: pytest.TempPathFactory) -> MetaBeta:
    path: Path = tmp_path_factory.mktemp('r-bridge') / 'joint.pt'
    torch.manual_seed(0)
    _write_tiny_approximator_checkpoint(
        path, max_d=8, max_q=2, likelihood_family=0, analytical_refinement='light'
    )
    return MetaBeta(path, warmup=False)


def _study(m: int = 12, n_i: int = 10, seed: int = 0) -> pd.DataFrame:
    """sleepstudy with a Dose and a Diet whose levels R passes as they are, one with a space."""
    rng = np.random.default_rng(seed)
    n = m * n_i
    days = np.tile(np.arange(n_i, dtype=float), m)
    reaction = 250 + 10 * days + np.repeat(rng.normal(0, 25, m), n_i) + rng.normal(0, 25, n)
    return pd.DataFrame(
        {
            'Reaction': reaction,
            'Days': days,
            'Dose': rng.normal(2.0, 0.5, n),
            'Diet': rng.choice(['none', 'low fat', 'high'], size=n, p=[0.5, 0.25, 0.25]),
            'Subject': np.repeat([f's{i:02d}' for i in range(m)], n_i),
        }
    )


@pytest.fixture(scope='module')
def fit(api: MetaBeta):
    return api.sample(
        _study(),
        formula=FORMULA,
        priors=PRIORS,
        prior_scale='original',
        likelihood_family=0,
        n_samples=N_SAMPLES,
        refine=True,
        random_walk=False,
        evidence=True,
        seed=1,
    )


@pytest.mark.filterwarnings('ignore::UserWarning')  # python.R silences them too
def test_sample_on_a_dataframe_returns_the_safeguards_and_evidence_the_r_bridge_reads(fit):
    read = {
        'accept_rate',
        'accept_flag',
        'suggested_n_samples',
        'ess_min',
        'ess_flag',
        'random_walk_ran',
        'map_z',
        'map_z_flag',
        'prior_flag',
        'prior_outside',
        'size_flag',
        'size_outside',
    }
    assert read <= set(fit.safeguards)
    assert {'log_evidence', 'psis_k', 'pool_psis_k'} <= set(fit.evidence)


@pytest.mark.filterwarnings('ignore::UserWarning')
def test_a_list_of_datasets_under_importance_sampling_gives_one_result_each_and_none_if_skipped(
    api: MetaBeta,
):
    trials = [_study(seed=1), _study(m=2), _study(m=8, seed=2)]
    results = api.sample(
        trials,
        formula=FORMULA,
        priors=PRIORS,
        prior_scale='original',
        likelihood_family=0,
        n_samples=N_SAMPLES,
        refine='is',
        random_walk=False,
        evidence=True,
        seed=1,
    )

    assert isinstance(results, list) and results[1] is None  # two groups are too few
    for result, m in ((results[0], 12), (results[2], 8)):
        # R tells the correction by the keys, and takes the Pareto k in place of the acceptance
        assert {'psis_k', 'psis_fallback', 'map_z', 'map_z_flag'} <= set(result.safeguards)
        assert 'accept_rate' not in result.safeguards
        assert result.evidence['log_evidence'].shape == (1,)
        assert len(api.posterior_draws(result)) == N_SAMPLES
        assert api.group_draws(result).shape == (N_SAMPLES, 2 * m)
        assert api.predict(result, None, kind='mean', random=True, seed=2).shape[1] == 10 * m


@pytest.mark.filterwarnings('ignore::UserWarning')
def test_a_list_of_priors_gives_one_result_whose_rows_follow_the_list(api: MetaBeta):
    tight = {'fixed': {'family': 'normal', 'Days': {'nu': 0.0, 'tau': 0.01}}}
    # R sends the priors without their names, and an empty one for the defaults
    priors = [PRIORS, {}, tight]
    result = api.sample(
        _study(),
        formula=FORMULA,
        priors=priors,
        prior_scale='original',
        likelihood_family=0,
        n_samples=N_SAMPLES,
        refine=True,
        random_walk=False,
        evidence=True,
        seed=1,
    )

    per_row = {'accept_rate', 'accept_flag', 'ess_min', 'ess_flag', 'map_z_flag', 'prior_outside'}
    assert all(len(result.safeguards[key]) == 3 for key in per_row)
    assert all(np.ndim(v) == 0 or len(v) == 3 for v in result.safeguards.values())
    assert len(result.evidence['log_evidence']) == 3
    draws = [api.posterior_draws(result, prior_id=row) for row in range(3)]
    assert all(list(d.columns) == list(draws[0].columns) for d in draws)
    assert not draws[0].equals(draws[1])
    groups = [api.group_draws(result, prior_id=row) for row in range(3)]
    assert groups[1].shape == groups[0].shape and not groups[0].equals(groups[1])
    table = api.prior_table(
        _study(), formula=FORMULA, priors=priors, prior_scale='original', likelihood_family=0
    )
    days = table[table.parameter == 'Days'].set_index('prior')
    assert list(days.index) == [0, 1, 2]
    assert days.loc[0, 'scale'] == pytest.approx(5.0) and days.loc[2, 'scale'] == pytest.approx(
        0.01
    )


@pytest.mark.filterwarnings('ignore::UserWarning')
def test_posterior_draws_name_every_parameter_as_r_renames_it(api: MetaBeta, fit):
    draws = api.posterior_draws(fit)

    # R respells these as b_*, sd_Subject__*, sigma and cor_Subject__*__*
    assert list(draws.columns) == [
        'Intercept',
        'Days',
        'Dose',
        'Diet_high',
        'Diet_low fat',
        'Days:Dose',
        'σ_Intercept',
        'σ_Days',
        'σ_Residual',
        'Corr(Intercept, Days)',
    ]
    assert len(draws) == N_SAMPLES


@pytest.mark.filterwarnings('ignore::UserWarning')
def test_group_draws_hold_each_groups_coefficients_by_group_and_term(api: MetaBeta, fit):
    groups = api.group_draws(fit)

    # R subtracts the fixed effect to get r_Subject[level,term]
    assert groups.columns.names == ['group', 'term']
    assert list(groups.columns.get_level_values('group').unique()) == [
        f's{i:02d}' for i in range(12)
    ]
    assert list(groups.columns.get_level_values('term').unique()) == ['Intercept', 'Days']
    assert len(groups) == N_SAMPLES


@pytest.mark.filterwarnings('ignore::UserWarning')
@pytest.mark.parametrize('kind', ['linear', 'mean', 'response'])
def test_predict_on_the_fitted_data_gives_each_draw_of_each_row_by_its_position(
    api: MetaBeta, fit, kind: str
):
    draws = api.predict(fit, None, kind=kind, random=True, seed=2)

    # R reads the columns as the 0-based positions of its rows
    assert draws.shape == (N_SAMPLES, 120)
    assert list(draws.columns) == list(range(120))


@pytest.mark.filterwarnings('ignore::UserWarning')
def test_predict_and_loglik_take_new_rows_with_a_new_subject_in_their_order(api: MetaBeta, fit):
    new = _study().iloc[[13, 2, 40]].reset_index(drop=True)  # R resets its row names
    new.loc[2, 'Subject'] = 'new'
    unseen = new.assign(Subject='new')

    epred = api.predict(fit, new, kind='mean', random=True, seed=2)
    loglik = api.log_lik(fit, new, random=True, seed=2)
    fixed = api.predict(fit, new, kind='linear', random=False, seed=2)

    assert list(epred.columns) == list(loglik.columns) == [0, 1, 2]
    assert loglik.shape == (N_SAMPLES, 3) and np.isfinite(loglik.to_numpy()).all()
    # random=False leaves the group effects out, so the subject does not matter
    np.testing.assert_allclose(fixed, api.predict(fit, unseen, kind='linear', random=False, seed=2))


def test_prior_table_lists_every_prior_in_the_data_units(api: MetaBeta):
    table = api.prior_table(
        _study(), formula=FORMULA, priors=PRIORS, prior_scale='original', likelihood_family=0
    )

    assert list(table.columns) == [
        'prior',
        'parameter',
        'family',
        'location',
        'scale',
        'df',
        'eta',
        'at',
    ]
    days = table.set_index('parameter').loc['Days']
    assert (days.family, days.location, days.scale, days.df) == ('student', 10.0, 5.0, 5.0)
    assert list(table.parameter) == [
        'Intercept',
        'Days',
        'Dose',
        'Diet_high',
        'Diet_low fat',
        'Days:Dose',
        'σ_Intercept',
        'σ_Days',
        'σ_Residual',
        'Corr(Intercept, Days)',
    ]


def test_the_dry_run_audit_names_the_columns_it_changes(api: MetaBeta):
    df = _study()
    df.loc[3, 'Dose'] = np.nan
    df.loc[5, 'Dose'] = 40.0  # far beyond the mean + 4 SD
    df['Cohort'] = [f'c{i % 12}' if i < 24 else 'c0' for i in range(len(df))]  # 12 levels

    report = api.prepare_data(
        df,
        formula='Reaction ~ Days + Dose + Cohort + (1 | Subject)',
        likelihood_family=0,
        dry_run=True,
    )

    # the audit names the columns in lower case, which R matches to its own
    assert 'dose' in report.imputed_columns
    assert 'dose' in report.winsorized_columns
    assert 'cohort' in report.lumped_categories
    for field in (
        'count_transformed_columns',
        'dropped_heavy_missing',
        'dropped_near_constant',
        'dropped_correlated',
        'dropped_rare_category_rows',
        'dropped_nonfinite_y_rows',
        'dropped_missing_group_rows',
    ):
        assert hasattr(report, field)


def test_the_imh_constants_the_r_bridge_assumes():
    # IMH_CHAINS in python.R; brm() labels the draws chain by chain
    assert metropolis.IMH_N_CHAINS == 4
    assert isinstance(metropolis.IMH_BURNIN, int)


def test_a_dataframe_outside_the_limits_raises_the_message_the_r_bridge_parses(api: MetaBeta):
    with pytest.raises(ValueError, match="outside the checkpoint's limits: "):
        api.sample(_study(m=2), formula=FORMULA, likelihood_family=0, n_samples=8)
