"""The calls R-package/R/python.R makes into metabeta, so that a change that breaks the R package
fails here first: it builds a model dataset, routes it, samples it and reads the fields below."""

from pathlib import Path

import numpy as np
import pytest
import torch

from metabeta.models.api import Api
from metabeta.posthoc import metropolis
from metabeta.utils.api import coercePriors, padModelDataset
from test_router import _write_tiny_approximator_checkpoint


@pytest.fixture(scope='module')
def api(tmp_path_factory: pytest.TempPathFactory) -> Api:
    path: Path = tmp_path_factory.mktemp('r-bridge') / 'joint.pt'
    torch.manual_seed(0)
    _write_tiny_approximator_checkpoint(
        path, max_d=4, max_q=2, likelihood_family=0, analytical_refinement='light'
    )
    return Api(path, warmup=False)


def _modelDataset(api: Api, m: int, n_i: int) -> dict[str, np.ndarray]:
    """What model_dataset() in python.R builds: a standardized design with the random slope
    first, rows ordered by group, placeholder generating parameters, padded to the submodel."""
    rng = np.random.default_rng(0)
    d, q, n = 2, 2, m * n_i
    X = np.column_stack([np.ones(n), rng.standard_normal(n)])  # (n, d)
    groups = np.repeat(np.arange(m), n_i)
    hyper = {
        'nu_ffx': np.zeros(d),
        'tau_ffx': np.ones(d),
        'family_ffx': 0,
        'tau_rfx': np.ones(q),
        'family_sigma_rfx': 0,
        'eta_rfx': 1.0,
        'tau_eps': 1.0,
        'family_sigma_eps': 0,
    }
    dataset = {
        'X': X,
        'Z': X[:, :q].copy(),
        'y': rng.standard_normal(n),
        'groups': groups,
        'd': np.array(d),
        'q': np.array(q),
        'n': np.array(n),
        'm': np.array(m),
        'ns': np.bincount(groups, minlength=m),
        'sd_y': np.array(1.0),
        'ffx': np.zeros(d),
        'sigma_rfx': np.ones(q),
        'corr_rfx': np.eye(q),
        'rfx': np.zeros((m, q)),
        'sigma_eps': np.array(1.0),
        **coercePriors(hyper, d=d, q=q, likelihood_family=0),
    }
    model = api.model(api.route(dataset)[0])
    return padModelDataset(dataset, max_d=model.d_ffx, max_q=model.d_rfx)


@pytest.mark.filterwarnings('ignore::UserWarning')  # python.R silences them too
def test_sample_returns_the_fields_the_r_bridge_reads(api: Api):
    m, n_samples = 12, 200
    result = api.sample(
        _modelDataset(api, m=m, n_i=10),
        n_samples=n_samples,
        refine=True,
        random_walk=False,
        evidence=True,
        seed=1,
    )
    p = result.proposal
    assert p.ffx.shape[:2] == (1, n_samples)
    assert p.sigma_rfx.shape[:2] == (1, n_samples)
    assert p.rfx.shape[:3] == (1, m, n_samples)
    assert p.corr_rfx.shape[:2] == (1, n_samples)
    assert p.sigma_eps.shape == (1, n_samples)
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
    assert read <= set(result.safeguards)
    assert {'log_evidence', 'psis_k', 'pool_psis_k'} <= set(result.evidence)


def test_the_imh_constants_the_r_bridge_assumes():
    # IMH_CHAINS in python.R; brm() labels the draws chain by chain
    assert metropolis.IMH_N_CHAINS == 4
    assert isinstance(metropolis.IMH_BURNIN, int)


def test_a_dataset_outside_the_limits_raises_the_message_the_r_bridge_parses(api: Api):
    with pytest.raises(ValueError, match="outside the checkpoint's limits: "):
        _modelDataset(api, m=2, n_i=10)
