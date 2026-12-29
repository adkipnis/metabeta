"""Tests for metabeta/evaluation/scores.py, the adapter to BayesVet."""

import numpy as np
import torch
from bayesvet import prediction
from sklearn.metrics import r2_score
from torch import distributions as D

from metabeta.evaluation import scores
from metabeta.utils.regularization import corr_to_lower
from metabeta.utils.results import Proposal


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _ragged_mask(b: int, m: int, n_max: int, ns: list[int]) -> torch.Tensor:
    """(b, m, n_max) with group j holding ns[j] rows in every dataset."""
    mask_n = torch.zeros(b, m, n_max, dtype=torch.bool)
    for j, n in enumerate(ns):
        mask_n[:, j, :n] = True
    return mask_n


def _proposal(b: int, m: int, s: int, d: int = 2, q: int = 2, seed: int = 0) -> Proposal:
    torch.manual_seed(seed)
    return Proposal(
        {
            'global': {'samples': torch.randn(b, s, d + q + 1).abs()},
            'local': {'samples': torch.randn(b, m, s, q)},
        },
        has_sigma_eps=True,
    )


def _masks(b: int, m: int, d: int = 2, q: int = 2) -> dict[str, torch.Tensor]:
    mask_m = torch.ones(b, m, dtype=torch.bool)
    mask_m[0, -1] = False  # dataset 0 lacks its last group
    mask_q = torch.ones(b, q, dtype=torch.bool)
    return {
        'mask_d': torch.ones(b, d, dtype=torch.bool),
        'mask_q': mask_q,
        'mask_mq': mask_m[..., None] & mask_q[:, None, :],
    }


# ---------------------------------------------------------------------------
# parameters against the ground truth
# ---------------------------------------------------------------------------


def test_corr_rfx_scores_the_active_pairs_of_permuted_slots():
    """With q = 3 of 5 slots active in a permuted order, the active pairs are the three whose
    both slots are active, wherever they sit in corr_to_lower's order."""
    q_max = 5
    qperm = np.array([0, 3, 1, 4, 2])
    mask_q = torch.as_tensor(np.repeat(((np.arange(q_max) < 3)[qperm])[None, :], 2, axis=0))

    corr_true, corr_est = [], []
    for rho, est_rho in ((0.1, 0.15), (0.4, 0.35)):
        for values, out in ((rho, corr_true), (est_rho, corr_est)):
            corr = np.eye(q_max, dtype=np.float32)
            corr[1, 0] = corr[0, 1] = values
            corr[2, 0] = corr[0, 2] = values + 0.1
            corr[2, 1] = corr[1, 2] = values + 0.2
            out.append(corr[np.ix_(qperm, qperm)])

    data = {
        'ffx': torch.zeros(2, 1),
        'sigma_rfx': torch.ones(2, q_max),
        'rfx': torch.zeros(2, 1, q_max),
        'corr_rfx': torch.as_tensor(np.stack(corr_true)),
        'mask_d': torch.ones(2, 1, dtype=torch.bool),
        'mask_q': mask_q,
        'mask_mq': mask_q[:, None, :],
    }
    means = {'corr_rfx': corr_to_lower(torch.as_tensor(np.stack(corr_est)))}
    ranks = {'corr_rfx': torch.full((2, q_max * (q_max - 1) // 2), 0.5, dtype=torch.float64)}

    out = scores.parameter_scores(ranks, means, scores.truths(data))['corr']['corr_rfx']

    active_pairs = [1, 6, 8]
    torch.testing.assert_close(out[active_pairs], torch.ones(3, dtype=torch.float64))
    assert torch.isnan(out[[i for i in range(10) if i not in active_pairs]]).all()


def test_rfx_ranks_pool_groups_and_skip_inactive_ones():
    b, m, s = 3, 4, 64
    proposal = _proposal(b, m, s)
    data = _masks(b, m) | {
        'ffx': torch.zeros(b, 2),
        'sigma_rfx': torch.ones(b, 2),
        'sigma_eps': torch.ones(b),
        'rfx': torch.zeros(b, m, 2),
    }

    ranks = scores.ranks(proposal, data)['rfx']  # (b, m, q)

    assert ranks.shape == (b, m, 2)
    assert torch.isnan(ranks[0, -1]).all()
    assert not torch.isnan(ranks[1:]).any()
    # the ground truth 0 ranks as the share of draws below it
    below = (proposal.rfx[1, 0, :, 0] < 0).double().mean()
    torch.testing.assert_close(ranks[1, 0, 0], below)


def test_stack_pads_each_class_to_the_rows_of_the_random_effects():
    """Two datasets with two groups give four rows, and only the random effects fill the last
    two."""
    nan = float('nan')

    stacked, names = scores.stack(
        {
            'ffx': torch.tensor([[1.0, 2.0], [3.0, nan]]),
            'sigma_rfx': torch.tensor([[4.0], [5.0]]),
            'sigma_eps': torch.tensor([6.0, 7.0]),  # the means carry no parameter axis
            'rfx': torch.tensor([[[8.0], [9.0]], [[10.0], [nan]]]),
        }
    )

    expected = [
        [1.0, 2.0, 4.0, 6.0, 8.0],
        [3.0, nan, 5.0, 7.0, 9.0],
        [nan, nan, nan, nan, 10.0],
        [nan, nan, nan, nan, nan],
    ]
    np.testing.assert_array_equal(stacked, expected)
    assert names == [
        r'$\beta_{0}$',
        r'$\beta_{1}$',
        r'$\sigma_0$',
        r'$\sigma_\epsilon$',
        r'$\alpha_{0}$',
    ]


def test_stack_names_the_correlations_in_the_order_of_their_columns():
    """The correlations of q = 3 random effects, without a σ_ε (a binary outcome)."""
    corr = torch.tensor([[1.0, 0.1, 0.2], [0.1, 1.0, 0.3], [0.2, 0.3, 1.0]])

    stacked, names = scores.stack(
        {
            'sigma_rfx': torch.tensor([[1.0, 2.0, 3.0]]),
            'corr_rfx': corr_to_lower(corr[None]),
            'rfx': torch.zeros(1, 2, 3),
        }
    )

    assert stacked.shape == (2, 9)
    values = dict(zip(names, stacked[0]))
    assert np.isclose(values[r'$\rho_{01}$'], 0.1)
    assert np.isclose(values[r'$\rho_{02}$'], 0.2)
    assert np.isclose(values[r'$\rho_{12}$'], 0.3)
    assert np.isnan(stacked[1, :6]).all()
    assert r'$\sigma_\epsilon$' not in names


# ---------------------------------------------------------------------------
# the posterior predictive against the outcomes
# ---------------------------------------------------------------------------


def test_loo_skips_padded_outcomes():
    """A padded outcome whose log-likelihood is -inf in every draw changes nothing."""
    b, m, n_max, s = 2, 3, 8, 256
    mask_n = _ragged_mask(b, m, n_max, [8, 5, 3])
    torch.manual_seed(2)
    log_p = D.Normal(0.5 * torch.randn(b, m, n_max, s), 0.8).log_prob(
        torch.randn(b, m, n_max, 1)
    )  # (b, m, n, s)
    padded = log_p.masked_fill(~mask_n.unsqueeze(-1), float('-inf'))

    loo_nll, share = scores.loo(padded, mask_n)

    present = log_p.permute(0, 3, 1, 2)[:, :, mask_n[0]].double().numpy()  # (b, s, 16)
    np.testing.assert_allclose(loo_nll.numpy(), prediction.loo(present).nll)
    assert share.shape == (b,)


def test_loo_is_optimistic_on_average():
    """The LOO NLL exceeds the in-sample NLL when the predictive tracks the observed data."""
    torch.manual_seed(42)
    b, m, n, s = 10, 4, 8, 512
    y = torch.randn(b, m, n)
    mask_n = torch.ones(b, m, n, dtype=torch.bool)
    pp = D.Normal(y.unsqueeze(-1) + 0.1 * torch.randn(b, m, n, s), 0.3)
    log_p = pp.log_prob(y.unsqueeze(-1))

    loo_nll, _ = scores.loo(log_p, mask_n)

    assert (loo_nll - scores.nll(log_p, mask_n)).mean() > 0


def test_loo_k_share_is_zero_for_a_diffuse_predictive():
    """Each outcome barely moves a diffuse predictive, so no k̂ exceeds 0.7."""
    torch.manual_seed(7)
    b, m, n, s = 4, 5, 15, 512
    y = torch.randn(b, m, n)
    pp = D.Normal(0.3 * torch.randn(b, m, n, s), 2.0)

    _, share = scores.loo(pp.log_prob(y.unsqueeze(-1)), torch.ones(b, m, n, dtype=torch.bool))

    assert (share == 0).all()


def test_predictive_fit_skips_padded_outcomes():
    b, m, n_max, s = 2, 3, 8, 64
    mask_n = _ragged_mask(b, m, n_max, [8, 5, 3])
    torch.manual_seed(3)
    y = torch.randn(b, m, n_max).masked_fill(~mask_n, 1e6)  # padding that would dominate R²
    pp = D.Normal(y.unsqueeze(-1) + torch.randn(b, m, n_max, s), 1.0)

    fit = scores.predictive_fit(pp, {'y': y, 'mask_n': mask_n}, None, likelihood_family=0)

    means = pp.mean.mean(-1)
    expected = [r2_score(y[i][mask_n[i]].numpy(), means[i][mask_n[i]].numpy()) for i in range(b)]
    np.testing.assert_allclose(fit.numpy(), expected, rtol=1e-6)


def test_predictive_fit_of_an_infinite_draw_is_nan_and_leaves_the_other_datasets():
    b, m, n, s = 3, 2, 5, 40
    torch.manual_seed(0)
    eta = torch.randn(b, m, n, s)
    failed = eta.clone()
    failed[1, 0, 0, 0] = float('inf')
    data = {'y': torch.randn(b, m, n), 'mask_n': torch.ones(b, m, n, dtype=torch.bool)}

    fit = scores.predictive_fit(D.Normal(failed, 1.0), data, None, 0)

    assert torch.isnan(fit).tolist() == [False, True, False]
    expected = scores.predictive_fit(D.Normal(eta, 1.0), data, None, 0)
    torch.testing.assert_close(fit[[0, 2]], expected[[0, 2]])


# ---------------------------------------------------------------------------
# a method against a reference posterior
# ---------------------------------------------------------------------------


def test_agreement_of_a_posterior_with_itself():
    b, m, s = 3, 4, 200
    proposal = _proposal(b, m, s)

    out = scores.agreement(proposal, proposal, _masks(b, m))

    assert set(out) == {'all', 'ffx', 'sigma_rfx', 'sigma_eps', 'rfx'}
    np.testing.assert_allclose(out['all']['r'], 1.0)
    np.testing.assert_allclose(out['all']['sigma_ratio'], 1.0)
    np.testing.assert_allclose(out['all']['w1_distance'], 0.0)
    assert (out['all']['pit_distance'] < 0.01).all()
    assert (out['all']['rank_mad'] < 0.01).all()
    # a single parameter has no r
    assert np.isnan(out['sigma_eps']['r']).all()


def _chains(b: int, m: int, s: int, shift: float, d: int = 2, q: int = 2) -> Proposal:
    """Four chains of s draws each, chain-major, all copies of one chain but the first, which
    is shifted by `shift` in every parameter."""
    one = _proposal(b, m, s, d, q)
    shifts = torch.tensor([shift, 0.0, 0.0, 0.0]).repeat_interleave(s)  # (4 s,)
    return Proposal(
        {
            'global': {'samples': one.samples_g.repeat(1, 4, 1) + shifts[:, None]},
            'local': {'samples': one.samples_l.repeat(1, 1, 4, 1) + shifts[:, None]},
        },
        has_sigma_eps=True,
    )


def _half(proposal: Proposal, chains: tuple[int, int], s: int) -> Proposal:
    """Two of the chains of s draws each."""
    draws = torch.cat([torch.arange(k * s, (k + 1) * s) for k in chains])
    return Proposal(
        {
            'global': {'samples': proposal.samples_g[:, draws]},
            'local': {'samples': proposal.samples_l[:, :, draws]},
        },
        has_sigma_eps=True,
    )


def test_chain_split_null_of_identical_chains():
    b, m = 3, 4
    reference = _chains(b, m, s=100, shift=0.0)

    out = scores.chain_split_null(reference, _masks(b, m))

    assert set(out) == {'all', 'ffx', 'sigma_rfx', 'sigma_eps', 'rfx'}
    np.testing.assert_allclose(out['all']['r'], 1.0)
    np.testing.assert_allclose(out['all']['sigma_ratio'], 1.0)
    np.testing.assert_allclose(out['all']['w1_distance'], 0.0)
    assert (out['all']['pit_distance'] < 0.01).all()
    assert (out['all']['rank_mad'] < 0.01).all()
    assert np.isnan(out['sigma_eps']['r']).all()


def test_split_agreement_of_a_copy_of_the_reference():
    b, m, s = 3, 4, 100
    reference = _chains(b, m, s, shift=0.0)
    one = _proposal(b, m, s)
    candidate = Proposal(
        {
            'global': {'samples': one.samples_g.repeat(1, 2, 1)},
            'local': {'samples': one.samples_l.repeat(1, 1, 2, 1)},
        },
        has_sigma_eps=True,
    )  # two copies of the chain, the size of a reference half

    out = scores.split_agreement(candidate, reference, _masks(b, m))

    assert set(out) == {'all', 'ffx', 'sigma_rfx', 'sigma_eps', 'rfx'}
    np.testing.assert_allclose(out['all']['r'], 1.0)
    np.testing.assert_allclose(out['all']['sigma_ratio'], 1.0)
    np.testing.assert_allclose(out['all']['w1_distance'], 0.0)
    assert (out['all']['pit_distance'] < 0.01).all()
    assert (out['all']['rank_mad'] < 0.01).all()


def test_split_agreement_uses_the_null_s_reference_halves():
    # the null's reference halves pool chains (2, 3), (1, 3) and (1, 2), so a shifted chain 0
    # never enters them, while the full reference holds it
    b, m, s = 3, 4, 100
    reference = _chains(b, m, s, shift=5.0)
    candidate = _chains(b, m, s, shift=0.0)

    split = scores.split_agreement(candidate, reference, _masks(b, m))
    full = scores.agreement(candidate, reference, _masks(b, m))

    np.testing.assert_allclose(split['all']['w1_distance'], 0.0, atol=1e-12)
    # W1 in the reference's SDs, which the shifted chain inflates
    assert (full['all']['w1_distance'] > 0.3).all()


def test_split_agreement_averages_the_sigma_ratio_as_the_null_does():
    """The candidate is wider than one reference half and narrower than another, which a plain mean
    of the ratios would cancel."""
    b, m, s = 3, 4, 100
    widths = torch.tensor([1.0, 1.5, 0.5, 0.6]).repeat_interleave(s)[:, None]  # (4 s, 1)
    one = _chains(b, m, s, shift=0.0)
    reference = Proposal(
        {
            'global': {'samples': one.samples_g * widths},
            'local': {'samples': one.samples_l * widths},
        },
        has_sigma_eps=True,
    )
    candidate = Proposal(
        {
            'global': {'samples': one.samples_g[:, :s]},
            'local': {'samples': one.samples_l[:, :, :s]},
        },
        has_sigma_eps=True,
    )

    # σ_ε is a class of one parameter, whose median is its score
    split = scores.split_agreement(candidate, reference, _masks(b, m))['sigma_eps']['sigma_ratio']

    halves = [_half(reference, half, s) for half in scores.REFERENCE_HALVES]
    ratios = np.stack(
        [
            scores.agreement(candidate, half, _masks(b, m))['sigma_eps']['sigma_ratio']
            for half in halves
        ]
    )  # (3, b)
    assert (ratios.max(0) > 1).all() and (ratios.min(0) < 1).all()
    np.testing.assert_allclose(split, np.exp(np.abs(np.log(ratios)).mean(0)))


def test_chain_split_null_splits_by_chain():
    # every split puts the shifted chain in one half; interleaved draws would hide it
    b, m = 3, 4
    reference = _chains(b, m, s=100, shift=5.0)

    out = scores.chain_split_null(reference, _masks(b, m))

    assert (out['all']['pit_distance'] > 0.1).all()
    assert (out['all']['w1_distance'] > 1.0).all()
    assert (out['all']['rank_mad'] > 0.05).all()
