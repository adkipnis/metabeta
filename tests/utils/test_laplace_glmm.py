"""Tests for posthoc/laplace_glmm.py: the Laplace marginal must be exact for
Normal likelihoods and match numerical integration for Bernoulli/Poisson."""

import math

import torch

from metabeta.posthoc.laplace_glmm import (
    laplace_rfx_modes,
    log_marginal_likelihood_laplace,
    sample_rfx_laplace,
)
from metabeta.utils.families import log_marginal_likelihood_normal
from metabeta.utils.regularization import unconstrained_to_cholesky


def _make_problem(b=2, m=3, n=8, d=2, q=2, s=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(b, m, n, d, generator=g)
    Z = torch.randn(b, m, n, q, generator=g)
    ffx = torch.randn(b, s, d, generator=g) * 0.5
    sigma_rfx = torch.rand(b, s, q, generator=g) * 0.9 + 0.1
    sigma_eps = torch.rand(b, s, generator=g) * 0.9 + 0.1
    mask_n = torch.ones(b, m, n, 1)
    mask_m = torch.ones(b, m, 1)
    return X, Z, ffx, sigma_rfx, sigma_eps, mask_n, mask_m


def test_laplace_marginal_exact_for_normal_diag():
    X, Z, ffx, sigma_rfx, sigma_eps, mask_n, mask_m = _make_problem()
    g = torch.Generator().manual_seed(1)
    y = torch.randn(*X.shape[:3], 1, generator=g)
    want = log_marginal_likelihood_normal(ffx, sigma_rfx, sigma_eps, y, X, Z, mask_n, mask_m)
    got, _, _ = log_marginal_likelihood_laplace(
        ffx, sigma_rfx, sigma_eps, y, X, Z, mask_n, mask_m, likelihood_family=0, n_newton=3
    )
    assert torch.allclose(got, want, atol=1e-2)


def test_laplace_marginal_exact_for_normal_correlated():
    X, Z, ffx, sigma_rfx, sigma_eps, mask_n, mask_m = _make_problem(seed=2)
    b, s, q = sigma_rfx.shape
    g = torch.Generator().manual_seed(3)
    y = torch.randn(*X.shape[:3], 1, generator=g)
    z_corr = torch.randn(b, s, q * (q - 1) // 2, generator=g)
    L_corr = unconstrained_to_cholesky(z_corr, q)
    want = log_marginal_likelihood_normal(
        ffx, sigma_rfx, sigma_eps, y, X, Z, mask_n, mask_m, L_corr=L_corr
    )
    got, _, _ = log_marginal_likelihood_laplace(
        ffx,
        sigma_rfx,
        sigma_eps,
        y,
        X,
        Z,
        mask_n,
        mask_m,
        likelihood_family=0,
        L_corr=L_corr,
        n_newton=3,
    )
    assert torch.allclose(got, want, atol=1e-2)


def _brute_force_marginal_glmm(X, Z, y, ffx, sigma_rfx, likelihood_family):
    """Numerical integration over a fine 1-d rfx grid (q=1 only)."""
    b, m, n, _ = X.shape
    s = ffx.shape[1]
    grid = torch.linspace(-8.0, 8.0, 4001)
    dx = grid[1] - grid[0]
    out = torch.zeros(b, s)
    for i in range(b):
        for k in range(s):
            sig = sigma_rfx[i, k, 0].clamp(min=1e-6)
            log_prior = -0.5 * (grid / sig).pow(2) - sig.log() - 0.5 * math.log(2 * math.pi)
            for j in range(m):
                eta = X[i, j] @ ffx[i, k]  # (n,)
                eta_g = eta.unsqueeze(0) + grid.unsqueeze(1) * Z[i, j, :, 0].unsqueeze(0)
                yj = y[i, j, :, 0].unsqueeze(0)
                if likelihood_family == 1:
                    ll = yj * eta_g - torch.nn.functional.softplus(eta_g)
                else:
                    ll = yj * eta_g - torch.exp(eta_g) - torch.lgamma(yj + 1.0)
                log_int = torch.logsumexp(ll.sum(-1) + log_prior, dim=0) + dx.log()
                out[i, k] += log_int
    return out


def test_laplace_marginal_bernoulli_vs_quadrature():
    torch.manual_seed(4)
    b, m, n, d, q, s = 1, 3, 30, 2, 1, 3
    X = torch.randn(b, m, n, d)
    Z = torch.ones(b, m, n, q)  # random intercept
    ffx = torch.randn(b, s, d) * 0.5
    sigma_rfx = torch.rand(b, s, q) * 0.8 + 0.3
    sigma_eps = torch.zeros(b, s)
    eta_true = (X @ torch.randn(d)).squeeze(-1) if False else X[..., 0]
    y = torch.bernoulli(torch.sigmoid(eta_true)).unsqueeze(-1)
    mask_n = torch.ones(b, m, n, 1)
    mask_m = torch.ones(b, m, 1)

    got, _, _ = log_marginal_likelihood_laplace(
        ffx, sigma_rfx, sigma_eps, y, X, Z, mask_n, mask_m, likelihood_family=1, n_newton=8
    )
    want = _brute_force_marginal_glmm(X, Z, y, ffx, sigma_rfx, likelihood_family=1)
    # Laplace is approximate for Bernoulli - n=30 per group keeps the error small
    assert torch.allclose(got, want, atol=0.15 * m)


def test_laplace_marginal_poisson_vs_quadrature():
    torch.manual_seed(5)
    b, m, n, d, q, s = 1, 3, 25, 2, 1, 3
    X = torch.randn(b, m, n, d) * 0.5
    Z = torch.ones(b, m, n, q)
    ffx = torch.randn(b, s, d) * 0.3
    sigma_rfx = torch.rand(b, s, q) * 0.6 + 0.2
    sigma_eps = torch.zeros(b, s)
    y = torch.poisson(torch.exp(X[..., 0].clamp(max=3.0))).unsqueeze(-1)
    mask_n = torch.ones(b, m, n, 1)
    mask_m = torch.ones(b, m, 1)

    got, _, _ = log_marginal_likelihood_laplace(
        ffx, sigma_rfx, sigma_eps, y, X, Z, mask_n, mask_m, likelihood_family=2, n_newton=8
    )
    want = _brute_force_marginal_glmm(X, Z, y, ffx, sigma_rfx, likelihood_family=2)
    assert torch.allclose(got, want, atol=0.1 * m)


def test_laplace_modes_masked_groups_zero():
    X, Z, ffx, sigma_rfx, sigma_eps, mask_n, mask_m = _make_problem(seed=6)
    y = torch.bernoulli(torch.sigmoid(X[..., 0])).unsqueeze(-1)
    mask_m = mask_m.clone()
    mask_m[:, -1] = 0.0
    modes, chol_H, _, _, _ = laplace_rfx_modes(
        ffx, sigma_rfx, sigma_eps, y, X, Z, mask_n, mask_m, likelihood_family=1
    )
    assert (modes[:, -1] == 0).all()
    rfx = sample_rfx_laplace(modes, chol_H, mask_m)
    assert (rfx[:, -1] == 0).all()
    assert (rfx[:, :-1] != 0).any()


def test_laplace_padded_qdim_invariance():
    """A padded rfx dim (zero Z column, zero sigma) must not change the marginal."""
    torch.manual_seed(7)
    b, m, n, d, q, s = 2, 3, 20, 2, 1, 3
    X = torch.randn(b, m, n, d) * 0.5
    Z = torch.ones(b, m, n, q)
    ffx = torch.randn(b, s, d) * 0.3
    sigma_rfx = torch.rand(b, s, q) * 0.6 + 0.2
    sigma_eps = torch.zeros(b, s)
    y = torch.bernoulli(torch.sigmoid(X[..., 0])).unsqueeze(-1)
    mask_n = torch.ones(b, m, n, 1)
    mask_m = torch.ones(b, m, 1)

    base, _, _ = log_marginal_likelihood_laplace(
        ffx, sigma_rfx, sigma_eps, y, X, Z, mask_n, mask_m, likelihood_family=1, n_newton=6
    )
    Z_pad = torch.cat([Z, torch.zeros(b, m, n, 1)], dim=-1)
    sigma_pad = torch.cat([sigma_rfx, torch.zeros(b, s, 1)], dim=-1)
    padded, _, _ = log_marginal_likelihood_laplace(
        ffx, sigma_pad, sigma_eps, y, X, Z_pad, mask_n, mask_m, likelihood_family=1, n_newton=6
    )
    assert torch.allclose(base, padded, atol=1e-3)


# ---------------------------------------------------------------------------
# Newton backtracking
# ---------------------------------------------------------------------------


def test_newton_backtracking_init_independence():
    """Extreme warm starts must converge to the same weights as a cold start.

    Regression for the 2026-09 finding that full-step Newton
    oscillated on extreme Poisson samples, making log p̂(y|θ_g) depend on the
    warm start by 1e4+ nats on samples near the pool max weight.
    """
    torch.manual_seed(10)
    b, m, n, d, q, s = 2, 3, 12, 2, 1, 6
    X = torch.randn(b, m, n, d) * 0.5
    Z = torch.ones(b, m, n, q)
    ffx = torch.randn(b, s, d) * 0.5
    sigma_rfx = torch.rand(b, s, q) * 2.0 + 0.2
    sigma_eps = torch.zeros(b, s)
    y = torch.poisson(torch.exp(X[..., 0].clamp(max=2.0))).unsqueeze(-1)
    mask_n = torch.ones(b, m, n, 1)
    mask_m = torch.ones(b, m, 1)

    far_init = torch.full((b, m, s, q), 8.0)
    got_far, _, _ = log_marginal_likelihood_laplace(
        ffx,
        sigma_rfx,
        sigma_eps,
        y,
        X,
        Z,
        mask_n,
        mask_m,
        likelihood_family=2,
        init=far_init,
        n_newton=12,
    )
    got_cold, _, _ = log_marginal_likelihood_laplace(
        ffx,
        sigma_rfx,
        sigma_eps,
        y,
        X,
        Z,
        mask_n,
        mask_m,
        likelihood_family=2,
        init=None,
        n_newton=12,
    )
    assert torch.isfinite(got_far).all()
    assert torch.allclose(got_far, got_cold, atol=0.05)


def test_newton_hessian_singular_in_float32():
    """A Poisson iterate on the η-clip plateau with a group-constant slope column of Z.

    ZᵀWZ = e^10·ZᵀZ is then singular with norm ~1e6, and H's smallest eigenvalue is the vague
    prior's curvature along its null direction, below the float32 rounding of the sum: the
    float32-assembled H is indefinite. Real Poisson data (a group-level covariate with a random
    slope, a warm start far below the counts) crashed the IMH's Cholesky this way.
    """
    g = torch.Generator().manual_seed(11)
    b, m, n, d, q, s = 1, 32, 40, 1, 2, 4
    X = torch.ones(b, m, n, d)
    c = torch.rand(b, m, 1, generator=g) * 2.0 + 0.5  # slope covariate, constant per group
    Z = torch.stack([torch.ones(b, m, n), c.expand(b, m, n)], dim=-1)
    ffx = torch.full((b, s, d), 12.0)  # η = 12 > POISSON_ETA_CLIP_MAX at the cold start
    sigma_rfx = torch.full((b, s, q), 20.0)
    sigma_eps = torch.zeros(b, s)
    y = torch.ones(b, m, n, 1)
    mask_n = torch.ones(b, m, n, 1)
    mask_m = torch.ones(b, m, 1)

    modes, chol_H, _, _, decrement = laplace_rfx_modes(
        ffx, sigma_rfx, sigma_eps, y, X, Z, mask_n, mask_m, likelihood_family=2
    )
    assert torch.isfinite(modes).all() and torch.isfinite(decrement).all()
    diag = chol_H.diagonal(dim1=-2, dim2=-1)
    assert torch.isfinite(chol_H).all() and (diag > 0).all()
