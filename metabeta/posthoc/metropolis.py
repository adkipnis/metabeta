"""
posthoc/metropolis.py - Independence Metropolis-Hastings (IMH) correction for flow posteriors.

Design
------
The flow q(θ) approximates p(θ|y) but can be systematically off (e.g. the sigma_eps/sigma_rfx
ridge in Normal models).  IMH uses the flow as proposal in a Markov chain, accepting/rejecting
with ratio w(θ') / w(θ).  Unlike IS, degenerate proposals are corrected by rejection rather
than by collapsed weights, and the chain is guaranteed to target the correct posterior.

Three modes differ in how rfx (local params) are handled; mode=None (the default) picks the
exact target, 'marginal' for Normal and 'laplace' with IS² weights for GLMMs:

  'global'
      log_w = log p(y|θ_g, θ_l) + log p(θ_g) − log q_g
      rfx enter the likelihood but carry no IS correction.  When a global proposal is accepted
      the paired flow rfx from the same draw travels with it.  Works for all likelihoods.

  'marginal'  [default for Normal; requires likelihood_family == 0]
      log_w = log p_marginal(y|θ_g) + log p(θ_g) − log q_g
      rfx are integrated out analytically via the Normal-Normal conjugate marginal, so the
      chain operates only in the low-dimensional global space.  After acceptance, fresh rfx
      are drawn from the exact conditional posterior p(rfx | θ_g, y) (Rao-Blackwellised).
      Best mixing; theoretically optimal for Normal.

  'joint'
      log_w = log p(y|θ_g,θ_l) + log p(θ_l|θ_g) + log p(θ_g) − log q_g − log q_l
      Full joint target; rfx are subject to acceptance alongside globals.  Correct for GLMMs
      but degenerates with many groups (high rfx dimension).

  'laplace'  [GLMMs only; requires likelihood_family != 0]
      log_w = log p̂_laplace(y|θ_g) + log p(θ_g) − log q_g
      The GLMM analog of 'marginal': rfx are integrated out via the Laplace (nAGQ=1)
      approximation (posthoc/laplace_glmm.py), so the chain operates in the global space;
      after acceptance, fresh rfx are drawn from the Laplace-Gaussian conditional
      N(b*, H⁻¹) - gathered from the pool pass by the accepted samples' pool indices,
      since every accepted state is a pool member whose modes/Hessians are already known.
      The proposal's rfx only seed the per-group Newton mode search, so at inference the
      local flow is skipped and the analytical rfx estimate seeds it instead
      (Approximator.estimate(local=False)); accuracy is identical, and the local flow -
      the dominant CPU cost at production pool sizes, ~linear in the group count - is gone.
      Mirrors the recipe that fixed the huge-Normal regime - added because isLaplace's
      PSIS guardrail falls back on 13-50% of large/huge GLMM datasets
      (2026-07-29 ablation), and rejection-based correction has no fallback mode.
      Targets the same Laplace pseudo-posterior as isLaplace (shares its O(Laplace) bias).

  'laplace' with n_inner = K > 0  ['imhPM'; the GLMM default since 2026-09-26]
      log p̂_laplace is replaced by its unbiased IS² estimate (log_marginal_likelihood_is2), so
      the chain is pseudo-marginal and targets the exact posterior; each kept state's rfx get
      one iterated-SIR move (refresh_rfx_is2, reusing the pool's Laplace factors), since a
      rejected step would otherwise repeat the rfx vector. Matches NUTS in all eight GLMM
      ablation regimes where the Laplace chain lags (experiments/posthoc/is2.md).

Chain mechanics
---------------
A pool of s = n_chains × n_steps proposals is drawn upfront.  All log weights are computed in
one vectorised pass.  The MH loop is vectorised over (b, n_chains) and iterates as a Python
loop over n_steps - typically 50-250 steps.  The first `burnin` steps are discarded; the
remaining n_chains × (n_steps − burnin) samples are returned as a Proposal.

Empirical comparison
--------------------
Call MetropolisSampler with each mode in turn and evaluate the resulting Proposal via
Evaluator.summary() / plot_comparison to choose the best mode for a given dataset type.
The diagnostics dict returned by __call__ contains per-chain acceptance rates as a quick
quality indicator before running the full evaluation.

Findings (2026-07 posthoc ablation, 128 validation datasets per family, small models)
-------------------------------------------------------------------------------------
Every IMH mode was measurably *worse* than raw flow samples on recovery, calibration, and
LOO-NLL. Root causes (the first two are fixed in this module; the third is open):

1. Argmax chain init (fixed). Chains were initialised at the pool-wide argmax of the
   log-weights of the very pool they then iterate over, so every later proposal had
   log_alpha = lw_prop − lw_argmax <= 0 by construction; at low acceptance a chain sat at
   that single point through the whole post-burnin phase. This produced the severe
   under-dispersion signature (RFX joint ECE ≈ −0.65, median LOO Pareto k of −1 to −3.5
   for 'joint' on Bernoulli/Poisson, acceptance 4-6%). Chains now initialise at t=0 of
   their block - a fair draw from the proposal.
2. Inconsistent marginal target (fixed). The 'marginal' branch computed its own weight
   with a diagonal-Σ_rfx marginal likelihood and *no* LKJ prior on z_corr, while
   `_sample_rfx_conditional` conditioned rfx on those very z_corr dims - the chain targeted
   one distribution and drew rfx from another. Explains Corr(RFX) R dropping 0.812 -> 0.650
   and σ_eps miscalibration under 'marginal' on Normal. Weights are now delegated to
   ImportanceSampler.unnormalized_posterior (single source of truth with IS), which
   includes the correlated marginal likelihood and the LKJ prior term.
3. 'joint' mode degenerates structurally: one accept/reject decision for the full
   (global + all-groups rfx) block means acceptance collapses as m grows - this is not
   fixable by init or target corrections; prefer 'marginal' (Normal) or 'global' with a
   conditional rfx redraw (non-Normal, see TODO).

Note that marginal-IMH and marginal-SNIS (ImportanceSampler(marginal=True)) use identical
log-weights; SNIS uses all samples with smooth weights instead of a rejection chain and is
generally preferable - keep IMH as a diagnostic baseline.

TODO
----
- 'global' mode never MH-corrects rfx - accepted global samples keep the flow's raw,
  uncorrected rfx draw from the same proposal. Superseded in practice by mode='laplace'
  (the non-Normal default), whose conditional redraw handles this; 'global' remains a
  diagnostic baseline.

Findings (2026-09, 512 test datasets)
-------------------------------------
The robustified Laplace mode search removed init-dependent absorbing states from
mode='laplace' (Poisson-large σ_rfx ECE −0.070 -> −0.051, LOO-NLL unchanged at NUTS level).
The large/huge-regime FFX under-dispersion is the finite proposal pool - identical with the
exact marginal target on Normal-huge, and shrinking with pool size (calibration error
≈ (ā·s)^−0.4 for the pseudo-marginal chain in a pool-size sweep) - hence the
acceptance-based pool-size suggestion below.

Flow under-coverage: local moves
--------------------------------
IMH can only revisit pool members, so where the flow lacks tail mass the chains repeat a few
states and the refined sample stays too narrow. LocalMoves follow the IMH with
pseudo-marginal random-walk Metropolis on the same target, in the unconstrained global space
(proposal covariance 2.38² / D × the covariance of the kept IMH states); every state carries
its target estimate and (GLMMs) its Laplace factors and IS² rfx draw, so the chain stays
exact. `n_chains` chains start at random kept states (re-evaluated with the moves' own
estimator), burn in for a number of steps that grows with the number of active global
dimensions, then record every `thin`-th state. Only datasets whose IMH min bulk ESS falls below
`gate_ess` are moved (MetaBeta.sample(random_walk=True) gates at IMH_ESS_WARN). Supported for
mode='marginal' and mode='laplace'.

Beyond the flow's support: the start refresh (Normal data)
----------------------------------------------------------
The training prior caps R² at 0.95, and the global flow's context carries a REML estimate of
sigma_eps it has never seen below that cap. Beyond it the flow overestimates sigma_eps and
widens the fixed effects with it; the IMH can only pick pool members and keeps the error, and
the random walk starts there with steps sized from the IMH spread, too small to travel the
distance. For mode='marginal' the moves therefore refresh their starts: the sigma_eps
coordinate is moved to the maximum of the moves' own target along it (a start may be anything,
only the kernel must be invariant), then REFRESH_ITER slice iterations (Neal 2003) on that
coordinate give the starts their conditional spread, then the fixed effects are drawn from
their exact conditional given Sigma_rfx and sigma_eps (sample_ffx_conditional_normal), and the
proposal covariance comes from the refreshed starts. The slice and the draw leave the
posterior invariant, so the chain stays exact. The mode start matters far out: from 200 NUTS
SDs each slice iteration only halves the distance on average.
"""

import math
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import rankdata
from torch import Tensor

from metabeta.posthoc.importance import ImportanceSampler
from metabeta.posthoc.laplace_glmm import (
    IS2_N_INNER,
    LaplaceImportanceSampler,
    refresh_rfx_is2,
    sample_rfx_laplace,
)
from metabeta.utils.constants import has_sigma_eps
from metabeta.utils.dataloader import subset_batch
from metabeta.utils.families import sample_ffx_conditional_normal, sample_rfx_conditional_normal
from metabeta.utils.psis import psislw
from metabeta.utils.regularization import (
    constrain_globals,
    corr_lower_to_unconstrained,
    global_mask,
    unconstrain_globals,
    unconstrained_to_cholesky,
)
from metabeta.utils.results import Proposal

Mode = Literal['global', 'marginal', 'joint', 'laplace']

# Effective-draw target from the pool-size sweep: the pseudo-marginal chain's FFX
# calibration error decays ≈ (ā·s)^−0.4, so 700 accepted draws is a practical floor (the
# hardest regimes keep improving beyond it). Suggested pool sizes aim for it.
N_EFF_TARGET = 700
SUGGEST_MIN = 1_000
SUGGEST_MAX = 16_000

# Chain layout: IMH_N_CHAINS chains, each discarding its first IMH_BURNIN steps
IMH_N_CHAINS = 4
IMH_BURNIN = 25
# The flag rule (imh_flagged): below either level the flow-posterior gap is large
IMH_ACCEPT_WARN = 0.1
IMH_ESS_WARN = 150

# random-walk proposal scale 2.38 / sqrt(D) (Roberts & Rosenthal, 2001)
RWM_SCALE = 2.38
# states per active dim below which rwm_cholesky shrinks the covariance: from 4 D states the
# sample correlation's condition number is about 6, and the default 250 chains exceed 4 × the
# largest D_g (32)
RWM_SHRINK_STATES = 4
REFRESH_ITER = 3  # slice iterations of the sigma_eps start refresh (module docstring)
REFRESH_WIDTH = 0.5  # its initial interval and the mode search's step, inverse-softplus coordinate
# step limits of the 1-D searches: slice stepping out and shrinkage, the mode's uphill walk
SLICE_MAX_OUT = 30
SLICE_MAX_SHRINK = 60
MODE_MAX_WALK = 40
MODE_N_GOLDEN = 10  # golden-section steps: a bracket of two widths narrows to 0.618^10 ≈ 0.8%


# Newton steps of the pseudo-marginal move chains' Laplace mode search: the IS² estimate is
# unbiased for any proposal center, so a looser mode costs a little estimator noise, not exactness
MOVES_N_NEWTON = 1


@dataclass(frozen=True)
class LocalMoves:
    """Random-walk moves after the IMH chains (module docstring, 'Flow under-coverage').

    ``n_chains`` chains start at random kept IMH states, burn in for ``burnin_per_dim`` steps
    per active global dimension (of the batch's largest dataset; the random walk's mixing time
    grows with it), then record every ``thin``-th state until the IMH sample size is reached.
    ``n_inner``: IS² draws per group of the chains' target estimate (GLMMs). ``gate_ess``: move
    only the datasets whose IMH min bulk ESS over the globals is below it (inf: all).
    """

    n_chains: int = 250
    burnin_per_dim: float = 2.0
    thin: int = 5
    n_inner: int = 4
    gate_ess: float = math.inf

    def __post_init__(self) -> None:
        if min(self.n_chains, self.thin, self.n_inner) < 1 or self.burnin_per_dim < 0:
            raise ValueError('LocalMoves: n_chains, thin, n_inner >= 1 and burnin_per_dim >= 0')

    def chain_count(self, n_draws: int) -> int:
        """Chains run for n_draws kept states: n_chains, but at least 4 records per chain."""
        return max(1, min(self.n_chains, n_draws // 4))


def slice_coordinate(
    log_target,  # (b, s) -> (b, s)
    x: Tensor,  # (b, s)
    active: Tensor,  # (b,) datasets whose states are updated
    n_iter: int,
    width: float,
) -> Tensor:
    """``n_iter`` slice-sampling iterations (Neal 2003, stepping out then shrinkage) on a 1-D
    target, vectorized over states; each loop runs until its slowest active state is done, at
    most SLICE_MAX_OUT or SLICE_MAX_SHRINK steps. States of inactive datasets are returned
    unchanged."""
    act = active[:, None].expand_as(x)
    f0 = log_target(x)
    for _ in range(n_iter):
        log_y = f0 - torch.empty_like(f0).exponential_()
        lo = x - width * torch.rand_like(x)
        hi = lo + width
        for side, sign in ((lo, -1.0), (hi, 1.0)):
            for _ in range(SLICE_MAX_OUT):
                grow = (log_target(side) > log_y) & act
                if not grow.any():
                    break
                side += sign * width * grow
        done = ~act
        for _ in range(SLICE_MAX_SHRINK):
            x1 = lo + torch.rand_like(x) * (hi - lo)
            f1 = log_target(x1)
            ok = (f1 > log_y) & ~done
            x, f0 = torch.where(ok, x1, x), torch.where(ok, f1, f0)
            done |= ok
            if done.all():
                break
            lo = torch.where(~done & (x1 < x), x1, lo)
            hi = torch.where(~done & (x1 >= x), x1, hi)
    return x


def mode_coordinate(
    log_target,  # (b, s) -> (b, s)
    x0: Tensor,  # (b, s)
    active: Tensor,  # (b,) datasets whose states are updated
    width: float,
) -> Tensor:
    """Every state moved to the maximum of a 1-D target: an uphill walk of at most MODE_MAX_WALK
    steps of ``width`` brackets the maximum, MODE_N_GOLDEN golden-section steps narrow the bracket.
    Vectorized over states; states of inactive datasets are returned unchanged."""
    act = active[:, None].expand_as(x0)
    f0, f_lo, f_hi = log_target(x0), log_target(x0 - width), log_target(x0 + width)
    sign = torch.where(f_hi >= f_lo, 1.0, -1.0)
    behind, best, f_best = x0 - sign * width, x0, f0
    ahead = x0 + sign * width
    f_ahead = torch.where(sign > 0, f_hi, f_lo)
    moving = (f_ahead > f_best) & act
    for _ in range(MODE_MAX_WALK):
        if not moving.any():
            break
        behind = torch.where(moving, best, behind)
        best, f_best = torch.where(moving, ahead, best), torch.where(moving, f_ahead, f_best)
        step, f_step = best + sign * width, log_target(best + sign * width)
        ahead, f_ahead = torch.where(moving, step, ahead), torch.where(moving, f_step, f_ahead)
        moving = moving & (f_ahead > f_best)
    lo, hi = torch.minimum(behind, ahead), torch.maximum(behind, ahead)
    # golden section: the surviving interior point is the next step's other one, so each step
    # after the first evaluates one new point
    g = 0.381966  # 1 - 1/phi
    x1, x2 = lo + g * (hi - lo), hi - g * (hi - lo)
    f1, f2 = log_target(x1), log_target(x2)
    for _ in range(MODE_N_GOLDEN - 1):
        left = f1 > f2
        lo, hi = torch.where(left, lo, x1), torch.where(left, x2, hi)
        new = torch.where(left, lo + g * (hi - lo), hi - g * (hi - lo))
        f_new = log_target(new)
        x1, x2, f1, f2 = (
            torch.where(left, new, x2),
            torch.where(left, x1, new),
            torch.where(left, f_new, f2),
            torch.where(left, f1, f_new),
        )
    left = f1 > f2
    lo, hi = torch.where(left, lo, x1), torch.where(left, x2, hi)
    return torch.where(act, 0.5 * (lo + hi), x0)


def rwm_cholesky(u: Tensor, active: Tensor) -> Tensor:
    """(b, D_g, D_g) Cholesky factor of the random-walk proposal covariance RWM_SCALE² / D ×
    Cov(u) on each dataset's D active dims, zero elsewhere. From few states u (b, n, D_g) next to D
    the sample covariance is near-singular, so it is shrunk toward its diagonal by
    λ = clamp(1 − n / (RWM_SHRINK_STATES D), 0, 1), which keeps each coordinate's variance."""
    b, n, D_g = u.shape
    x = u.double() * active[:, None, :]
    x = x - x.mean(1, keepdim=True)
    cov = x.mT @ x / max(n - 1, 1)
    D = active.sum(-1).clamp(min=1).double()  # (b,)
    lam = (1.0 - n / (RWM_SHRINK_STATES * D)).clamp(0.0, 1.0)[:, None, None]
    cov = (1.0 - lam) * cov + lam * torch.diag_embed(cov.diagonal(dim1=-2, dim2=-1))
    cov = cov * (RWM_SCALE**2 / D)[:, None, None]
    pair = active[:, :, None] & active[:, None, :]
    # unit diagonal on the inactive dims so the factor exists; jitter for collapsed samples
    jitter = 1e-8 * cov.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True).clamp(min=1e-12)
    cov = cov * pair + torch.diag_embed(torch.where(active, jitter, 1.0))
    L, info = torch.linalg.cholesky_ex(cov)
    diag = torch.diag_embed(cov.diagonal(dim1=-2, dim2=-1).sqrt())
    L = torch.where((info > 0)[:, None, None], diag, L)  # not PD: diagonal proposal
    return (L * pair).to(u.dtype)


def suggest_pool_size(
    accept_rate: Tensor,  # (b, n_chains) - post-burnin acceptance per chain
    n_eff_target: int = N_EFF_TARGET,
) -> Tensor:
    """Per-dataset pool-size suggestion from the measured IMH acceptance.

    Returns the smallest s (rounded up to a multiple of 500, clamped to
    [SUGGEST_MIN, SUGGEST_MAX]) whose expected accepted-draw count ā·s reaches
    n_eff_target. Advisory only - inference always runs at the user-specified
    pool size; datasets with near-zero acceptance saturate at SUGGEST_MAX.
    Returns (b,) long.
    """
    a_bar = accept_rate.mean(dim=1).clamp(min=1e-3)  # (b,)
    s = (n_eff_target / a_bar).ceil()
    s = (s / 500.0).ceil() * 500.0
    return s.clamp(min=SUGGEST_MIN, max=SUGGEST_MAX).long()


def imh_flagged(accept_rate: Tensor, ess_min: Tensor) -> Tensor:
    """(b,) the datasets an IMH run flags, with or without the random-walk moves: mean
    acceptance below ``IMH_ACCEPT_WARN`` or the IMH chains' min bulk ESS below ``IMH_ESS_WARN``.
    The moves change a warning's text, not whether it fires (#53). Takes tensors or arrays."""
    return (accept_rate < IMH_ACCEPT_WARN) | (ess_min < IMH_ESS_WARN)


def bulk_ess(samples: Tensor, n_chains: int) -> Tensor:
    """Rank-normalized split-chain bulk ESS (Vehtari et al., 2021) per dataset and dimension.

    samples: (b, n_chains * T, D), chain-major as MetropolisSampler returns them. Ties (the
    repeated states of rejected IMH moves) get average ranks. Returns (b, D) float64; NaN
    for dimensions that are constant (padding), and everywhere for chains under 4 draws.
    """
    x = samples.detach().cpu().double().numpy()
    b, s, D = x.shape
    half = s // n_chains // 2
    if half < 2:  # no autocorrelation estimate from split chains of < 2 draws
        return torch.full((b, D), math.nan, dtype=torch.float64)
    x = x[:, : n_chains * (s // n_chains)].reshape(b, n_chains, -1, D)[:, :, : 2 * half]
    x = np.moveaxis(x.reshape(b, 2 * n_chains, half, D), -1, 1)  # (b, D, M, n) split chains
    M, n = 2 * n_chains, half
    flat = x.reshape(b, D, M * n)
    const = np.ptp(flat, axis=-1) == 0
    z = ndtri((rankdata(flat, axis=-1) - 0.375) / (M * n + 0.25)).reshape(b, D, M, n)

    # per-chain autocovariance via FFT (biased, divided by n)
    zc = z - z.mean(-1, keepdims=True)
    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(zc, n_fft, axis=-1)
    acov = np.fft.irfft(f * np.conj(f), n_fft, axis=-1)[..., :n] / n  # (b, D, M, n)
    mean_var = acov[..., 0].mean(-1) * n / (n - 1)  # (b, D)
    var_plus = mean_var * (n - 1) / n + z.mean(-1).var(-1, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        rho = 1.0 - (mean_var[..., None] - acov.mean(-2)) / var_plus[..., None]  # (b, D, n)
    rho[..., 0] = 1.0

    # Geyer's initial positive sequence of pair sums, made monotone
    L = n // 2
    pairs = rho[..., 0 : 2 * L : 2] + rho[..., 1 : 2 * L : 2]  # (b, D, L)
    neg = pairs < 0
    first = np.where(neg.any(-1), neg.argmax(-1), L)
    pairs = np.where(np.arange(L) < first[..., None], pairs, 0.0)
    pairs = np.minimum.accumulate(pairs, axis=-1)
    tau = np.maximum(-1.0 + 2.0 * pairs.sum(-1), 1.0 / np.log10(M * n))
    ess = M * n / tau
    ess[const] = np.nan
    return torch.from_numpy(ess)


class MetropolisSampler:
    def __init__(
        self,
        data: dict[str, Tensor],
        n_chains: int = IMH_N_CHAINS,
        n_steps: int = 250,
        burnin: int = IMH_BURNIN,
        mode: Mode | None = None,  # None: the exact target, 'marginal' or 'laplace' with IS²
        likelihood_family: int = 0,
        eps: float = 1e-12,
        n_eff_target: int | None = N_EFF_TARGET,  # None disables the pool-size suggestion
        # 'laplace' only: IS² draws per group; > 0 makes the chain pseudo-marginal. None:
        # IS2_N_INNER on the exact GLMM target, else 0
        n_inner: int | None = None,
        moves: LocalMoves | None = None,  # random-walk moves after the IMH (None: off)
    ) -> None:
        if mode is None:
            mode = 'marginal' if likelihood_family == 0 else 'laplace'
            n_inner = IS2_N_INNER if n_inner is None and likelihood_family != 0 else n_inner
        n_inner = n_inner or 0
        if n_inner > 0 and mode != 'laplace':
            raise ValueError("n_inner (pseudo-marginal IS² weights) requires mode='laplace'")
        if mode == 'marginal' and likelihood_family != 0:
            raise ValueError("mode='marginal' requires likelihood_family=0 (Normal)")
        if mode == 'laplace' and likelihood_family == 0:
            raise ValueError("mode='laplace' is for GLMMs; Normal has the exact 'marginal'")
        if burnin >= n_steps:
            raise ValueError('burnin must be < n_steps')
        if moves is not None and mode not in ('marginal', 'laplace'):
            raise ValueError("local moves need a global-space target: mode='marginal' or 'laplace'")

        self.n_chains = n_chains
        self.n_steps = n_steps
        self.burnin = burnin
        self.mode = mode
        self.likelihood_family = likelihood_family
        self.has_sigma_eps = has_sigma_eps(likelihood_family)
        self.eps = eps
        self.n_eff_target = n_eff_target
        self.n_inner = n_inner
        self.moves = moves
        self._data = data
        self._is = self._target_sampler(data)

        # Data tensors for the Normal-Normal conditional (marginal mode).
        # These mirror what ImportanceSampler stores but are kept as direct references.
        self._X = data['X']           # (b, m, n, d)
        self._Z = data['Z']           # (b, m, n, q)
        self._y = data['y'].unsqueeze(-1)  # (b, m, n, 1)
        self._mask_n = data['mask_n'].unsqueeze(-1)   # (b, m, n, 1)
        self._mask_m = data['mask_m'].unsqueeze(-1)   # (b, m, 1)

    def _target_sampler(
        self, data: dict[str, Tensor], n_inner: int | None = None, n_newton: int = 3
    ) -> ImportanceSampler:
        """Unnormalized-posterior evaluator for this mode on ``data``.

        Delegate all weight computation to ImportanceSampler.unnormalized_posterior -
        single source of truth shared with SNIS. 'marginal' uses the (correlated)
        marginal likelihood + LKJ prior; 'laplace' the Laplace-approximated marginal
        (same weights as isLaplace); 'joint' needs full=True (rfx prior + local
        log-prob).
        """
        if self.mode == 'laplace':
            return LaplaceImportanceSampler(
                data,
                likelihood_family=self.likelihood_family,
                eps=self.eps,
                n_newton=n_newton,
                n_inner=self.n_inner if n_inner is None else n_inner,
            )
        return ImportanceSampler(
            data,
            full=(self.mode == 'joint'),
            marginal=(self.mode == 'marginal'),
            likelihood_family=self.likelihood_family,
            eps=self.eps,
        )

    # ------------------------------------------------------------------
    # Log-weight computation
    # ------------------------------------------------------------------

    def _log_weights(self, proposal: Proposal) -> Tensor:
        """Compute unnormalised log IS weights (b, s) according to self.mode.

        Fully delegated to ImportanceSampler.unnormalized_posterior: 'marginal' gets
        the correlated marginal likelihood + LKJ prior there (the old hand-rolled
        branch used a diagonal-Σ marginal and no z_corr prior - see Findings).
        """
        log_q_g = proposal.log_prob_g  # (b, s)
        ll, lp = self._is.unnormalized_posterior(proposal)
        if self.mode == 'joint':
            log_q_l = proposal.log_prob_l   # (b, m, s)
            lq = log_q_g + (log_q_l * self._is.mask_m).sum(1)
            return ll + lp - lq
        return ll + lp - log_q_g

    # ------------------------------------------------------------------
    # MH chain
    # ------------------------------------------------------------------

    def _run_chains(
        self,
        log_w: Tensor,  # (b, s)
        sg: Tensor,  # (b, s, D_g)
        sl: Tensor | None,  # (b, m, s, q) - None for marginal mode
    ) -> tuple[Tensor, Tensor | None, Tensor, Tensor]:
        """Run n_chains independent IMH chains, return (sg_out, sl_out, idx_out, accept_rate).

        Outputs:
            sg_out       (b, C*T_post, D_g)
            sl_out       (b, m, C*T_post, q)  or None
            idx_out      (b, C*T_post)  - pool index (into the s axis) of each kept state
            accept_rate  (b, C)  - fraction of proposals accepted after burnin
        """
        b, s, D_g = sg.shape
        C, T = self.n_chains, self.n_steps
        T_post = T - self.burnin

        # Reshape pool into (b, C, T, ...)
        sg_ct = sg.reshape(b, C, T, D_g)
        lw_ct = log_w.reshape(b, C, T)
        if sl is not None:
            m, q = sl.shape[1], sl.shape[-1]
            sl_ct = sl.permute(0, 2, 1, 3).reshape(b, C, T, m, q)

        # Initialise at each chain's first draw - a fair sample from the proposal.
        # Initialising at the pool-wide argmax (as done previously) guarantees
        # under-dispersion: every later proposal in the pool then has
        # log_alpha = lw − lw_max <= 0, so low-acceptance chains sit at that single
        # point through the whole post-burnin phase (see Findings in the module
        # docstring).
        cur_g = sg_ct[:, :, 0].clone()   # (b, C, D_g)
        cur_lw = lw_ct[:, :, 0].clone()  # (b, C)
        # pool index of (chain c, step t) is c*T + t - the reshape above is row-major
        pool_base = (torch.arange(C, device=sg.device) * T).view(1, C).expand(b, C)
        cur_idx = pool_base.clone()  # (b, C)
        if sl is not None:
            cur_l = sl_ct[:, :, 0].clone()   # (b, C, m, q)

        keep_g: list[Tensor] = []
        keep_l: list[Tensor] = []
        keep_idx: list[Tensor] = []
        keep_acc: list[Tensor] = []

        for t in range(1, T):
            prop_lw = lw_ct[:, :, t]   # (b, C)

            log_alpha = (prop_lw - cur_lw).clamp(max=0.0)
            accept = torch.rand_like(log_alpha).log() < log_alpha  # (b, C)

            cur_g = torch.where(accept.unsqueeze(-1), sg_ct[:, :, t], cur_g)
            cur_lw = torch.where(accept, prop_lw, cur_lw)
            cur_idx = torch.where(accept, pool_base + t, cur_idx)
            if sl is not None:
                cur_l = torch.where(accept[:, :, None, None], sl_ct[:, :, t], cur_l)

            if t >= self.burnin:
                keep_g.append(cur_g.clone())
                keep_idx.append(cur_idx.clone())
                if sl is not None:
                    keep_l.append(cur_l.clone())
                keep_acc.append(accept.float())

        # Stack post-burnin samples: (T_post, b, C, D_g) -> (b, C*T_post, D_g)
        sg_out = torch.stack(keep_g, dim=0).permute(1, 2, 0, 3).reshape(b, C * T_post, D_g)

        sl_out = None
        if sl is not None:
            sl_out = (
                torch.stack(keep_l, dim=0)  # (T_post, b, C, m, q)
                .permute(1, 2, 0, 3, 4)  # (b, C, T_post, m, q)
                .reshape(b, C * T_post, m, q)
                .permute(0, 2, 1, 3)  # (b, m, C*T_post, q)
            )

        idx_out = torch.stack(keep_idx, dim=0).permute(1, 2, 0).reshape(b, C * T_post)
        accept_rate = torch.stack(keep_acc, dim=0).mean(0)  # (b, C)
        return sg_out, sl_out, idx_out, accept_rate

    # ------------------------------------------------------------------
    # Normal-Normal conditional rfx posterior
    # ------------------------------------------------------------------

    def _sample_rfx_conditional(
        self,
        sg_out: Tensor,  # (b, s_out, D_g)
        d: int,
        q: int,
        d_corr: int,
    ) -> Tensor:
        """Draw rfx ~ p(rfx | θ_g, y); delegates to sample_rfx_conditional_normal.

        The corr dims of sg_out store *constrained* lower-triangle correlations
        (like Proposal.samples_g), so they are mapped back to unconstrained space
        before building the Cholesky factor. (The previous inline implementation
        applied unconstrained_to_cholesky to the constrained values directly -
        approximately right for small correlations, wrong in general.)

        Returns (b, m, s_out, q).
        """
        ffx = sg_out[..., :d]                # (b, s_out, d)
        sigma_rfx = sg_out[..., d : d + q]   # (b, s_out, q)
        sigma_eps = sg_out[..., d + q]       # (b, s_out)
        L_corr = None
        if d_corr > 0:
            z_corr = corr_lower_to_unconstrained(sg_out[..., -d_corr:], q)
            L_corr = unconstrained_to_cholesky(z_corr, q)  # (b, s_out, q, q)
        return sample_rfx_conditional_normal(
            ffx,
            sigma_rfx,
            sigma_eps,
            self._y,
            self._X,
            self._Z,
            self._mask_n,
            self._mask_m,
            L_corr=L_corr,
        )

    def _laplace_state(self, idx_out: Tensor) -> dict[str, Tensor]:
        """Laplace factors of the kept chain states (mode='laplace').

        Every kept chain state is a member of the proposal pool, and the pool pass
        (_log_weights -> LaplaceImportanceSampler.unnormalized_posterior) already computed its
        per-group Laplace modes b* and Hessian factors. Gathering them by ``idx_out`` is
        therefore exact and avoids a second full Newton pass, which used to cost as much as
        the pool pass itself. With IS² weights (n_inner > 0) the state's weight-selected inner
        draw is gathered too: under the pseudo-marginal extended target it is an exact
        conditional draw. Returns {'modes', 'chol'[, 'rfx']}, each (b, m, s_out, ...).
        """
        return {
            k: self._gather_pool(t, idx_out) for k, t in self._laplace_factors(self._is).items()
        }

    def _laplace_factors(self, evaluator: LaplaceImportanceSampler) -> dict[str, Tensor]:
        """The Laplace modes and Hessian factors of evaluator's last pass, and its IS² draw
        (n_inner > 0), each (b, m, s, ...)."""
        factors = {'modes': evaluator._modes, 'chol': evaluator._chol_H}
        if self.n_inner > 0:
            factors['rfx'] = evaluator._rfx
        return factors

    def _sample_rfx_laplace(self, state: dict[str, Tensor]) -> Tensor:
        """Laplace analog of _sample_rfx_conditional (mode='laplace'): the state's IS² draw
        (n_inner > 0), else rfx ~ N(b*, H⁻¹) from its Laplace factors. Returns (b, m, s_out, q).
        """
        if self.n_inner > 0:
            return state['rfx']
        return sample_rfx_laplace(state['modes'], state['chol'], self._is.mask_m)

    @staticmethod
    def _gather_pool(t: Tensor, idx_out: Tensor) -> Tensor:
        """Per-group pool tensor (b, m, s, ...) -> its kept states (b, m, s_out, ...)."""
        idx = idx_out[:, None, :].reshape(*idx_out.shape[:1], 1, -1, *([1] * (t.dim() - 3)))
        return torch.gather(t, 2, idx.expand(*t.shape[:2], idx_out.shape[1], *t.shape[3:]))

    # ------------------------------------------------------------------
    # Local random-walk moves (LocalMoves)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _local_moves(
        self,
        mv: LocalMoves,
        data: dict[str, Tensor],
        sg: Tensor,  # (b, S, D_g) kept IMH states
        seed_l: Tensor,  # (b, m, 1, q) start of the Laplace mode search
        d: int,
        q: int,
        d_corr: int,
    ) -> tuple[Tensor, dict[str, Tensor], Tensor]:
        """Random-walk Metropolis on the datasets in ``data`` (see LocalMoves).

        The chains start at random kept IMH states, re-evaluated with the moves' own target
        estimator, so every MH ratio compares estimates of one extended target. The mode search
        starts at the pool's state-independent seed, so a move's target estimate does not depend
        on the current state (the pseudo-marginal chain stays exact). Returns (sg, per-state
        Laplace tensors ({} for 'marginal'), acceptance rate (b,)).
        """
        b, S, D_g = sg.shape
        # an IS² estimate is unbiased for any mode-search depth; the deterministic Laplace
        # target is not, so it keeps the pool's
        evaluator = (
            self._target_sampler(data, n_inner=mv.n_inner, n_newton=MOVES_N_NEWTON)
            if self.n_inner > 0
            else self._target_sampler(data)
        )
        eps = self.has_sigma_eps
        active = global_mask(data, d, q, eps, d_corr)
        u_kept = unconstrain_globals(sg, d, q, eps, d_corr)
        burnin = max(1, math.ceil(mv.burnin_per_dim * int(active.sum(-1).max())))
        C = mv.chain_count(S)
        n_rec = math.ceil(S / C)

        start = torch.rand(b, S, device=sg.device).argsort(-1)[:, :C]  # (b, C)
        sg_ref = sg[:, :1]  # padded dims are constant within a dataset
        u = torch.gather(u_kept, 1, start[..., None].expand(b, C, D_g))
        seed = seed_l.expand(b, seed_l.shape[1], C, seed_l.shape[-1])
        zeros_g, zeros_l = sg.new_zeros(b, C), sg.new_zeros(b, seed.shape[1], C)

        def constrain(u: Tensor) -> tuple[Tensor, Tensor]:
            theta, ldj = constrain_globals(u, active, d, q, eps, d_corr)
            return torch.where(active[:, None, :], theta, sg_ref), ldj

        def proposal(sg_u: Tensor) -> Proposal:
            return Proposal(
                {
                    'global': {'samples': sg_u, 'log_prob': zeros_g},
                    'local': {'samples': seed, 'log_prob': zeros_l},
                },
                has_sigma_eps=self.has_sigma_eps,
                d_corr=d_corr,
            )

        def evaluate(u: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
            """Log target in u (−inf where not finite) and the estimate's Laplace tensors."""
            sg_u, ldj = constrain(u)
            ll, lp = evaluator.unnormalized_posterior(proposal(sg_u))
            log_t = ll + lp + ldj
            log_t = torch.where(torch.isfinite(log_t), log_t, -math.inf)
            if self.mode != 'laplace':
                return log_t, {}
            return log_t, self._laplace_factors(evaluator)

        if self.mode == 'marginal':
            # start refresh (module docstring, 'Beyond the flow's support'): sigma_eps to its
            # conditional mode and sliced, then the fixed effects from their exact conditional
            j = d + q
            put = lambda x: torch.cat([u[..., :j], x[..., None], u[..., j + 1 :]], -1)
            along = lambda x: evaluate(put(x))[0]
            x = mode_coordinate(along, u[..., j], active[:, j], REFRESH_WIDTH)
            x = slice_coordinate(along, x, active[:, j], REFRESH_ITER, REFRESH_WIDTH)
            u = put(x)
            p = proposal(constrain(u)[0])
            ffx, _ = sample_ffx_conditional_normal(
                p.ffx,
                p.sigma_rfx,
                p.sigma_eps,
                evaluator.y,
                evaluator.X,
                evaluator.Z,
                evaluator.mask_n,
                evaluator.mask_m,
                evaluator.nu_ffx,
                evaluator.tau_ffx,
                evaluator.family_ffx,
                evaluator.mask_d,
                L_corr=unconstrained_to_cholesky(u[..., -d_corr:], q) if d_corr > 0 else None,
            )
            u = torch.cat([ffx, u[..., d:]], -1)
            L = rwm_cholesky(u, active)
        else:
            L = rwm_cholesky(u_kept, active)

        cur, state = evaluate(u)
        out_u = u.new_empty(b, C, n_rec, D_g)  # chain-major records
        out_state = {k: t.new_empty(*t.shape[:3], n_rec, *t.shape[3:]) for k, t in state.items()}
        n_acc = sg.new_zeros(b)
        n_steps = burnin + (n_rec - 1) * mv.thin
        for step in range(1, n_steps + 1):
            u_p = u + torch.einsum('bij,bsj->bsi', L, torch.randn_like(u))
            new, fresh = evaluate(u_p)
            acc = torch.rand_like(cur).log() < new - cur  # NaN (−inf − −inf): reject
            u = torch.where(acc[..., None], u_p, u)
            cur = torch.where(acc, new, cur)
            state = {
                k: torch.where(acc.view(b, 1, C, *([1] * (t.dim() - 3))), fresh[k], t)
                for k, t in state.items()
            }
            n_acc += acc.float().mean(-1)
            if step >= burnin and (step - burnin) % mv.thin == 0:
                r = (step - burnin) // mv.thin
                out_u[:, :, r] = u
                for k, t in state.items():
                    out_state[k][:, :, :, r] = t

        # flattened chain-major, trimmed to S
        u = out_u.reshape(b, C * n_rec, D_g)[:, :S]
        state = {k: t.flatten(2, 3)[:, :, :S] for k, t in out_state.items()}
        return constrain(u)[0], state, n_acc / n_steps

    def _apply_moves(
        self,
        mv: LocalMoves,
        proposal: Proposal,
        sg_out: Tensor,
        state: dict[str, Tensor],
        moved: Tensor,  # (b,) bool on the cpu, some True
    ) -> tuple[Tensor, dict[str, Tensor], Tensor]:
        """Run the local moves on the datasets ``moved``; returns the updated kept states, their
        Laplace tensors and the moved datasets' acceptance rate."""
        sel = moved.nonzero().squeeze(-1).to(sg_out.device)
        # the moves' mode search starts at one seed per group, fixed before the chain: the
        # median of the pool's Laplace modes. A single flow rfx draw can sit far from the mode
        # (Poisson real data), and then every move's estimate and IS² rfx draw inherit it.
        if self.mode == 'laplace':
            seed_l = self._is._modes.index_select(0, sel).median(dim=2, keepdim=True).values
        else:  # the marginal target ignores the rfx
            seed_l = proposal.samples_l[sel, :, :1]
        sg_new, state_new, accept = self._local_moves(
            mv,
            self._data if moved.all() else subset_batch(self._data, moved.numpy()),
            sg_out[sel],
            seed_l,
            proposal.d,
            proposal.q,
            proposal.d_corr,
        )
        sg_out = sg_out.clone()
        sg_out[sel] = sg_new
        state = {k: t.index_copy(0, sel, state_new[k]) for k, t in state.items()}
        return sg_out, state, accept

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def __call__(self, proposal: Proposal) -> tuple[Proposal, dict]:
        """Run IMH chains on a pre-drawn flow proposal.

        Parameters
        ----------
        proposal : Proposal
            Output of model.estimate(data, n_samples=n_chains * n_steps).

        Returns
        -------
        proposal_out : Proposal
            Post-burnin samples; n_chains * (n_steps - burnin) samples per dataset. Its
            ``is_results`` hold, per dataset, 'imh_accept_rate', 'imh_ess_min' (the IMH chains'
            min bulk ESS over the globals, NaN without an estimate), 'imh_moved', 'imh_flag'
            (``imh_flagged``) and 'imh_pool_k' (the PSIS k̂ of the pool's weights).
        diagnostics : dict
            'accept_rate' (b, n_chains) - fraction of proposals accepted post-burnin.
            'log_w' (b, n_chains * n_steps) - the pool's log importance weights under the target.
            'ess' (b, D_g) - the IMH chains' bulk ESS, float64 on the cpu, NaN for padding.
            'moved' (b,) - the datasets the local moves ran on; 'move_accept' (b,) their move
            acceptance (NaN elsewhere).
            'suggested_n_samples' (b,) - advisory pool size reaching the
            sweep-calibrated effective-draw target at the measured acceptance
            (omitted when n_eff_target is None). Inference itself always runs at
            the user-specified pool size.
        """
        t0 = time.perf_counter()
        s_expected = self.n_chains * self.n_steps
        if proposal.n_samples != s_expected:
            raise ValueError(
                f'proposal has {proposal.n_samples} samples; '
                f'expected n_chains × n_steps = {s_expected}'
            )

        d, q = proposal.d, proposal.q
        d_corr = proposal.d_corr

        log_w = self._log_weights(proposal)   # (b, s)

        # Run chain - rfx travels with globals only for 'global' and 'joint'; 'marginal'
        # and 'laplace' redraw rfx from the conditional at the accepted globals
        sl_in = proposal.samples_l if self.mode in ('global', 'joint') else None
        sg_out, sl_out, idx_out, accept_rate = self._run_chains(log_w, proposal.samples_g, sl_in)
        state = self._laplace_state(idx_out) if self.mode == 'laplace' else {}
        # the ESS stays the IMH chains' (the gate's statistic): the move chains are hundreds of
        # short chains, whose bulk ESS stays near their number even when they do not move
        ess = bulk_ess(sg_out, self.n_chains)  # (b, D_g)
        ess_min = ess.nan_to_num(nan=math.inf).amin(-1)
        ess_min = torch.where(ess_min.isinf(), math.nan, ess_min)  # NaN: no dimension estimated
        moved = torch.zeros(ess.shape[0], dtype=torch.bool)
        move_accept = torch.full((ess.shape[0],), float('nan'), dtype=torch.float64)
        if self.moves is not None:
            moved = ess_min < self.moves.gate_ess
            if moved.any():
                sg_out, state, accept = self._apply_moves(
                    self.moves, proposal, sg_out, state, moved
                )
                move_accept[moved] = accept.cpu().double()

        # Attach rfx
        if self.mode == 'marginal':
            sl_out = self._sample_rfx_conditional(sg_out, d, q, d_corr)
        elif self.mode == 'laplace':
            sl_out = self._sample_rfx_laplace(state)
        # 'global' and 'joint': sl_out already set by _run_chains

        b, s_out = sg_out.shape[0], sg_out.shape[1]
        m = sl_out.shape[1]
        proposed = {
            'global': {'samples': sg_out, 'log_prob': sg_out.new_zeros(b, s_out)},
            'local': {'samples': sl_out, 'log_prob': sl_out.new_zeros(b, m, s_out)},
        }
        out = Proposal(proposed, has_sigma_eps=proposal.has_sigma_eps, d_corr=d_corr)
        # per dataset; after the local moves the IMH chains are gone from the draws, so these
        # can no longer be read off them
        a_bar = accept_rate.mean(-1)
        out.is_results = {
            'imh_accept_rate': a_bar,
            'imh_ess_min': ess_min,  # the IMH chains' (the moves' gate statistic)
            'imh_moved': moved,
            'imh_flag': imh_flagged(a_bar.cpu(), ess_min),
            # PSIS k̂ of the pool's weights; the evidence check reuses it
            'imh_pool_k': torch.from_numpy(psislw(log_w.detach().cpu().double().numpy())[1]),
        }
        if self.n_inner > 0:
            # pseudo-marginal chain: a rejected step repeats the state's rfx, which left the rfx
            # under-covered at low acceptance (large/huge ablation); an iterated-SIR move given
            # θ_g, which leaves p(rfx | θ_g, y) invariant, gives each kept state its own draw.
            # The pool pass (or the local move that produced it) already solved the Laplace
            # factors of every kept state: reuse them.
            is_ = self._is
            _, ffx, sigma_eps = is_._log_prior_globals(out)
            out.data['local']['samples'] = refresh_rfx_is2(
                ffx,
                out.sigma_rfx,
                sigma_eps,
                is_.y,
                is_.X,
                is_.Z,
                is_.mask_n,
                is_.mask_m,
                self.likelihood_family,
                out.rfx,
                is_.n_inner,
                L_corr=is_._get_l_corr(out),
                laplace=(state['modes'], state['chol']),
            )
        t1 = time.perf_counter()
        out.tpd = (proposal.tpd or 0.0) + (t1 - t0)
        diagnostics = {
            'accept_rate': accept_rate,
            'log_w': log_w,
            'ess': ess,
            'moved': moved,
            'move_accept': move_accept,
        }
        if self.n_eff_target is not None:
            diagnostics['suggested_n_samples'] = suggest_pool_size(accept_rate, self.n_eff_target)
        return out, diagnostics
