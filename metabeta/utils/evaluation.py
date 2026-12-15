import os
from typing import TYPE_CHECKING
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

from metabeta.utils.families import POISSON_ETA_CLIP_MAX, sample_sigma_torch
from metabeta.utils.fits import REFERENCE_TAG, fit_path, load_fits

if TYPE_CHECKING:
    from metabeta.utils.api import ScaleInfo
    from metabeta.utils.results import Proposal


@dataclass
class PerDatasetMetrics:
    """Per-dataset tensors (shape B or n_alphas×B). Safe to subset by a boolean mask."""

    posterior_nll: torch.Tensor                   # (B,)
    loo_nll: torch.Tensor | None = None           # (B,)
    loo_pareto_k: torch.Tensor | None = None      # (B,)
    pp_fit: torch.Tensor | None = None            # (B,)  R² | AUC | deviance
    pp_cov_coverage: torch.Tensor | None = None   # (n_alphas, B)
    pp_cov_width: torch.Tensor | None = None      # (n_alphas, B)
    sample_efficiency: torch.Tensor | None = None   # (B,)
    pareto_k: torch.Tensor | None = None          # (B,)
    prior_nll: torch.Tensor | None = None         # (B,)  only when compute_prior=True

    @property
    def mnll(self) -> float:
        return float(self.posterior_nll.median())

    @property
    def mloonll(self) -> float | None:
        return _finite_median(self.loo_nll) if self.loo_nll is not None else None

    @property
    def mloo_k(self) -> float | None:
        return float(self.loo_pareto_k.nanmedian()) if self.loo_pareto_k is not None else None

    @property
    def mfit(self) -> float | None:
        return float(self.pp_fit.nanmedian()) if self.pp_fit is not None else None

    @property
    def meff(self) -> float | None:
        return (
            float(self.sample_efficiency.median()) if self.sample_efficiency is not None else None
        )

    @property
    def mk(self) -> float | None:
        return float(self.pareto_k.median()) if self.pareto_k is not None else None

    @property
    def pp_eace(self) -> float | None:
        if self.pp_cov_coverage is None:
            return None
        from metabeta.evaluation.intervals import ALPHAS

        n = min(len(ALPHAS), self.pp_cov_coverage.shape[0])
        nominals = self.pp_cov_coverage.new_tensor([1.0 - a for a in ALPHAS[:n]])
        err = (self.pp_cov_coverage[:n] - nominals.unsqueeze(-1)).abs()  # (n, B)
        return float(err.mean(dim=0).median())

    @property
    def pp_width_90(self) -> float | None:
        if self.pp_cov_width is None:
            return None
        from metabeta.evaluation.intervals import ALPHAS

        try:
            idx = ALPHAS.index(0.1)
        except ValueError:
            idx = 0
        return float(self.pp_cov_width[idx].median())

    def subset(self, mask: np.ndarray) -> 'PerDatasetMetrics':
        idx = torch.from_numpy(mask)
        s1 = lambda t: None if t is None else t[idx]       # noqa: E731
        s2 = lambda t: None if t is None else t[:, idx]    # noqa: E731
        return PerDatasetMetrics(
            posterior_nll=self.posterior_nll[idx],
            loo_nll=s1(self.loo_nll),
            loo_pareto_k=s1(self.loo_pareto_k),
            pp_fit=s1(self.pp_fit),
            pp_cov_coverage=s2(self.pp_cov_coverage),
            pp_cov_width=s2(self.pp_cov_width),
            sample_efficiency=s1(self.sample_efficiency),
            pareto_k=s1(self.pareto_k),
            prior_nll=s1(self.prior_nll),
        )


@dataclass
class AggregatedMetrics:
    """Metrics already aggregated over datasets. Not meaningfully subsettable."""

    corr: dict[str, torch.Tensor]
    nrmse: dict[str, torch.Tensor]
    coverage: dict[float, dict[str, torch.Tensor]]
    ece: dict[str, torch.Tensor]    # mean |coverage_error| over alphas, per param dim
    eace: dict[str, torch.Tensor]   # mean abs|coverage_error| over alphas
    lcr: dict[str, torch.Tensor]    # mean log-coverage-ratio over alphas
    abs_lcr: dict[str, torch.Tensor]
    estimates: dict[str, torch.Tensor]
    rfx_joint_ece: float | None = None
    rfx_joint_eace: float | None = None


_SUMMARY_VERSION = 2


def _finite_median(tensor: torch.Tensor) -> float | None:
    finite = tensor[torch.isfinite(tensor)]
    if finite.numel() == 0:
        return None
    return float(finite.median())


@dataclass
class EvaluationSummary:
    per_dataset: PerDatasetMetrics
    aggregated: AggregatedMetrics
    tpd: float | None = None

    def subset(self, mask: np.ndarray) -> 'EvaluationSummary':
        """Return a new summary with per-dataset fields filtered by a boolean mask.

        Aggregated fields (coverage, corr, nrmse, ece, ...) are carried over unchanged
        - they reflect the original population and are not re-aggregated.
        """
        return EvaluationSummary(
            per_dataset=self.per_dataset.subset(mask),
            aggregated=self.aggregated,
            tpd=self.tpd,
        )

    def save(self, path: Path | str) -> None:
        # write-then-rename, so a concurrent reader never loads a partial file
        path = Path(path)
        tmp = path.with_name(f'{path.name}.tmp{os.getpid()}')
        pd, ag = self.per_dataset, self.aggregated
        torch.save(
            {
                '_version': _SUMMARY_VERSION,
                # PerDatasetMetrics
                'posterior_nll': pd.posterior_nll,
                'loo_nll': pd.loo_nll,
                'loo_pareto_k': pd.loo_pareto_k,
                'pp_fit': pd.pp_fit,
                'pp_cov_coverage': pd.pp_cov_coverage,
                'pp_cov_width': pd.pp_cov_width,
                'sample_efficiency': pd.sample_efficiency,
                'pareto_k': pd.pareto_k,
                'prior_nll': pd.prior_nll,
                # AggregatedMetrics
                'corr': ag.corr,
                'nrmse': ag.nrmse,
                'coverage': ag.coverage,
                'ece': ag.ece,
                'eace': ag.eace,
                'lcr': ag.lcr,
                'abs_lcr': ag.abs_lcr,
                'estimates': ag.estimates,
                'rfx_joint_ece': ag.rfx_joint_ece,
                'rfx_joint_eace': ag.rfx_joint_eace,
                # top-level
                'tpd': self.tpd,
            },
            tmp,
        )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path | str) -> 'EvaluationSummary':
        d = torch.load(path, weights_only=False)
        v = d.get('_version')
        if v != _SUMMARY_VERSION:
            raise ValueError(f'unsupported summary version: {v}')
        per_dataset = PerDatasetMetrics(
            posterior_nll=d['posterior_nll'],
            loo_nll=d.get('loo_nll'),
            loo_pareto_k=d.get('loo_pareto_k'),
            pp_fit=d.get('pp_fit'),
            pp_cov_coverage=d.get('pp_cov_coverage'),
            pp_cov_width=d.get('pp_cov_width'),
            sample_efficiency=d.get('sample_efficiency'),
            pareto_k=d.get('pareto_k'),
            prior_nll=d.get('prior_nll'),
        )
        aggregated = AggregatedMetrics(
            corr=d['corr'],
            nrmse=d['nrmse'],
            coverage=d['coverage'],
            ece=d['ece'],
            eace=d['eace'],
            lcr=d['lcr'],
            abs_lcr=d['abs_lcr'],
            estimates=d['estimates'],
            rfx_joint_ece=d.get('rfx_joint_ece'),
            rfx_joint_eace=d.get('rfx_joint_eace'),
        )
        return cls(per_dataset=per_dataset, aggregated=aggregated, tpd=d.get('tpd'))


# NUTS convergence (Vehtari et al. 2021, Bayesian Analysis 16(2), doi:10.1214/20-BA1221):
# rank-normalised R-hat <= 1.01 and bulk and tail ESS >= 400 for every sampled variable.
# Divergences must be absent; at the highest budget level a rate of 0.1 % is tolerated, since
# with target_accept 0.99 a divergence is a tiny step-size artefact rather than a missed
# region. Tree-depth saturation is an efficiency signal and is reported, not filtered.
RHAT_MAX = 1.01
ESS_MIN = 400
DIVERGENCE_RATE_MAX = {0: 0.0, 1: 0.0, 2: 1e-3}


NUTS_DIAG_KEYS = ('rhat', 'ess', 'ess_tail', 'divergences', 'draws', 'level')


def nuts_checks(diag: dict[str, np.ndarray], prefix: str) -> dict[str, np.ndarray]:
    """The four checks of the convergence criterion, each a boolean mask (shape b).

    ``diag`` holds the ``{prefix}_*`` arrays (numpy or CPU tensors) with the dataset axis
    first: ``rhat``, ``ess``, ``ess_tail`` (b, n_params; padded entries <= 0 are ignored),
    ``divergences`` (b, chains), ``draws`` and ``level`` (b,).
    """

    def stat(key: str, fn) -> np.ndarray:
        a = np.array(diag[f'{prefix}_{key}'], dtype=np.float64)
        a[a <= 0] = np.nan
        return fn(a, axis=-1)

    divergences = np.asarray(diag[f'{prefix}_divergences'])  # (b, chains)
    total = divergences.shape[-1] * np.asarray(diag[f'{prefix}_draws']).reshape(-1)
    levels = np.asarray(diag[f'{prefix}_level']).reshape(-1).astype(int)
    div_max = np.array([DIVERGENCE_RATE_MAX[level] for level in levels])
    return {
        'rhat': stat('rhat', np.nanmax) <= RHAT_MAX,
        'ess': stat('ess', np.nanmin) >= ESS_MIN,
        'ess_tail': stat('ess_tail', np.nanmin) >= ESS_MIN,
        'divergences': divergences.sum(-1) / total <= div_max,
    }


def nuts_converged(diag: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    """Boolean mask (shape b) of NUTS runs that pass every check of ``nuts_checks``."""
    return np.logical_and.reduce(list(nuts_checks(diag, prefix).values()))


def reference_converged(data_path: Path) -> np.ndarray | None:
    """``nuts_converged`` of the reference fit next to ``data_path``; None without one.

    Reads only the diagnostic arrays, never the multi-GB posterior draws.
    """
    if not fit_path(data_path, REFERENCE_TAG).exists():
        return None
    keys = [f'{REFERENCE_TAG}_{k}' for k in NUTS_DIAG_KEYS]
    return nuts_converged(load_fits(data_path, REFERENCE_TAG, keys=keys), REFERENCE_TAG)


def simulator_clipped(data_path: Path) -> np.ndarray:
    """Datasets of a simulated Poisson file whose true linear predictor exceeds
    POISSON_ETA_CLIP_MAX at some observation; all False for other families and for real data.

    The simulator draws those counts from exp(min(η, POISSON_ETA_CLIP_MAX)), and MB, IS² and AGQ
    evaluate that clipped likelihood, but PyMC's NUTS, ADVI and Pathfinder fit the exact
    pm.Poisson(exp(η)): there the references target another posterior, so comparisons with
    them or with the generating parameters leave these datasets out.
    """
    with np.load(data_path, allow_pickle=True) as raw:
        if 'ffx' not in raw.files or int(raw['likelihood_family'].max()) != 2:
            return np.zeros(len(raw['y']), dtype=bool)
        X, groups, ffx, rfx, n = (raw[k] for k in ('X', 'groups', 'ffx', 'rfx', 'n'))
    # padded random-effect columns are zero, so Z = X[..., :q] for every dataset
    alpha = np.take_along_axis(rfx, groups[..., None].astype(np.int64), axis=1)
    eta = np.einsum('bnd,bd->bn', X, ffx) + np.einsum('bnq,bnq->bn', X[..., : rfx.shape[-1]], alpha)
    eta[np.arange(eta.shape[1]) >= n[:, None]] = -np.inf
    return eta.max(-1) > POISSON_ETA_CLIP_MAX


def subset_proposal(proposal: 'Proposal', mask: np.ndarray) -> 'Proposal':
    """Return a new Proposal restricted to datasets selected by a boolean mask."""
    from metabeta.utils.results import Proposal

    idx = torch.from_numpy(mask)
    new_data = {src: {k: v[idx] for k, v in inner.items()} for src, inner in proposal.data.items()}
    corr = proposal._corr_rfx[idx] if proposal._corr_rfx is not None else None
    sub = Proposal(
        new_data,
        has_sigma_eps=proposal.has_sigma_eps,
        d_corr=proposal.d_corr,
        corr_rfx=corr,
    )
    sub.reff = proposal.reff
    sub.tpd = proposal.tpd
    sub.is_results = {
        k: v[idx] if torch.is_tensor(v) else v for k, v in proposal.is_results.items()
    }
    return sub


def make_prior_proposal(result: object, n_samples: int = 1000) -> 'Proposal':
    """Sample from the prior distributions stored in result, in original-scale units."""
    from metabeta.utils.results import Proposal

    pp, si = result.prior_params, result.scale_info  # type: ignore[attr-defined]
    sd_y = si.y_std
    d = len(result.param_names['ffx'])  # type: ignore[attr-defined]
    q = len(result.param_names['sigma_rfx'])  # type: ignore[attr-defined]

    tau_f = torch.tensor(pp['tau_ffx'][0, :d], dtype=torch.float32) * sd_y
    nu_f = torch.tensor(pp['nu_ffx'][0, :d], dtype=torch.float32) * sd_y
    tau_r = torch.tensor(pp['tau_rfx'][0, :q], dtype=torch.float32) * sd_y

    ffx = torch.distributions.Normal(nu_f, tau_f).sample((n_samples,))
    srfx = torch.distributions.HalfNormal(tau_r).sample((n_samples,))
    seps = torch.distributions.HalfNormal(torch.tensor([2.5 * sd_y])).sample((n_samples,))

    ffx_orig = si.to_original_scale(ffx)
    samples_g = torch.cat([ffx_orig, srfx, seps], dim=-1).unsqueeze(0)  # (1, S, d+q+1)
    return Proposal(
        proposed={
            'global': {'samples': samples_g, 'log_prob': torch.zeros(1, n_samples)},
            'local': {
                'samples': torch.zeros(1, 1, n_samples, q),
                'log_prob': torch.zeros(1, 1, n_samples),
            },
        },
        has_sigma_eps=True,
    )


def make_prior_pdfs(
    result: object, n_grid: int = 500, batch_index: int = 0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Compute analytical prior PDFs in original-scale units, one per global parameter.

    Returns (x_grid, density) pairs ordered as: ffx[0..d-1], sigma_rfx[0..q-1], sigma_eps.
    The transform to original scale is applied analytically so the curves are exact
    (no sampling noise), matching the distributions described in posterior_summary.

    batch_index selects which prior variant to use when prior_params has multiple rows
    (e.g. from a batched-priors sample() call).
    """
    from scipy.stats import expon, norm, halfnorm, t as student_t
    from metabeta.utils.constants import FFX_FAMILIES, SIGMA_FAMILIES, STUDENT_DF

    pp, si = result.prior_params, result.scale_info  # type: ignore[attr-defined]
    sd_y = float(si.y_std)
    d = len(result.param_names['ffx'])  # type: ignore[attr-defined]
    q = len(result.param_names['sigma_rfx'])  # type: ignore[attr-defined]
    bi = batch_index

    tau_r = np.asarray(pp['tau_rfx'][bi, :q], dtype=float) * sd_y

    fam_ffx_id = int(pp['family_ffx'][bi]) if 'family_ffx' in pp else 0
    fam_rfx_id = int(pp['family_sigma_rfx'][bi]) if 'family_sigma_rfx' in pp else 0
    fam_ffx = FFX_FAMILIES[fam_ffx_id] if fam_ffx_id < len(FFX_FAMILIES) else 'normal'
    fam_rfx = SIGMA_FAMILIES[fam_rfx_id] if fam_rfx_id < len(SIGMA_FAMILIES) else 'halfnormal'

    def _sym_pdf(mu: float, sigma: float, fam: str) -> tuple[np.ndarray, np.ndarray]:
        span = max(sigma * 6, 1e-9)
        xg = np.linspace(mu - span, mu + span, n_grid)
        if fam == 'normal':
            return xg, norm.pdf(xg, loc=mu, scale=sigma)
        return xg, student_t.pdf(xg, df=STUDENT_DF, loc=mu, scale=sigma)

    def _half_pdf(tau: float, fam: str) -> tuple[np.ndarray, np.ndarray]:
        span = max(tau * 6, 1e-9)
        xg = np.linspace(0.0, span, n_grid)
        if fam == 'halfnormal':
            return xg, halfnorm.pdf(xg, scale=tau)
        if fam == 'exponential':
            return xg, expon.pdf(xg, scale=tau)
        return xg, np.where(xg >= 0, 2 * student_t.pdf(xg, df=STUDENT_DF, loc=0, scale=tau), 0.0)

    pdfs: list[tuple[np.ndarray, np.ndarray]] = []

    # FFX: to_original_scale is linear, so the priors map in closed form (exact for normal priors)
    loc_f, scale_f = si.ffx_prior_to_original(pp['nu_ffx'][bi, :d], pp['tau_ffx'][bi, :d])
    for j in range(d):
        pdfs.append(_sym_pdf(float(loc_f[j]), float(scale_f[j]), fam_ffx))

    # sigma_rfx and correlations: Σ ↦ A Σ Aᵀ (ScaleInfo.sd_corr_to_original). An effect whose row
    # of A has one entry keeps its prior family, its SD scaled by |A_kk| (1/s_k for a slope).
    # A row that mixes effects (the random intercept once a random slope sits on a centered
    # predictor) has no closed form: its SD and correlations are pushed through A from prior draws.
    A = si.rfx_map()  # (q, q)
    mixed = (A != 0).sum(axis=1) > 1  # (q,)
    if mixed.any():
        sigma_mc, corr_mc = _draw_rfx_prior(tau_r, fam_rfx_id, float(pp['eta_rfx'].ravel()[bi]))
        _, corr_orig = si.sd_corr_to_original(torch.from_numpy(sigma_mc), torch.from_numpy(corr_mc))
    for j in range(q):
        if mixed[j]:
            pdfs.append(_mixed_sd_pdf(A, j, sigma_mc, corr_mc, float(tau_r[j]), fam_rfx_id))
        else:
            pdfs.append(_half_pdf(float(tau_r[j] * abs(A[j, j])), fam_rfx))

    # sigma_eps
    if result.proposal.has_sigma_eps:  # type: ignore[attr-defined]
        tau_e = float(np.asarray(pp['tau_eps']).ravel()[bi]) * sd_y
        fam_eps_id = (
            int(np.asarray(pp['family_sigma_eps']).ravel()[bi]) if 'family_sigma_eps' in pp else 0
        )
        fam_eps = SIGMA_FAMILIES[fam_eps_id] if fam_eps_id < len(SIGMA_FAMILIES) else 'halfstudent'
        pdfs.append(_half_pdf(tau_e, fam_eps))

    # LKJ marginals for correlation parameters, in the plot's lower-triangle order
    # Under LKJ(eta), each off-diagonal rho has marginal (1+rho)/2 ~ Beta(alpha, alpha)
    # where alpha = eta + (q-2)/2.  Jacobian of rho = 2x-1 gives p(rho) = p_Beta(x) / 2.
    pairs = [(i, j) for i in range(q) for j in range(i)]
    if pairs and 'eta_rfx' in pp:
        from scipy.stats import beta as beta_dist

        eta = float(np.asarray(pp['eta_rfx']).ravel()[bi])
        alpha = eta + (q - 2) / 2
        xg = np.linspace(-1.0, 1.0, n_grid)
        pdf_lkj = beta_dist.pdf((1 + xg) / 2, alpha, alpha) / 2
        for i, j in pairs:
            if mixed[i] or mixed[j]:
                pdfs.append(_corr_kde_pdf(corr_orig[:, i, j].numpy(), n_grid))
            else:
                pdfs.append((xg, pdf_lkj))

    return pdfs


def _draw_rfx_prior(
    tau: np.ndarray, family: int, eta: float, n: int = 200_000
) -> tuple[np.ndarray, np.ndarray]:
    """Random-effect SDs (n, q) and correlations (n, q, q) drawn from the prior (SDs from
    `family` with scales `tau`, correlations LKJ(eta), or none for eta = 0). A fixed seed on a
    forked generator keeps the overlay reproducible and leaves the caller's random stream
    untouched."""
    q = len(tau)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        scale = torch.tensor(tau, dtype=torch.float64).unsqueeze(0)  # (1, q)
        sigma = sample_sigma_torch(scale, torch.tensor([family]), (n,))[:, 0]  # (n, q)
        if eta > 0:
            L = torch.distributions.LKJCholesky(q, concentration=eta).sample((n,))
            corr = L @ L.mT  # (n, q, q)
        else:
            corr = torch.eye(q, dtype=torch.float64).expand(n, q, q)
    return sigma.numpy(), corr.double().numpy()


def _mixed_sd_pdf(
    A: np.ndarray,
    j: int,
    sigma: np.ndarray,
    corr: np.ndarray,
    tau: float,
    family: int,
    cells: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Density of the original-scale SD s_j = √(A Σ Aᵀ)_jj, with Σ = diag(σ) R diag(σ), for a
    row j of A that mixes effects, from prior draws of the SDs `sigma` and correlations `corr`.

    Given the other SDs and the correlations, s_j² = a σ_j² + 2 b σ_j + c is quadratic in σ_j.
    Thus, P(s_j <= s) is the prior mass of σ_j between the two roots, in closed form. We average
    this conditional CDF over the draws (Rao-Blackwellization) and difference it on `cells`
    cells, uniform in log s over the draws' 0.05%-99.95% quantiles. Note that each draw still
    adds a narrow spike where its σ_j reaches the floor of s_j, so the curve is smooth only with
    many draws (e.g. 200,000) on coarse cells (e.g. 100).
    """
    from scipy.stats import expon, halfnorm, t as student_t
    from metabeta.utils.constants import STUDENT_DF

    # the prior CDF of σ_j at x >= 0, in the order of SIGMA_FAMILIES
    prior_cdf = (
        lambda x: halfnorm.cdf(x, scale=tau),
        lambda x: 2 * student_t.cdf(x, df=STUDENT_DF, scale=tau) - 1,
        lambda x: expon.cdf(x, scale=tau),
    )[family]
    a = A[j, j] ** 2
    u = A[j] * sigma  # (n, q)
    u[:, j] = 0.0
    b = A[j, j] * np.einsum('nk,nk->n', corr[:, j], u)  # (n,)
    c = np.einsum('nk,nkl,nl->n', u, corr, u)  # (n,)
    m = np.maximum(c - b**2 / a, 0.0)  # (n,) the floor of s_j² over σ_j
    s = np.sqrt(a * sigma[:, j] ** 2 + 2 * b * sigma[:, j] + c)  # (n,)
    edges = np.exp(np.linspace(*np.log(np.quantile(s, [0.0005, 0.9995])), cells + 1))
    cdf = np.zeros(cells + 1)
    # chunks of draws keep the (draws, edges) arrays near a million entries
    for rows in np.array_split(np.arange(len(s)), max(1, len(s) * len(edges) // 2**20)):
        half_width = np.sqrt(np.maximum(edges**2 - m[rows, None], 0.0) / a)  # (r, e)
        center = -b[rows, None] / a  # (r, 1)
        lo = np.maximum(center - half_width, 0.0)
        hi = np.maximum(center + half_width, 0.0)
        cdf += (prior_cdf(hi) - prior_cdf(lo)).sum(axis=0)
    cdf /= len(s)
    return np.sqrt(edges[1:] * edges[:-1]), np.diff(cdf) / np.diff(edges)


def _corr_kde_pdf(draws: np.ndarray, n_grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Density of Monte Carlo draws of a correlation on (-1, 1).

    The Gaussian KDE runs on the unbounded scale z = atanh x, so mass piled at a bound is
    resolved, and maps back with the Jacobian dz/dx; the grid is uniform in z over the draws'
    0.05%-99.95% quantiles."""
    from scipy.stats import gaussian_kde

    z = np.arctanh(draws)
    zg = np.linspace(*np.quantile(z, [0.0005, 0.9995]), n_grid)
    xg = np.tanh(zg)
    return xg, gaussian_kde(z)(zg) / (1 - xg**2)


def dict_mean(td: dict[str, torch.Tensor]) -> float:
    values = list(td.values())
    if not values:
        return float('nan')
    for i, v in enumerate(values):
        if v.dim() == 0:
            values[i] = v.unsqueeze(0)
    cat = torch.cat(values)
    if cat.numel() == 0 or torch.isnan(cat).all():
        return float('nan')
    return torch.nanmean(cat).item()
