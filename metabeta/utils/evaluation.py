import os
from typing import TYPE_CHECKING
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

from metabeta.utils.families import POISSON_ETA_CLIP_MAX
from metabeta.utils.fits import REFERENCE_TAG, fit_path, load_fits

if TYPE_CHECKING:
    from metabeta.utils.results import Proposal


@dataclass
class PerDatasetMetrics:
    """Per-dataset tensors (shape B or n_alphas×B). Safe to subset by a boolean mask."""

    posterior_nll: torch.Tensor                   # (B,)
    loo_nll: torch.Tensor | None = None           # (B,)
    loo_k_share: torch.Tensor | None = None       # (B,)  share of outcomes with k̂ > 0.7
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
    def mloo_k_share(self) -> float | None:
        return float(self.loo_k_share.nanmedian()) if self.loo_k_share is not None else None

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
        from metabeta.evaluation.predictive import ALPHAS

        n = min(len(ALPHAS), self.pp_cov_coverage.shape[0])
        nominals = self.pp_cov_coverage.new_tensor([1.0 - a for a in ALPHAS[:n]])
        err = (self.pp_cov_coverage[:n] - nominals.unsqueeze(-1)).abs()  # (n, B)
        return float(err.mean(dim=0).median())

    @property
    def pp_width_90(self) -> float | None:
        if self.pp_cov_width is None:
            return None
        from metabeta.evaluation.predictive import ALPHAS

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
            loo_k_share=s1(self.loo_k_share),
            pp_fit=s1(self.pp_fit),
            pp_cov_coverage=s2(self.pp_cov_coverage),
            pp_cov_width=s2(self.pp_cov_width),
            sample_efficiency=s1(self.sample_efficiency),
            pareto_k=s1(self.pareto_k),
            prior_nll=s1(self.prior_nll),
        )


@dataclass
class AggregatedMetrics:
    """Metrics pooled over datasets (scores.parameter_scores), with the ranks and posterior means
    they come from. Not meaningfully subsettable."""

    corr: dict[str, torch.Tensor]       # (p,) per class
    nrmse: dict[str, torch.Tensor]
    ece: dict[str, torch.Tensor]
    eace: dict[str, torch.Tensor]
    ranks: dict[str, torch.Tensor]      # (B, p), rfx (B, m, q), NaN where inactive
    estimates: dict[str, torch.Tensor]  # posterior means


# 3: the metrics of BayesVet (#101)
_SUMMARY_VERSION = 3

# every summary cache ends in it, so that a cache of v2's metrics is never read or overwritten
SUMMARY_SUFFIX = '.bv.pt'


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
        path = Path(path)
        if not path.name.endswith(SUMMARY_SUFFIX):
            raise ValueError(f'a summary cache ends in {SUMMARY_SUFFIX}, not {path.name}')
        # write-then-rename, so a concurrent reader never loads a partial file
        tmp = path.with_name(f'{path.name}.tmp{os.getpid()}')
        pd, ag = self.per_dataset, self.aggregated
        torch.save(
            {
                '_version': _SUMMARY_VERSION,
                # PerDatasetMetrics
                'posterior_nll': pd.posterior_nll,
                'loo_nll': pd.loo_nll,
                'loo_k_share': pd.loo_k_share,
                'pp_fit': pd.pp_fit,
                'pp_cov_coverage': pd.pp_cov_coverage,
                'pp_cov_width': pd.pp_cov_width,
                'sample_efficiency': pd.sample_efficiency,
                'pareto_k': pd.pareto_k,
                'prior_nll': pd.prior_nll,
                # AggregatedMetrics
                'corr': ag.corr,
                'nrmse': ag.nrmse,
                'ece': ag.ece,
                'eace': ag.eace,
                'ranks': ag.ranks,
                'estimates': ag.estimates,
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
            loo_k_share=d.get('loo_k_share'),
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
            ece=d['ece'],
            eace=d['eace'],
            ranks=d['ranks'],
            estimates=d['estimates'],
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
