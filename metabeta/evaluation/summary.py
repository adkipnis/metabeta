import time
import logging
import torch
from tqdm import tqdm
from tabulate import tabulate

from metabeta.utils.evaluation import (
    EvaluationSummary,
    PerDatasetMetrics,
    AggregatedMetrics,
    dict_mean,
)
from metabeta.utils.results import Proposal
from metabeta.utils.dataloader import slice_batch, trim_batch_padding
from metabeta.evaluation import scores
from metabeta.evaluation.point import get_point_estimates
from metabeta.evaluation.predictive import (
    get_prior_samples,
    get_posterior_predictive,
    posterior_predictive_coverage,
)

logger = logging.getLogger(__name__)

EST_TYPE = 'mean'


def _t(label: str, t0: float) -> float:
    """Log elapsed time since t0 and return current time."""
    logger.debug('  %-30s %.2fs', label, time.perf_counter() - t0)
    return time.perf_counter()


def get_summary(
    proposal: Proposal,
    data: dict[str, torch.Tensor],
    likelihood_family: int = 0,
    compute_prior: bool = False,
    compute_pred_coverage: bool = True,
    dataset_chunk_size: int = 16,
) -> EvaluationSummary:
    t0 = time.perf_counter()
    logger.debug('get_summary: s=%d', proposal.n_samples)

    estimates = get_point_estimates(proposal, EST_TYPE)
    t0 = _t('point estimates', t0)
    ranks = scores.ranks(proposal, data)
    t0 = _t('fractional ranks', t0)

    # prior predictive fit (optional - costs two (b,m,n,s) materializations)
    prior_nll = None
    if compute_prior:
        prior_samples = get_prior_samples(data, proposal.n_samples, likelihood_family)
        pp_0 = get_posterior_predictive(prior_samples, data, likelihood_family)
        prior_nll = scores.nll(pp_0.log_prob(data['y'].unsqueeze(-1)), data['mask_n'])
        t0 = _t('prior NLL', t0)

    # Posterior predictive quantities, chunked over datasets to bound peak memory.
    # (b, m, n, s) tensors can be several GB for MCMC (s≈4000); process chunk datasets at a time.
    # m and n are padded to the split-wide max (huge splits: 200 × 150 padded slots vs
    # <= 3000 real observations per dataset), so the chunk is additionally capped to keep
    # one padded (chunk, m, n, s) tensor at ~1 GB float32 - each iteration materializes
    # about three of them (predictive params, log_p, log_w).
    b = proposal.samples_g.shape[0]
    m_pad, n_pad = data['y'].shape[1], data['y'].shape[2]
    budget = 250_000_000   # elements per (chunk, m, n, s) tensor
    mem_cap = max(1, budget // max(m_pad * n_pad * proposal.n_samples, 1))
    chunk = min(dataset_chunk_size, b, mem_cap)
    logger.debug('  %-30s b=%d chunk=%d', 'predictive (chunked)', b, chunk)
    posterior_nlls, loo_nlls, loo_ks, pp_fits = [], [], [], []
    pp_covs, pp_widths = [], []
    t_pp = t_logp = t_nll = t_loo = t_fit = t_cov = 0.0

    for start in range(0, b, chunk):
        end = min(start + chunk, b)
        tqdm.write(f'  predictive checks: {end}/{b} datasets', end='\r')
        # trim the chunk to its own padding; the (chunk, m, n, s) tensors below scale with it
        d_c = trim_batch_padding(slice_batch(data, start, end))
        p_c = proposal.slice_b(start, end).resize_groups(d_c['mask_n'].shape[1])

        tc = time.perf_counter()
        pp_c = get_posterior_predictive(p_c, d_c, likelihood_family)
        t_pp += time.perf_counter() - tc

        tc = time.perf_counter()
        log_p_c = pp_c.log_prob(d_c['y'].unsqueeze(-1))   # (chunk, m, n, s)
        t_logp += time.perf_counter() - tc

        tc = time.perf_counter()
        posterior_nlls.append(scores.nll(log_p_c, d_c['mask_n'], p_c.weights))
        t_nll += time.perf_counter() - tc

        tc = time.perf_counter()
        loo_nll_c, loo_k_c = scores.loo(log_p_c, d_c['mask_n'], p_c.weights)
        del log_p_c   # free before next chunk
        t_loo += time.perf_counter() - tc
        loo_nlls.append(loo_nll_c)
        loo_ks.append(loo_k_c)

        tc = time.perf_counter()
        pp_fits.append(scores.predictive_fit(pp_c, d_c, p_c.weights, likelihood_family))
        t_fit += time.perf_counter() - tc

        if compute_pred_coverage:
            tc = time.perf_counter()
            cov_c, wid_c = posterior_predictive_coverage(pp_c, d_c, w=p_c.weights)
            pp_covs.append(cov_c)
            pp_widths.append(wid_c)
            t_cov += time.perf_counter() - tc

    tqdm.write(f'  predictive checks: {b}/{b} datasets - done')
    logger.debug('  %-30s %.2fs', 'linear predictor (eta)', t_pp)
    logger.debug('  %-30s %.2fs', 'log_prob', t_logp)
    logger.debug('  %-30s %.2fs', 'posterior NLL', t_nll)
    logger.debug('  %-30s %.2fs', 'PSIS-LOO NLL', t_loo)
    logger.debug('  %-30s %.2fs', 'pp fit (R²/AUC/deviance)', t_fit)
    if compute_pred_coverage:
        logger.debug('  %-30s %.2fs', 'predictive coverage/width', t_cov)

    per_dataset = PerDatasetMetrics(
        posterior_nll=torch.cat(posterior_nlls),
        loo_nll=torch.cat(loo_nlls),
        loo_k_share=torch.cat(loo_ks),
        pp_fit=torch.cat(pp_fits) if pp_fits else None,
        pp_cov_coverage=torch.cat(pp_covs, dim=-1) if pp_covs else None,
        pp_cov_width=torch.cat(pp_widths, dim=-1) if pp_widths else None,
        sample_efficiency=proposal.efficiency,
        pareto_k=proposal.pareto_k,
        prior_nll=prior_nll,
    )
    aggregated = AggregatedMetrics(
        **scores.parameter_scores(ranks, estimates, scores.truths(data)),
        ranks=ranks,
        estimates=estimates,
    )
    return EvaluationSummary(per_dataset=per_dataset, aggregated=aggregated, tpd=proposal.tpd)


def summary_table(
    s: EvaluationSummary,
    likelihood_family: int = 0,
    exclude_from_average: tuple[str, ...] = (),
) -> str:
    ag, pd = s.aggregated, s.per_dataset
    long = long_table(ag.corr, ag.nrmse, ag.ece, ag.eace, exclude_from_average)
    fit_labels = {0: 'Median pp R²', 1: 'Median pp AUC', 2: 'Median pp Deviance'}
    flat = flat_table(
        s.tpd,
        pd.mloonll,
        pd.mfit,
        fit_labels.get(likelihood_family, 'Median pp R²'),
        pd.meff,
        pd.mk,
        pd.mloo_k_share,
        pd.pp_eace,
        pd.pp_width_90,
    )
    return long + '\n' + flat


def long_table(
    corr: dict[str, torch.Tensor],
    nrmse: dict[str, torch.Tensor],
    ece: dict[str, torch.Tensor],
    eace: dict[str, torch.Tensor],
    exclude_from_average: tuple[str, ...] = (),
) -> str:
    """Per-parameter-class table plus a dimension-weighted 'Average' row.

    ``exclude_from_average`` drops parameter classes (e.g. 'corr_rfx') from the Average
    row only; their per-class rows stay. The default keeps every class, as before.
    """
    names = {
        'ffx': 'FFX',
        'sigma_rfx': 'Sigma(RFX)',
        'sigma_eps': 'Sigma(Eps)',
        'corr_rfx': 'Corr(RFX)',
        'rfx': 'RFX',
    }

    def to_float(v: str | torch.Tensor) -> str | float:
        return torch.nanmean(v).item() if isinstance(v, torch.Tensor) else v

    keys = [k for k in names if k in corr]
    rows = [
        [to_float(x) for x in [names[k], corr[k], nrmse[k], ece.get(k), eace.get(k)]] for k in keys
    ]

    def keep(td: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v for k, v in td.items() if k not in exclude_from_average}

    rows.append(
        [
            'Average',
            dict_mean(keep(corr)),
            dict_mean(keep(nrmse)),
            dict_mean(keep(ece)),
            dict_mean(keep(eace)),
        ]
    )
    excluded = [names.get(k, k) for k in exclude_from_average if k in corr]
    note = f'\n(Average excludes {", ".join(excluded)})' if excluded else ''
    return (
        '\n'
        + tabulate(
            rows,
            headers=['', 'R', 'NRMSE', 'ECE', 'EACE'],
            floatfmt='.3f',
            tablefmt='simple',
            missingval='-',
        )
        + note
        + '\n'
    )


def flat_table(
    tpd: float | None = None,
    mloonll: float | None = None,
    mfit: float | None = None,
    fit_label: str = 'Median pp R²',
    meff: float | None = None,
    mk: float | None = None,
    mloo_k_share: float | None = None,
    pp_eace: float | None = None,
    pp_width_90: float | None = None,
) -> str:
    # in-sample ppNLL omitted (optimistic; use LOO NLL instead)
    rows = [
        row
        for row in [
            ['Estimation time / ds [s]', tpd],
            ['Pred. EACE', pp_eace],
            ['Median 90% pred. width', pp_width_90],
            ['Median LOO-NLL', mloonll],
            ['Median share LOO k̂ > 0.7', mloo_k_share],
            [fit_label, mfit],
        ]
        if row[1] is not None
    ]
    result = tabulate(rows, floatfmt='.3f', tablefmt='simple')
    return f'{result}\n'
