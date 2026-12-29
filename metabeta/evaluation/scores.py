"""scores.py adapts metabeta's posteriors and batches to BayesVet, which computes the metrics.

BayesVet takes the draws of b posteriors as (b, s, p), their weights as (b, s) and the ground
truth or outcomes as (b, p), with NaN where a parameter or outcome is absent. Each parameter
class keeps its own columns here, and the random effects put the (dataset, group) pairs on the
batch axis, so that a class's scores pool over datasets and groups.

The scores across datasets come from the ranks and posterior means, which the evaluation summary
stores, so that the summaries of several batches merge by concatenation. The means enter
BayesVet as posteriors of one draw.

contents:
---------
truths            gets the ground truth per class, NaN where inactive
ranks             gets the fractional ranks of the ground truth per class
parameter_scores  gets r, NRMSE, ECE and EACE per class from the ranks and means
stack             stacks the classes into one array with its parameter names, for a plot
nll               scores the posterior predictive in-sample
loo               scores the posterior predictive by PSIS-LOO
predictive_fit    scores the predictive means by R² or AUC (deviance for counts)
agreement         scores a method's marginal posteriors against a reference's, per dataset
split_agreement   scores a method against halves of a reference's chains, per dataset
chain_split_null  scores half of a reference's chains against the other half, per dataset
"""

from __future__ import annotations

import numpy as np
import torch
from torch import distributions as D

from bayesvet import agreement as marginals
from bayesvet import correctness, nulls, prediction
from metabeta.evaluation.predictive import posterior_predictive_deviance
from metabeta.utils.regularization import corr_to_lower
from metabeta.utils.results import Proposal, get_corr_rfx_names, get_names

# a k̂ above it marks an outcome whose PSIS-LOO estimate is unreliable (Vehtari et al., 2024)
LOO_K_MAX = 0.7

# the quantiles of the rank-MAD, which stays as v2's code (#101)
RANK_MAD_QUANTILES = np.array([0.10, 0.25, 0.50, 0.75, 0.90])

AGREEMENT_METRICS = ('r', 'sigma_ratio', 'pit_distance', 'w1_distance', 'rank_mad')

# the reference halves of BayesVet's chain-split null: its candidate half pools chains 0 and k,
# its reference half the other two (bayesvet.nulls._SPLITS)
REFERENCE_HALVES = ((2, 3), (1, 3), (1, 2))

# the agreement metrics scored per parameter, each summarized by its median over the parameters
PER_PARAMETER = {
    'sigma_ratio': marginals.sigma_ratio,
    'pit_distance': marginals.pit_distance,
    'w1_distance': marginals.w1_distance,
}


# =====================================================================================
# parameters against the ground truth
# =====================================================================================


def truths(data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The ground truth per class, NaN where inactive: (b, p), rfx (b, m, q)."""
    nan = float('nan')
    mask_q = data['mask_q'].bool()
    out = {
        'ffx': data['ffx'].masked_fill(~data['mask_d'].bool(), nan),
        'sigma_rfx': data['sigma_rfx'].masked_fill(~mask_q, nan),
        'rfx': data['rfx'].masked_fill(~data['mask_mq'].bool(), nan),
    }
    if 'sigma_eps' in data:
        out['sigma_eps'] = data['sigma_eps'].unsqueeze(-1)  # (b, 1)
    if 'corr_rfx' in data and mask_q.shape[-1] >= 2:
        rows, cols = torch.tril_indices(mask_q.shape[-1], mask_q.shape[-1], -1)
        pairs = mask_q[:, rows] & mask_q[:, cols]  # (b, d_corr), the order of corr_to_lower
        out['corr_rfx'] = corr_to_lower(data['corr_rfx']).masked_fill(~pairs, nan)
    return out


def ranks(proposal: Proposal, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The fractional ranks of the ground truth per class, NaN where inactive: (b, p),
    rfx (b, m, q).
    """
    truth = truths(data)
    weights = _numpy(proposal.weights)  # (b, s)
    out = {}
    for key, draws in _draws(proposal).items():
        if key != 'rfx':
            ranked = correctness.fractional_ranks(_numpy(draws), _numpy(truth[key]), weights)
            out[key] = torch.from_numpy(ranked)  # (b, p)
            continue
        b, m, s, q = draws.shape
        group_weights = None if weights is None else np.repeat(weights, m, axis=0)  # (b m, s)
        ranked = correctness.fractional_ranks(
            _numpy(draws.reshape(b * m, s, q)), _numpy(truth[key].reshape(b * m, q)), group_weights
        )  # (b m, q)
        out[key] = torch.from_numpy(ranked).reshape(b, m, q)
    return out


def parameter_scores(
    ranks: dict[str, torch.Tensor],
    means: dict[str, torch.Tensor],
    truth: dict[str, torch.Tensor],
) -> dict[str, dict[str, torch.Tensor]]:
    """r, NRMSE, ECE and EACE (each (p,)) of every class in `ranks`, pooled over datasets and
    groups.
    """
    out = {'corr': {}, 'nrmse': {}, 'ece': {}, 'eace': {}}
    for key, ranked in ranks.items():
        targets = _columns(truth[key])  # (rows, p)
        estimates = _numpy(means[key]).reshape(targets.shape)[:, None, :]  # (rows, 1, p)
        out['corr'][key] = torch.from_numpy(correctness.correlation(estimates, targets))
        out['nrmse'][key] = torch.from_numpy(correctness.nrmse(estimates, targets))
        out['ece'][key] = torch.from_numpy(correctness.coverage_error(_columns(ranked)))
        out['eace'][key] = torch.from_numpy(correctness.absolute_coverage_error(_columns(ranked)))
    return out


def stack(per_class: dict[str, torch.Tensor]) -> tuple[np.ndarray, list[str]]:
    """The values of several classes (e.g. their ranks) as one array (rows, P), and the names of
    its P parameters. Row i holds dataset i for a global parameter and the i-th (dataset, group)
    pair for a random effect, and is NaN where a class has no such row.
    """
    blocks = {
        key: _columns(x if x.ndim > 1 else x.unsqueeze(-1))  # the means of sigma_eps are (b,)
        for key, x in per_class.items()
    }
    rows = max(len(block) for block in blocks.values())
    padded = [
        np.pad(block, ((0, rows - len(block)), (0, 0)), constant_values=np.nan)
        for block in blocks.values()
    ]
    names = [name for key, block in blocks.items() for name in _names(key, block.shape[1])]
    return np.concatenate(padded, axis=1), names


# =====================================================================================
# the posterior predictive against the outcomes
# =====================================================================================


def nll(
    log_p: torch.Tensor,  # (b, m, n, s)
    mask_n: torch.Tensor,  # (b, m, n)
    weights: torch.Tensor | None = None,  # (b, s)
) -> torch.Tensor:
    """The in-sample NLL of the posterior predictive per dataset (b,)."""
    log_likelihood = _log_likelihood(log_p, mask_n)
    return torch.from_numpy(prediction.nll(log_likelihood, _numpy(weights)))


def loo(
    log_p: torch.Tensor,  # (b, m, n, s)
    mask_n: torch.Tensor,  # (b, m, n)
    weights: torch.Tensor | None = None,  # (b, s)
) -> tuple[torch.Tensor, torch.Tensor]:
    """The PSIS-LOO NLL per dataset (b,) and the share of its outcomes with k̂ > LOO_K_MAX (b,),
    where a k̂ of inf counts above.
    """
    result = prediction.loo(_log_likelihood(log_p, mask_n), _numpy(weights))
    present = np.sum(~np.isnan(result.khat), axis=1)  # (b,)
    unreliable = np.sum(result.khat > LOO_K_MAX, axis=1)  # (b,)
    return torch.from_numpy(result.nll), torch.from_numpy(unreliable / present)


def predictive_fit(
    pp: D.Distribution,
    data: dict[str, torch.Tensor],
    weights: torch.Tensor | None,  # (b, s)
    likelihood_family: int,
) -> torch.Tensor:
    """The fit of the predictive means per dataset (b,): R² for Gaussian outcomes, AUC for
    binary ones and v2's mean deviance for counts (BayesVet has none). A dataset with a
    non-finite mean (e.g. from an infinite draw) gets NaN, where BayesVet would raise for all.
    """
    if likelihood_family == 2:
        return posterior_predictive_deviance(pp, data, w=weights).cpu()
    means = pp.mean  # (b, m, n, s), the probability of a 1 for binary outcomes
    if weights is None:
        means = means.mean(-1)
    else:
        normalized = weights / weights.sum(-1, keepdim=True)  # (b, s)
        means = (means * normalized[:, None, None, :]).sum(-1)  # (b, m, n)
    means = means.flatten(1).cpu().double()  # (b, m n)
    present = data['mask_n'].bool().flatten(1).cpu()  # (b, m n)
    failed = (~means.isfinite() & present).any(1, keepdim=True)  # (b, 1)
    outcomes = data['y'].flatten(1).cpu().double().masked_fill(~present | failed, float('nan'))
    score = prediction.r2 if likelihood_family == 0 else prediction.auc
    fit = score(_numpy(means.unsqueeze(1)), _numpy(outcomes))
    return torch.from_numpy(fit)


# =====================================================================================
# a method against a reference posterior
# =====================================================================================


def agreement(
    candidate: Proposal,
    reference: Proposal,
    data: dict[str, torch.Tensor],
) -> dict[str, dict[str, np.ndarray]]:
    """How closely the candidate's marginal posteriors match the reference's, per dataset (b,),
    over its active parameters ('all', correlations left out) and per class:
    - r: Pearson's r of the posterior means over the dataset's parameters (needs 2, else NaN)
    - sigma_ratio, pit_distance, w1_distance: the median over the dataset's parameters, the lower
      of the two middle values for an even count (torch.median, as v2's sigma-ratio)
    - rank_mad: v2's rank-MAD of the reference's draws within the candidate's marginals
    """
    out = _empty_agreement(candidate)
    weights = _numpy(candidate.weights)  # (b, s)
    for i in range(candidate.ffx.shape[0]):
        draws, labels = _dataset_draws(candidate, data, i)  # (s, P), (P,)
        reference_draws, _ = _dataset_draws(reference, data, i)  # (s', P)
        w = None if weights is None else weights[i]  # (s,)
        _fill(out, i, labels, *_score_dataset(draws, reference_draws, w, labels))
    return out


def split_agreement(
    candidate: Proposal,
    reference: Proposal,
    data: dict[str, torch.Tensor],
) -> dict[str, dict[str, np.ndarray]]:
    """`agreement` against each reference half of `chain_split_null` (REFERENCE_HALVES), with
    each score averaged over the halves (per parameter before the median), as the null averages
    its splits: the sigma ratio as exp(mean |log ratio|), the others as their mean. The candidate
    then faces a reference of the null's size and autocorrelation, so its scores compare with the
    null's. The reference's draws are chain-major.
    """
    out = _empty_agreement(candidate)
    weights = _numpy(candidate.weights)  # (b, s)
    for i in range(candidate.ffx.shape[0]):
        draws, labels = _dataset_draws(candidate, data, i)  # (s, P), (P,)
        reference_draws, _ = _dataset_draws(reference, data, i)  # (s', P)
        chains = reference_draws.reshape(4, -1, reference_draws.shape[1])  # (4, s' / 4, P)
        w = None if weights is None else weights[i]  # (s,)
        halves = [
            _score_dataset(draws, chains[list(half)].reshape(-1, chains.shape[2]), w, labels)
            for half in REFERENCE_HALVES
        ]
        per_parameter = {
            metric: np.mean([scores[metric] for scores, _ in halves], axis=0)
            for metric in PER_PARAMETER
        }  # (P,) each
        log_ratios = [np.log(scores['sigma_ratio']) for scores, _ in halves]  # (P,) each
        per_parameter['sigma_ratio'] = np.exp(np.mean(np.abs(log_ratios), axis=0))
        pooled = {
            key: {metric: np.mean([p[key][metric] for _, p in halves]) for metric in metrics}
            for key, metrics in halves[0][1].items()
        }
        _fill(out, i, labels, per_parameter, pooled)
    return out


def chain_split_null(
    reference: Proposal,
    data: dict[str, torch.Tensor],
) -> dict[str, dict[str, np.ndarray]]:
    """The agreement of the reference with itself: BayesVet's chain-split null of each metric of
    `agreement`, half of the reference's four chains against the other half, per dataset (b,)
    and summarized over the dataset's parameters as `agreement` does. The draws are chain-major,
    as PyMC's (chains, draws) flattened.
    """
    out = _empty_agreement(reference)
    for i in range(reference.ffx.shape[0]):
        draws, labels = _dataset_draws(reference, data, i)  # (s, P), (P,)
        chains = draws.reshape(4, -1, draws.shape[1])[None]  # (1, 4, s / 4, P)
        per_parameter = {
            metric: nulls.chain_split_null(score, chains)[0]
            for metric, score in PER_PARAMETER.items()
        }  # (P,) each
        pooled = {
            key: {
                'rank_mad': nulls.chain_split_null(_rank_mad_score, chains[..., columns])[0],
                'r': nulls.chain_split_null(_correlation_score, chains[..., columns])[0],
            }
            for key, columns in _class_columns(labels)
        }
        _fill(out, i, labels, per_parameter, pooled)
    return out


def _score_dataset(
    draws: np.ndarray,  # (s, P)
    reference_draws: np.ndarray,  # (s', P)
    weights: np.ndarray | None,  # (s,)
    labels: np.ndarray,  # (P,)
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """One dataset's scores: each of PER_PARAMETER per parameter (P,), and rank-MAD and r per
    class ('all' included)."""
    w = None if weights is None else weights[None]  # (1, s)
    per_parameter = {
        metric: score(draws[None], reference_draws[None], w)[0]
        for metric, score in PER_PARAMETER.items()
    }  # (P,) each
    fractions = _rank_fractions(draws.T, reference_draws.T, weights)  # (P, s')
    pooled = {
        key: {
            'rank_mad': _rank_mad(fractions[columns]),
            'r': _correlate_means(draws, reference_draws, weights, columns),
        }
        for key, columns in _class_columns(labels)
    }
    return per_parameter, pooled


def _fill(
    out: dict[str, dict[str, np.ndarray]],
    i: int,
    labels: np.ndarray,
    per_parameter: dict[str, np.ndarray],
    pooled: dict[str, dict[str, float]],
) -> None:
    """Writes dataset i's scores into `out`: the median of each per-parameter score over a
    class's columns, and the class's pooled scores."""
    for key, columns in _class_columns(labels):
        for metric, values in per_parameter.items():
            out[key][metric][i] = _lower_median(values[columns])
        for metric, value in pooled[key].items():
            out[key][metric][i] = value


def _empty_agreement(proposal: Proposal) -> dict[str, dict[str, np.ndarray]]:
    """NaN for each agreement metric of each dataset, over all parameters and per class."""
    classes = ['ffx', 'sigma_rfx'] + (['sigma_eps'] if proposal.has_sigma_eps else []) + ['rfx']
    b = proposal.ffx.shape[0]
    return {
        key: {metric: np.full(b, np.nan) for metric in AGREEMENT_METRICS}
        for key in classes + ['all']
    }


def _class_columns(labels: np.ndarray):
    """'all' and each class present among a dataset's parameters, with its columns."""
    yield 'all', np.ones(len(labels), dtype=bool)
    for key in dict.fromkeys(labels):
        yield key, labels == key


def _lower_median(values: np.ndarray) -> float:
    """torch.median: the lower of the two middle values for an even count, as v2's σ-ratio."""
    return torch.from_numpy(values).median().item()


def _dataset_draws(
    proposal: Proposal, data: dict[str, torch.Tensor], i: int
) -> tuple[np.ndarray, np.ndarray]:
    """The draws of dataset i's active parameters (s, P) and the class of each column (P,)."""
    active_groups = data['mask_mq'][i].bool()  # (m, q)
    blocks = {
        'ffx': proposal.ffx[i][:, data['mask_d'][i].bool()],
        'sigma_rfx': proposal.sigma_rfx[i][:, data['mask_q'][i].bool()],
    }
    if proposal.has_sigma_eps:
        blocks['sigma_eps'] = proposal.sigma_eps[i][:, None]
    blocks['rfx'] = proposal.rfx[i].transpose(0, 1)[:, active_groups]  # (s, m, q) -> (s, m q)
    draws = torch.cat(list(blocks.values()), dim=1).double()  # (s, P)
    labels = np.concatenate([np.full(x.shape[1], key) for key, x in blocks.items()])
    return _numpy(draws), labels


def _correlate_means(
    draws: np.ndarray, reference_draws: np.ndarray, weights: np.ndarray | None, columns: np.ndarray
) -> float:
    """BayesVet's r across the selected parameters, which take the batch axis: (P, s, 1)."""
    candidate = draws[:, columns].T[:, :, None]  # (P, s, 1)
    reference = reference_draws[:, columns].T[:, :, None]  # (P, s', 1)
    if weights is not None:
        weights = np.broadcast_to(weights, candidate.shape[:2])  # (P, s)
    return float(marginals.correlation(candidate, reference, weights)[0])


def _rank_mad_score(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """`_rank_mad` as a BayesVet metric of one dataset's pooled parameters: (1, s, P) -> (1,)."""
    return np.array([_rank_mad(_rank_fractions(candidate[0].T, reference[0].T, None))])


def _correlation_score(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """`_correlate_means` as a BayesVet metric of one dataset's parameters: (1, s, P) -> (1,)."""
    columns = np.ones(candidate.shape[2], dtype=bool)
    return np.array([_correlate_means(candidate[0], reference[0], None, columns)])


def _rank_fractions(
    candidate: np.ndarray,  # (P, s)
    reference: np.ndarray,  # (P, s')
    weights: np.ndarray | None,  # (s,)
) -> np.ndarray:
    """v2's rank of each reference draw within the candidate's draws, as the (weighted) share
    of the candidate's draws strictly below it: (P, s').
    """
    order = np.argsort(candidate, axis=1)  # (P, s)
    ordered = np.take_along_axis(candidate, order, axis=1)  # (P, s)
    p, s = candidate.shape
    if weights is None:
        below = np.broadcast_to(np.arange(s + 1) / s, (p, s + 1))  # (P, s + 1)
    else:
        steps = (weights / weights.sum())[order]  # (P, s)
        below = np.concatenate([np.zeros((p, 1)), np.cumsum(steps, axis=1)], axis=1)
    positions = np.stack(
        [np.searchsorted(ordered[k], reference[k], side='left') for k in range(p)]
    )  # (P, s')
    return np.take_along_axis(below, positions, axis=1)  # (P, s')


def _rank_mad(fractions: np.ndarray) -> float:
    """v2's rank-MAD: the mean absolute gap between the pooled fractions' quantiles and their
    levels (0 for uniform fractions).
    """
    quantiles = np.percentile(fractions, 100 * RANK_MAD_QUANTILES)
    return float(np.mean(np.abs(quantiles - RANK_MAD_QUANTILES)))


# =====================================================================================
# layouts
# =====================================================================================


def _draws(proposal: Proposal) -> dict[str, torch.Tensor]:
    """The draws per class: (b, s, p), rfx (b, m, s, q)."""
    out = {'ffx': proposal.ffx, 'sigma_rfx': proposal.sigma_rfx, 'rfx': proposal.rfx}
    if proposal.has_sigma_eps:
        out['sigma_eps'] = proposal.sigma_eps.unsqueeze(-1)
    if proposal.corr_rfx is not None:
        out['corr_rfx'] = corr_to_lower(proposal.corr_rfx)
    return out


def _columns(x: torch.Tensor) -> np.ndarray:
    """A class's values with the batch rows first and the parameters last: rfx (b, m, q) gives
    (b m, q).
    """
    return _numpy(x).reshape(-1, x.shape[-1])


def _names(key: str, p: int) -> list[str]:
    """The names of a class's p parameters."""
    if key == 'sigma_eps':
        return get_names('sigmas', 0)
    if key == 'sigma_rfx':
        return get_names('sigmas', p, has_sigma_eps=False)
    if key == 'corr_rfx':
        q = round((1 + np.sqrt(1 + 8 * p)) / 2)  # from p = q (q - 1) / 2
        return get_corr_rfx_names(q)
    return get_names(key, p)


def _log_likelihood(log_p: torch.Tensor, mask_n: torch.Tensor) -> np.ndarray:
    """BayesVet's (b, s, m n) log-likelihood from metabeta's (b, m, n, s), NaN where absent."""
    b, m, n, s = log_p.shape
    present = mask_n.bool().cpu().unsqueeze(-1)  # (b, m, n, 1)
    masked = log_p.detach().cpu().double().masked_fill(~present, float('nan'))
    return masked.reshape(b, m * n, s).numpy().transpose(0, 2, 1)  # (b, s, m n)


def _numpy(x: torch.Tensor | None) -> np.ndarray | None:
    return None if x is None else x.detach().cpu().numpy()
