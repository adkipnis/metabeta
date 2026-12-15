import torch
from metabeta.utils.results import Proposal, get_masks, weighted_quantile
from metabeta.utils.regularization import corr_to_lower

EPS = 1e-6
ALPHAS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
_RFX_COVERAGE_AGGREGATIONS = ('group_weighted', 'slot_mean')

# --- Credible Intervals
def get_quantiles(
    roots: tuple[float, float],
    samples: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    assert len(roots) == 2
    assert 0.0 <= roots[0] < roots[1] <= 1.0
    roots_ = torch.tensor(roots, dtype=samples.dtype, device=samples.device)
    if weights is None:
        quantiles = torch.quantile(samples, roots_, dim=-2).movedim(0, -2)
    else:
        quantiles = weighted_quantile(samples, weights, roots_).movedim(-1, -2)
    return quantiles   # (b, ..., 2, d)


def get_credible_interval(
    proposal: Proposal,
    alpha: float,
) -> dict[str, torch.Tensor]:
    # get equal-tailed credible interval from proposal posterior
    out = {}
    roots = (alpha / 2, 1 - alpha / 2)
    w = proposal.weights
    ci_g = get_quantiles(roots, proposal.samples_g, w)
    out = proposal.partition(ci_g)
    if proposal.corr_rfx is not None:
        out['corr_rfx'] = get_quantiles(roots, corr_to_lower(proposal.corr_rfx), w)
    out['rfx'] = get_quantiles(roots, proposal.samples_l, w)
    return out


def get_credible_intervals(
    proposal: Proposal,
    alphas: list[float] = ALPHAS,
) -> dict[float, dict[str, torch.Tensor]]:
    w = proposal.weights
    # Sort samples once across all alphas instead of once per alpha (both paths); the weighted
    # path returns (..., d, n_roots), moved to the (n_roots, b, ...) layout of torch.quantile.
    all_roots = sorted({q for alpha in alphas for q in (alpha / 2, 1 - alpha / 2)})
    root_t = torch.tensor(all_roots, dtype=proposal.samples_g.dtype)
    root_idx = {r: i for i, r in enumerate(all_roots)}

    def quant(x: torch.Tensor) -> torch.Tensor:
        if w is None:
            return torch.quantile(x, root_t, dim=-2)
        return weighted_quantile(x, w, root_t).movedim(-1, 0)

    # One quantile call per tensor - (n_roots, b, ...) output
    q_g = quant(proposal.samples_g)    # (n_roots, b, d_global)
    q_l = quant(proposal.samples_l)    # (n_roots, b, m, d_local)
    q_corr = None
    if proposal.corr_rfx is not None:
        q_corr = quant(corr_to_lower(proposal.corr_rfx))

    out = {}
    for alpha in alphas:
        lo, hi = root_idx[alpha / 2], root_idx[1 - alpha / 2]
        ci_g = torch.stack([q_g[lo], q_g[hi]], dim=-2)   # (b, 2, d_global)
        ci_l = torch.stack([q_l[lo], q_l[hi]], dim=-2)   # (b, m, 2, d_local)
        ci_dict = proposal.partition(ci_g)
        if q_corr is not None:
            ci_dict['corr_rfx'] = torch.stack([q_corr[lo], q_corr[hi]], dim=-2)
        ci_dict['rfx'] = ci_l
        out[alpha] = ci_dict
    return out


# --- Coverage
def get_atomic_coverage(
    ci: torch.Tensor,  # credible interval
    gt: torch.Tensor,  # ground truth
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    # approximate the posterior coverage of the ground truth over batch
    above = ci[..., 0, :] - EPS <= gt
    below = gt <= ci[..., 1, :] + EPS
    inside = above & below
    if mask is not None:
        inside = inside & mask
        n = mask.sum(0)
        coverage = inside.float().sum(0) / n.clamp_min(1.0)
        return torch.where(n > 0, coverage, torch.zeros_like(coverage))
    return inside.float().mean(0)


def get_coverage_per_parameter(
    ci_dict: dict[str, torch.Tensor],
    data: dict[str, torch.Tensor],
    rfx_coverage_aggregation: str = 'group_weighted',
) -> dict[str, torch.Tensor]:
    """get coverage for each parameter type"""
    if rfx_coverage_aggregation not in _RFX_COVERAGE_AGGREGATIONS:
        raise ValueError(
            f'unknown rfx_coverage_aggregation={rfx_coverage_aggregation!r}; '
            f'use one of {_RFX_COVERAGE_AGGREGATIONS}'
        )

    out = {}
    masks = get_masks(data)
    for key, ci in ci_dict.items():
        if key == 'corr_rfx':
            q = data['mask_q'].shape[-1]
            mask_corr = torch.stack(
                [data['mask_q'][:, i] & data['mask_q'][:, j] for i in range(q) for j in range(i)],
                dim=-1,
            )  # (B, d_corr) - False for q<2 datasets
            out[key] = get_atomic_coverage(ci, corr_to_lower(data['corr_rfx']), mask=mask_corr)
            continue
        gt = data[key]
        mask = masks[key]
        if key == 'sigma_eps':
            gt = gt.unsqueeze(-1)
            ci = ci.unsqueeze(-1)
        out[key] = get_atomic_coverage(ci, gt, mask)
        if key == 'rfx':
            if rfx_coverage_aggregation == 'group_weighted':
                # Equal weight per active (dataset, group), then average over alpha.
                # Shape: inside/mask -> (B, M, Q), output -> (Q,)
                inside = (ci[..., 0, :] - EPS <= gt) & (gt <= ci[..., 1, :] + EPS)
                inside = inside & mask
                n = mask.sum((0, 1))
                coverage = inside.float().sum((0, 1)) / n.clamp_min(1.0)
                out[key] = torch.where(n > 0, coverage, torch.full_like(coverage, float('nan')))
            else:
                # Legacy behavior: per-group-slot coverage then unweighted mean over slots.
                out[key] = out[key].mean(0)
    return out


def get_coverages(
    ci_dicts: dict[float, dict[str, torch.Tensor]],
    data: dict[str, torch.Tensor],
) -> dict[float, dict[str, torch.Tensor]]:
    out = {}
    for alpha, ci_per_parameter in ci_dicts.items():
        out[alpha] = get_coverage_per_parameter(ci_per_parameter, data)
    return out


# --- Coverage Errors
def get_coverage_error(
    coverages: dict[str, torch.Tensor],
    nominal: torch.Tensor,
    log_ratio: bool = True,
) -> dict[str, torch.Tensor]:
    """get coverage error for each parameter type"""
    # log(actual / nominal), sensitive to scale
    if log_ratio:
        return {k: cvrg.log() - nominal.log() for k, cvrg in coverages.items()}
    # plain coverage error, insensitive to scale
    return {k: cvrg - nominal for k, cvrg in coverages.items()}


def get_coverage_errors(
    cvrg_dicts: dict[float, dict[str, torch.Tensor]],
    log_ratio: bool = True,
) -> dict[float, dict[str, torch.Tensor]]:
    out = {}
    for alpha, observed in cvrg_dicts.items():
        nominal = torch.tensor(1 - alpha)
        out[alpha] = get_coverage_error(observed, nominal, log_ratio=log_ratio)
    return out
