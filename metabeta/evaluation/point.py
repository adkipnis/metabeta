import torch

from metabeta.utils.results import Proposal, weighted_quantile
from metabeta.utils.regularization import corr_to_lower


def point_estimate(
    x: torch.Tensor, w: torch.Tensor | None = None, method: str = 'mean'
) -> torch.Tensor:
    if method == 'mean':
        if w is None:
            return torch.mean(x, dim=-2)
        if x.dim() == 4:   # handle groups in rfx
            w = w.unsqueeze(1)
        return (x * w.unsqueeze(-1)).sum(-2)
    elif method == 'std':
        # weighted std via the two moments; falls back to the population std when unweighted
        if w is None:
            return torch.std(x, dim=-2, unbiased=False)
        mean = point_estimate(x, w, 'mean')
        mean_sq = point_estimate(x.square(), w, 'mean')
        return (mean_sq - mean.square()).clamp_min(0.0).sqrt()
    elif method == 'median':
        if w is None:
            return torch.median(x, dim=-2)[0]
        else:
            return weighted_quantile(x, w, q=0.5)
    else:
        raise NotImplementedError(f'method {method} not implemented')


def get_point_estimates(proposal: Proposal, method: str) -> dict[str, torch.Tensor]:
    if method not in ('mean', 'median', 'hybrid'):
        raise ValueError(f"method must be 'mean', 'median', or 'hybrid', got '{method}'")
    w = proposal.weights
    if method == 'hybrid':
        # median for location params (ffx), mean for scale params (sigma_*) and rfx
        global_mean = point_estimate(proposal.samples_g, w, 'mean')
        global_median = point_estimate(proposal.samples_g, w, 'median')
        out = proposal.partition(global_mean)
        out['ffx'] = proposal.partition(global_median)['ffx']
        out['rfx'] = point_estimate(proposal.samples_l, w, 'mean')
    else:
        global_est = point_estimate(proposal.samples_g, w, method)
        out = proposal.partition(global_est)
        out['rfx'] = point_estimate(proposal.samples_l, w, method)

    if proposal.corr_rfx is not None:
        corr_samples = proposal.corr_rfx  # (b, n_s, q, q)
        w = proposal.weights
        if w is None:
            corr_mean = corr_samples.mean(dim=-3)
        else:
            corr_mean = (corr_samples * w.unsqueeze(-1).unsqueeze(-1)).sum(dim=-3)
        out['corr_rfx'] = corr_to_lower(corr_mean)

    return out
