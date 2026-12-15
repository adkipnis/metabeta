from typing import cast
import torch
from scipy.stats import pearsonr
import numpy as np

from metabeta.utils.results import Proposal, get_masks, weighted_quantile
from metabeta.utils.regularization import corr_to_lower


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dims = tuple(range(x.dim() - 1))
    n = mask.sum(dims).clamp_min(1.0)
    return (x * mask).sum(dims) / n


def masked_std(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dims = tuple(range(x.dim() - 1))
    n = mask.sum(dims).clamp_min(1.0)
    mean = (x * mask).sum(dims) / n
    square_diff = (x - mean).square() * mask
    var = square_diff.sum(dims) / n
    return torch.sqrt(var)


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


def get_rmse(
    ests: dict[str, torch.Tensor],
    data: dict[str, torch.Tensor],
    normalize: bool = True,
) -> dict[str, torch.Tensor]:
    out = {}
    masks = get_masks(data)
    for key, est in ests.items():
        if key == 'corr_rfx':
            gt = corr_to_lower(data['corr_rfx'])
            q = data['mask_q'].shape[-1]
            mask = torch.stack(
                [data['mask_q'][:, i] & data['mask_q'][:, j] for i in range(q) for j in range(i)],
                dim=-1,
            )  # (B, d_corr)
        else:
            gt = data[key]   # ground truth
            mask = masks[key]
        se = (gt - est).square()
        if mask is not None:
            mse = masked_mean(se, mask)
            norm = masked_std(gt, mask)
        else:
            mse = se.mean(0)
            norm = gt.std(0, unbiased=False)
        rmse = torch.sqrt(mse)
        if normalize:
            rmse /= norm
        out[key] = rmse
    return out


def get_correlation(
    locs: dict[str, torch.Tensor],
    data: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    out = {}
    masks = get_masks(data)
    for key, est in locs.items():
        if key == 'corr_rfx':
            gt = corr_to_lower(data['corr_rfx'])  # (b, d_corr)
            q = data['mask_q'].shape[-1]
            pair_masks = [
                data['mask_q'][:, i] & data['mask_q'][:, j] for i in range(q) for j in range(i)
            ]
            corr = np.array(
                [
                    cast(np.float32, pearsonr(gt[pm, k].numpy(), est[pm, k].numpy())[0])
                    if pm.sum() >= 2 and gt[pm, k].std().item() > 0 and est[pm, k].std().item() > 0
                    else float('nan')
                    for k, pm in enumerate(pair_masks)
                ],
                dtype=np.float32,
            )
            out[key] = torch.tensor(corr)
            continue
        gt = data[key]
        mask = masks[key]
        if mask is not None:
            D = mask.shape[-1]
            corr = np.zeros(D, dtype=np.float32)
            for i in range(D):
                mask_i = mask[..., i]
                gt_i = gt[mask_i, i]
                est_i = est[mask_i, i]
                if len(gt_i) < 2 or gt_i.std().item() == 0 or est_i.std().item() == 0:
                    corr[i] = float('nan')
                else:
                    corr[i] = cast(np.float32, pearsonr(gt_i, est_i)[0])
        elif len(gt) < 2 or gt.std().item() == 0 or est.std().item() == 0:
            corr = np.float32('nan')
        else:
            corr = cast(np.float32, pearsonr(gt, est)[0])
        out[key] = torch.tensor(corr)
    return out
