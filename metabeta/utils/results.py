from typing import Literal, Sequence

import torch

from metabeta.utils.dataloader import to_device
from metabeta.utils.regularization import corr_lower_to_corr

Proposed = dict[str, dict[str, torch.Tensor]]
Source = Literal['global', 'local']


def get_masks(
    data: dict[str, torch.Tensor], has_sigma_eps: bool = True
) -> dict[str, torch.Tensor | None]:
    out = {}
    out['ffx'] = data['mask_d']
    out['sigma_rfx'] = data['mask_q']
    out['rfx'] = data['mask_mq']
    if has_sigma_eps:
        out['sigma_eps'] = None
        out['sigmas'] = torch.nn.functional.pad(data['mask_q'], (0, 1), value=True)
    else:
        out['sigmas'] = data['mask_q']
    out['global'] = torch.cat([out['ffx'], out['sigmas']], dim=-1)
    return out


def get_names(source: str, num: int, has_sigma_eps: bool = True) -> list[str]:
    if source == 'ffx':
        return [rf'$\beta_{{{i}}}$' for i in range(num)]
    elif source == 'sigmas':
        names = [rf'$\sigma_{i}$' for i in range(num)]
        if has_sigma_eps:
            names.append(r'$\sigma_\epsilon$')
        return names
    elif source == 'rfx':
        return [rf'$\alpha_{{{i}}}$' for i in range(num)]
    else:
        raise ValueError(f'source {source} unknown.')


def get_corr_rfx_names(q: int) -> list[str]:
    """Names for lower-triangle correlation pairs."""
    return [rf'$\rho_{{{j}{i}}}$' for i in range(q) for j in range(i)]


def get_all_names(d: int, q: int, has_sigma_eps: bool = True) -> dict[str, list[str]]:
    return {
        'ffx': get_names('ffx', d),
        'sigmas': get_names('sigmas', q, has_sigma_eps),
        'rfx': get_names('rfx', q),
    }


def join_sigmas(data: dict[str, torch.Tensor]) -> torch.Tensor:
    parts = [data['sigma_rfx']]
    if 'sigma_eps' in data:
        parts.append(data['sigma_eps'].unsqueeze(-1))
    return torch.cat(parts, dim=-1)


def join_globals(data: dict[str, torch.Tensor]) -> torch.Tensor:
    parts = [data['ffx'], data['sigma_rfx']]
    if 'sigma_eps' in data:
        parts.append(data['sigma_eps'].unsqueeze(-1))
    return torch.cat(parts, dim=-1)


class Proposal:
    def __init__(
        self,
        proposed: dict[str, dict[str, torch.Tensor]],
        has_sigma_eps: bool = True,
        d_corr: int = 0,
        corr_rfx: torch.Tensor | None = None,
    ) -> None:
        self.data = proposed
        self.has_sigma_eps = has_sigma_eps
        self.d_corr = d_corr
        self._corr_rfx = corr_rfx
        self.q = proposed['local']['samples'].shape[-1]
        D = proposed['global']['samples'].shape[-1]
        self.d = D - self.q - (1 if has_sigma_eps else 0) - d_corr
        self.is_results = {}
        self.tpd: float | None = None
        self.reff: float = 1.0
        self.debug_stats: dict | None = None

    @property
    def n_samples(self) -> int:
        return self.samples_g.shape[-2]

    def __repr__(self) -> str:
        return f'ProposalPosterior(n_samples={self.n_samples})'

    def to(self, device: str | torch.device) -> None:
        self.data['global'] = to_device(self.data['global'], device)
        self.data['local'] = to_device(self.data['local'], device)
        if self._corr_rfx is not None:
            self._corr_rfx = self._corr_rfx.to(device)
        self.is_results = to_device(self.is_results, device)

    @property
    def samples_g(self) -> torch.Tensor:
        return self.data['global']['samples']

    @property
    def samples_l(self) -> torch.Tensor:
        return self.data['local']['samples']

    @property
    def log_prob_g(self) -> torch.Tensor:
        return self.data['global']['log_prob']

    @property
    def log_prob_l(self) -> torch.Tensor:
        return self.data['local']['log_prob']

    @property
    def ffx(self) -> torch.Tensor:
        return self.samples_g[..., : self.d]

    @property
    def sigma_rfx(self) -> torch.Tensor:
        return self.samples_g[..., self.d : self.d + self.q]

    @property
    def sigma_eps(self) -> torch.Tensor:
        if not self.has_sigma_eps:
            raise AttributeError('sigma_eps not available for this likelihood')
        return self.samples_g[..., self.d + self.q]

    @property
    def sigmas(self) -> torch.Tensor:
        end = self.d + self.q + (1 if self.has_sigma_eps else 0)
        return self.samples_g[..., self.d : end]

    @property
    def corr_rfx(self) -> torch.Tensor | None:
        """Correlation matrix, shape (..., q, q)."""
        if self._corr_rfx is not None:
            return self._corr_rfx
        if self.d_corr == 0:
            return None
        return corr_lower_to_corr(self.samples_g[..., -self.d_corr :], self.q)

    @property
    def rfx(self) -> torch.Tensor:
        return self.samples_l

    @property
    def parameters(self) -> tuple[torch.Tensor, ...]:
        if self.has_sigma_eps:
            return self.ffx, self.sigma_rfx, self.sigma_eps, self.rfx
        return self.ffx, self.sigma_rfx, self.rfx

    @property
    def log_probs(self) -> tuple[torch.Tensor, ...]:
        return self.log_prob_g, self.log_prob_l

    @property
    def weights(self) -> torch.Tensor | None:
        return self.is_results.get('weights', None)

    @property
    def efficiency(self) -> torch.Tensor | None:
        return self.is_results.get('sample_efficiency')

    @property
    def pareto_k(self) -> torch.Tensor | None:
        return self.is_results.get('pareto_k')

    @property
    def log_evidence(self) -> torch.Tensor | None:
        """IS estimate of log p(D) per dataset (b,), set by ImportanceSampler."""
        return self.is_results.get('log_evidence')

    def partition(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = {}
        out['ffx'] = x[..., : self.d]
        out['sigma_rfx'] = x[..., self.d : self.d + self.q]
        if self.has_sigma_eps:
            out['sigma_eps'] = x[..., self.d + self.q]
        return out

    def slice_b(self, start: int, end: int) -> 'Proposal':
        """Return a view of this proposal restricted to datasets [start:end]."""
        new_data = {
            src: {k: v[start:end] for k, v in inner.items()} for src, inner in self.data.items()
        }
        corr = self._corr_rfx[start:end] if self._corr_rfx is not None else None
        sliced = Proposal(
            new_data, has_sigma_eps=self.has_sigma_eps, d_corr=self.d_corr, corr_rfx=corr
        )
        sliced.reff = self.reff
        sliced.is_results = {
            k: v[start:end] if torch.is_tensor(v) else v for k, v in self.is_results.items()
        }
        return sliced

    def rescale(self, scale: torch.Tensor, inplace: bool = False) -> None:
        """Scale samples back to the original response scale.

        ``inplace`` skips allocating a second copy of the local block, which dominates memory for
        fit proposals (tens of GiB). Only pass it when the caller owns that buffer outright.
        """
        samples_l = self.data['local']['samples']
        scale_l = scale.view(-1, *([1] * (samples_l.ndim - 1)))
        if inplace:
            samples_l.mul_(scale_l)
        else:
            self.data['local']['samples'] = samples_l * scale_l

        samples_g = self.data['global']['samples']
        scale_g = scale.view(-1, *([1] * (samples_g.ndim - 1)))
        if self.d_corr > 0:
            non_corr = samples_g[..., : -self.d_corr] * scale_g
            self.data['global']['samples'] = torch.cat(
                [non_corr, samples_g[..., -self.d_corr :]], dim=-1
            )
        else:
            self.data['global']['samples'] = samples_g * scale_g

    def resize_groups(self, m: int) -> 'Proposal':
        """Copy with the local (group) axis trimmed or zero-padded to ``m`` groups.

        Callers derive ``m`` from the mask of the batch the proposal is evaluated against, so
        trimmed groups are padding by construction and are dropped regardless of content
        (all-zero from collate_grouped / concat_proposals_batch, but posterior-sample caches
        written before gaussian_hybrid masked padded groups hold prior-like draws there).
        Padding restores a sub-batch proposal to the group count of its batch.
        """
        cur = self.samples_l.shape[1]
        if m == cur:
            return self

        def fit(t: torch.Tensor) -> torch.Tensor:
            if m < cur:
                return t[:, :m].contiguous()
            pad_shape = list(t.shape)
            pad_shape[1] = m - cur
            return torch.cat([t, t.new_zeros(pad_shape)], dim=1)

        out = Proposal(
            {
                'global': dict(self.data['global']),
                'local': {k: fit(v) for k, v in self.data['local'].items()},
            },
            has_sigma_eps=self.has_sigma_eps,
            d_corr=self.d_corr,
            corr_rfx=self._corr_rfx,
        )
        out.is_results = self.is_results
        out.tpd = self.tpd
        out.reff = self.reff
        return out

    def subset(self, idx: torch.Tensor) -> None:
        b, s = idx.shape
        for source in ('global', 'local'):
            samples = self.data[source]['samples']
            m, d = samples.shape[1], samples.shape[-1]
            index = idx.unsqueeze(-1).expand(b, s, d)
            if source == 'local':
                index = index.unsqueeze(1).expand(b, m, s, d)
            re_samples = torch.gather(samples, dim=-2, index=index)
            self.data[source]['samples'] = re_samples

            log_prob = self.data[source]['log_prob']
            index = idx.clone()
            if source == 'local':
                index = index.unsqueeze(1).expand(b, m, s)
            re_log_prob = torch.gather(log_prob, dim=-1, index=index)
            self.data[source]['log_prob'] = re_log_prob


def join_proposals(proposals: list[Proposal]) -> Proposal:
    has_sigma_eps = [p.has_sigma_eps for p in proposals]
    assert len(set(has_sigma_eps)) == 1, 'proposals disagree whether they have sigma_eps'
    d_corrs = [p.d_corr for p in proposals]
    assert len(set(d_corrs)) == 1, 'proposals disagree on d_corr'
    samples_g = torch.cat([p.samples_g for p in proposals], dim=-2)
    samples_l = torch.cat([p.samples_l for p in proposals], dim=-2)
    log_prob_g = torch.cat([p.log_prob_g for p in proposals], dim=-1)
    log_prob_l = torch.cat([p.log_prob_l for p in proposals], dim=-1)
    proposed = {
        'global': {'samples': samples_g, 'log_prob': log_prob_g},
        'local': {'samples': samples_l, 'log_prob': log_prob_l},
    }
    corr = None
    corr_parts = [p._corr_rfx for p in proposals]
    if all(part is not None for part in corr_parts):
        corr = torch.cat(corr_parts, dim=-3)  # type: ignore[arg-type]
    return Proposal(proposed, has_sigma_eps=has_sigma_eps[0], d_corr=d_corrs[0], corr_rfx=corr)


def concat_proposals_batch(proposals: list[Proposal]) -> Proposal:
    assert len(proposals) > 0, 'at least one proposal is required'
    has_sigma_eps = proposals[0].has_sigma_eps
    max_m = max(proposal.samples_l.shape[1] for proposal in proposals)

    samples_l_padded = []
    log_prob_l_padded = []
    for proposal in proposals:
        samples_l = proposal.samples_l
        log_prob_l = proposal.log_prob_l
        b, m, s, q = samples_l.shape
        if m < max_m:
            pad_samples = samples_l.new_zeros((b, max_m, s, q))
            pad_samples[:, :m] = samples_l
            samples_l = pad_samples

            pad_log_prob = log_prob_l.new_zeros((b, max_m, s))
            pad_log_prob[:, :m] = log_prob_l
            log_prob_l = pad_log_prob

        samples_l_padded.append(samples_l)
        log_prob_l_padded.append(log_prob_l)

    proposed = {
        'global': {
            'samples': torch.cat([proposal.samples_g for proposal in proposals], dim=0),
            'log_prob': torch.cat([proposal.log_prob_g for proposal in proposals], dim=0),
        },
        'local': {
            'samples': torch.cat(samples_l_padded, dim=0),
            'log_prob': torch.cat(log_prob_l_padded, dim=0),
        },
    }
    corr = None
    corr_parts = [proposal._corr_rfx for proposal in proposals]
    if all(part is not None for part in corr_parts):
        corr = torch.cat(corr_parts, dim=0)  # type: ignore[arg-type]
    merged = Proposal(
        proposed, has_sigma_eps=has_sigma_eps, d_corr=proposals[0].d_corr, corr_rfx=corr
    )

    common_keys: set[str] | None = None
    for proposal in proposals:
        keys = set(proposal.is_results.keys())
        if common_keys is None:
            common_keys = keys
        else:
            common_keys &= keys

    if common_keys:
        for key in common_keys:
            values = [proposal.is_results[key] for proposal in proposals]
            if all(torch.is_tensor(value) for value in values):
                try:
                    merged.is_results[key] = torch.cat(values, dim=0)
                except RuntimeError:
                    continue

    debug_list = [p.debug_stats for p in proposals if p.debug_stats is not None]
    if debug_list:
        keys = debug_list[0].keys()
        merged.debug_stats = {k: sum(d[k] for d in debug_list) / len(debug_list) for k in keys}

    return merged


# Largest sample tensor one weighted_quantile call may sort at once: 2^27 float32 elements
# (512 MiB). The call materialises ~6 tensors of x's size (sorted copy, int64 order = 2x,
# gathered weights, cumsum, contiguous cdf), so this bounds its transient peak near 4 GB.
# Above it, the batch dimension is processed in chunks; quantiles are per-dataset, so the
# chunking is exact. Without it the huge test split (512 x 200 groups x 4000 draws x q)
# needs ~50 GB per call, and get_credible_intervals makes one call per alpha.
WQ_MAX_ELEMENTS = 2**27


def weighted_quantile(
    x: torch.Tensor,
    w: torch.Tensor,
    q: float | Sequence[float] | torch.Tensor = 0.5,
    max_elements: int = WQ_MAX_ELEMENTS,
) -> torch.Tensor:
    b = x.shape[0]
    if b > 1 and x.numel() > max_elements:
        chunk = max(1, max_elements // max(x.numel() // b, 1))
        if chunk < b:
            return torch.cat(
                [
                    weighted_quantile(x[i : i + chunk], w[i : i + chunk], q, max_elements)
                    for i in range(0, b, chunk)
                ],
                dim=0,
            )
    if not isinstance(q, torch.Tensor):
        q_t = torch.tensor(q, dtype=x.dtype, device=x.device)
    else:
        q_t = q
    w = w.unsqueeze(-1)
    if x.dim() == 4:
        w = w.unsqueeze(1)
    x_sorted, order = torch.sort(x, dim=-2)
    w_sorted = torch.gather(w.expand_as(x), dim=-2, index=order)

    x_last = x_sorted.movedim(-2, -1)
    cdf = torch.cumsum(w_sorted, dim=-2).movedim(-2, -1).contiguous()
    t = q_t * torch.ones_like(cdf[..., 0:1])
    idx = torch.searchsorted(cdf, t, right=False).clamp(max=x_last.shape[-1] - 1)
    out = torch.gather(x_last, dim=-1, index=idx).squeeze(-1)
    return out
