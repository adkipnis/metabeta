from typing import Literal
import math
import torch
from torch.nn import functional as F

THRESHOLD = 20.0
EPS = 1e-12

# exp/log
def masked_exp(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x != 0, torch.exp(x), 0)


def masked_log(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, torch.log(x), 0)


def log_det_exp(x: torch.Tensor) -> torch.Tensor:
    """log |d exp(x)/dx| = x, masked for padded dims."""
    return torch.where(x != 0, x, torch.zeros_like(x))


# softplus
def softplus(x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    return F.softplus(x, beta=beta, threshold=THRESHOLD)


def inverse_softplus(x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    bx = beta * x
    return torch.where(
        bx > THRESHOLD,
        x,
        torch.expm1(bx).clamp_min(EPS).log() / beta,
    )


def masked_softplus(x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    mask = x.ne(0).to(x.dtype)
    return softplus(x, beta=beta) * mask


def masked_inverse_softplus(x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    mask = x.ne(0).to(x.device)
    return inverse_softplus(x, beta=beta) * mask


def log_det_softplus(x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """log |d softplus(x;beta)/dx| = log sigmoid(beta*x), masked for padded dims."""
    return torch.where(x != 0, F.logsigmoid(beta * x), torch.zeros_like(x))


# constrainer


def masked_sqrt_softplus(x: torch.Tensor) -> torch.Tensor:
    mask = x.ne(0).to(x.dtype)
    return softplus(x).sqrt() * mask


def masked_inverse_sqrt_softplus(x: torch.Tensor) -> torch.Tensor:
    mask = x.ne(0).to(x.device)
    return inverse_softplus(x.square()) * mask


def log_det_sqrt_softplus(x: torch.Tensor) -> torch.Tensor:
    """log |d sqrt(softplus(x))/dx|, masked for padded dims."""
    sp = softplus(x).clamp_min(EPS)
    val = F.logsigmoid(x) - 0.5 * sp.log() - math.log(2)
    return torch.where(x != 0, val, torch.zeros_like(x))


def get_constrainers(
    method: Literal['exp', 'softplus', 'softplus-sqrt'] = 'softplus',
):
    if method == 'exp':  # unbounded gradient; best when sigmas span orders of magnitude
        return masked_exp, masked_log, log_det_exp
    elif method == 'softplus':  # safe default; poor gradient for very small sigmas
        return masked_softplus, masked_inverse_softplus, log_det_softplus
    elif method == 'softplus-sqrt':  # compressed upper range; good for sigmas in [0.05, 3]
        return masked_sqrt_softplus, masked_inverse_sqrt_softplus, log_det_sqrt_softplus
    raise ValueError(f'unknown constrainer method: {method}')


# correlation parameterization (LKJCholesky partial-correlation encoding)


def corr_to_unconstrained(corr: torch.Tensor) -> torch.Tensor:
    """Correlation matrix (..., q, q) -> unconstrained vector (..., q*(q-1)//2).

    Identity correlation maps to zero. Inverse: unconstrained_to_cholesky.
    """
    q = corr.shape[-1]
    if q == 1:
        return corr.new_zeros(*corr.shape[:-2], 0)
    eye = torch.eye(q, dtype=corr.dtype, device=corr.device)
    L = torch.linalg.cholesky(corr + 1e-6 * eye)
    z_parts = []
    for i in range(1, q):
        row = L[..., i, :i]
        cumsum_sq = F.pad(row.pow(2)[..., :-1].cumsum(-1), (1, 0))
        denom = (1.0 - cumsum_sq).clamp(min=1e-8).sqrt()
        z_parts.append(torch.atanh((row / denom).clamp(-1 + 1e-6, 1 - 1e-6)))
    return torch.cat(z_parts, dim=-1)


def corr_to_lower(corr: torch.Tensor) -> torch.Tensor:
    """Correlation matrix (..., q, q) -> lower-triangle values (..., q*(q-1)//2)."""
    q = corr.shape[-1]
    return torch.stack([corr[..., i, j] for i in range(q) for j in range(i)], dim=-1)


def unconstrained_to_cholesky(z: torch.Tensor, q: int) -> torch.Tensor:
    """Unconstrained vector (..., q*(q-1)//2) -> lower-triangular Cholesky (..., q, q).

    Correlation matrix is L @ L.mT. Inverse of corr_to_unconstrained.

    Built with stack/cat only (no indexed in-place writes): writing rows into a
    shared `zeros` tensor via `L[..., i, j] = ...` bumps that tensor's autograd
    version counter on every write, which invalidates the saved view from an
    earlier read (`L[..., i, j].pow(2)`) in the same row once q >= 2 - safe for
    plain forward evaluation, but it breaks `.backward()` through this function
    (e.g. gradient-based posthoc refinement like SVGD).
    """
    batch = z.shape[:-1]
    rows = [torch.cat([z.new_ones(*batch, 1), z.new_zeros(*batch, q - 1)], dim=-1)]
    cursor = 0
    for i in range(1, q):
        w = torch.tanh(z[..., cursor : cursor + i])
        cursor += i
        entries: list[torch.Tensor] = []
        remaining = z.new_ones(*batch)
        for j in range(i):
            entry = w[..., j] * remaining.clamp(min=1e-8).sqrt()
            entries.append(entry)
            remaining = remaining - entry.pow(2)
        entries.append(remaining.clamp(min=1e-8).sqrt())
        row = torch.stack(entries, dim=-1)
        if i + 1 < q:
            row = torch.cat([row, z.new_zeros(*batch, q - i - 1)], dim=-1)
        rows.append(row)
    return torch.stack(rows, dim=-2)


def corr_lower_to_corr(r: torch.Tensor, q: int) -> torch.Tensor:
    """Lower-triangle values (..., d_corr) -> symmetric (..., q, q) correlation matrix."""
    batch = r.shape[:-1]
    corr = (
        torch.eye(q, device=r.device, dtype=r.dtype)
        .reshape((1,) * len(batch) + (q, q))
        .expand(*batch, q, q)
        .clone()
    )
    cursor = 0
    for i in range(1, q):
        for j in range(i):
            corr[..., i, j] = r[..., cursor]
            corr[..., j, i] = r[..., cursor]
            cursor += 1
    return corr


def corr_lower_to_unconstrained(r: torch.Tensor, q: int) -> torch.Tensor:
    """Lower-triangle correlation values (..., d_corr) -> unconstrained (..., d_corr)."""
    return corr_to_unconstrained(corr_lower_to_corr(r, q))


def log_det_jacobian_corr(z: torch.Tensor, q: int) -> torch.Tensor:
    """log |d corr_to_lower(L L^T) / dz| for the LKJ partial-correlation encoding.

    The Jacobian of z -> corr_to_lower(L(z) @ L(z)^T) is lower-triangular. The diagonal
    entry for z_{i,j} (row i, column j of the Cholesky factor) equals
    sech²(z_{i,j}) × rem_{i,j} × L_{j,j}. Multiplying across all entries yields:

        log|det J| = Σ_{i,j} (q - j) · log sech(z_{i,j})
                   = 0.5 · Σ_k (q - j_k) · log(1 - tanh²(z_k))

    NB: for a dataset with q_i < q (padded z entries at 0) this is the determinant of the
    padded q-dimensional map, not of the active q_i×q_i block - the padded rows' diagonal
    entries still depend on the active z (e.g. an extra 0.5·log(1 - ρ²) for q_i=2 in
    q=3). Approximator._postprocess subtracts exactly this quantity from log q_g, so a
    consumer that re-expresses a prior in the same coordinates must subtract it too.

    Returns shape (...) - one scalar per batch element.
    """
    if q <= 1:
        return z.new_zeros(z.shape[:-1])
    coeffs = z.new_tensor([q - j for i in range(1, q) for j in range(i)])
    log1m_tanh_sq = torch.log1p(-torch.tanh(z).pow(2).clamp(max=1 - 1e-7))
    return (0.5 * coeffs * log1m_tanh_sq).sum(-1)


# global posterior coordinates: [ffx (d) | sigma_rfx (q) | sigma_eps | corr (d_corr)]


def global_mask(
    data: dict[str, torch.Tensor], d: int, q: int, has_sigma_eps: bool, d_corr: int
) -> torch.Tensor:
    """(b, D_g) bool: the global dims each dataset has."""
    masks = [data['mask_d'][..., :d], data['mask_q'][..., :q]]
    if has_sigma_eps:
        masks.append(torch.ones_like(data['mask_d'][..., 0:1]))
    if d_corr > 0:
        mask_corr = data['mask_corr'][..., :d_corr]
        if 'eta_rfx' in data:  # this breaks earlier models
            mask_corr = mask_corr & (data['eta_rfx'].unsqueeze(-1) > 0)
        masks.append(mask_corr)
    return torch.cat(masks, dim=-1)


def unconstrain_globals(
    theta: torch.Tensor, d: int, q: int, has_sigma_eps: bool, d_corr: int
) -> torch.Tensor:
    """Constrained globals -> the flow's coordinates (inverse-softplus sigmas, partial-correlation
    z); padded sigmas (0) map to 0."""
    q_var = q + int(has_sigma_eps)
    u = theta.clone()
    u[..., d : d + q_var] = masked_inverse_softplus(theta[..., d : d + q_var])
    if d_corr > 0:
        r_corr = theta[..., d + q_var : d + q_var + d_corr]
        u[..., d + q_var : d + q_var + d_corr] = corr_lower_to_unconstrained(r_corr, q)
    return u


def constrain_globals(
    u: torch.Tensor,  # (b, s, D_g)
    active: torch.Tensor,  # (b, D_g), global_mask
    d: int,
    q: int,
    has_sigma_eps: bool,
    d_corr: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of unconstrain_globals and log |dθ/du|, (b, s, D_g) and (b, s).

    Padding comes from ``active``, not from u == 0 (the masked constrainers' rule): an active
    float32 draw lands on exactly 0 about once per few million draws, and would become sigma = 0
    with its Jacobian dropped. Padded sigmas map to 0; the corr term is the padded-q Jacobian
    (log_det_jacobian_corr), which priors re-expressed in these coordinates must use too.
    """
    q_var = q + int(has_sigma_eps)
    log_sigmas = u[..., d : d + q_var]
    active_sig = active[..., None, d : d + q_var].to(u.dtype)  # (b, 1, q_var)
    parts = [u[..., :d], softplus(log_sigmas) * active_sig]
    ldj = (F.logsigmoid(log_sigmas) * active_sig).sum(-1)
    if d_corr > 0:
        z_corr = u[..., d + q_var : d + q_var + d_corr]
        ldj = ldj + log_det_jacobian_corr(z_corr, q)
        L_corr = unconstrained_to_cholesky(z_corr, q)
        parts.append(corr_to_lower(L_corr @ L_corr.mT))
    return torch.cat(parts, dim=-1), ldj


# crunching
def dampen(x: torch.Tensor, p: float = 0.45) -> torch.Tensor:
    return x.sign() * x.abs().pow(p)


def squish(x: torch.Tensor) -> torch.Tensor:
    return x.sign() * (x.abs() + 1).log()


if __name__ == '__main__':
    from matplotlib import pyplot as plt

    WIDE_BETA = 0.5

    x = torch.randn(64, 8)

    # softplus (beta=1)
    y = softplus(x)
    z = inverse_softplus(y)
    assert torch.allclose(x, z, atol=1e-6), 'softplus not invertible'

    # softplus (beta=0.5)
    y = softplus(x, beta=WIDE_BETA)
    z = inverse_softplus(y, beta=WIDE_BETA)
    assert torch.allclose(x, z, atol=1e-5), 'wide softplus not invertible'

    # masked softplus
    mask = torch.randint(0, 2, size=(64, 8)).bool()
    x[mask] = 0.0
    y = masked_softplus(x)
    z = masked_inverse_softplus(y)
    assert torch.allclose(x, z, atol=1e-6), 'masked softplus not invertible'

    # masked wide softplus
    y = masked_softplus(x, beta=WIDE_BETA)
    z = masked_inverse_softplus(y, beta=WIDE_BETA)
    assert torch.allclose(x, z, atol=1e-5), 'masked wide softplus not invertible'

    # masked sqrt softplus
    y = masked_sqrt_softplus(x)
    z = masked_inverse_sqrt_softplus(y)
    assert torch.allclose(x, z, atol=1e-5), 'masked sqrt softplus not invertible'

    # masked log
    y = masked_exp(x)
    z = masked_log(y)
    assert torch.allclose(x, z, atol=1e-6), 'masked log not invertible'

    x = torch.arange(-100, 100, step=200 / 512)
    y = dampen(x)
    plt.plot(x, y, label='dampen')
    assert torch.isfinite(y).all(), 'dampen is not finite'

    y = squish(x)
    plt.plot(x, y, label='squish')
    plt.legend()
    assert torch.isfinite(y).all(), 'squish is not finite'
