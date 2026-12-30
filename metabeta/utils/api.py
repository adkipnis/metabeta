"""Shared helpers for routed model inference and checkpoint packaging."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

import numpy as np
import torch

from metabeta.utils.constants import (
    FFX_FAMILIES,
    LIKELIHOOD_FAMILIES,
    LIKELIHOOD_NAME_TO_ID,
    SIGMA_FAMILIES,
    has_sigma_eps,
)
from metabeta.utils.experiments import CHECKPOINT_DIR
from metabeta.utils.priors import api_default_priors


JOINT_CHECKPOINT_VERSION = 1
DEFAULT_CHECKPOINT_PREFIXES = ('best', 'latest')
MAX_ROUTER_Q = 5
# a product is degenerate if its most frequent value covers more of the rows (the preprocessor's
# near-constant rule), or if its |r| with another fixed column exceeds the bound
PRODUCT_SHARE_MAX = 0.95
PRODUCT_CORR_MAX = 0.95
# lme4 syntax outside the networks' design: the error names it instead of misparsing it
UNSUPPORTED_SYNTAX = (
    (
        r'\([^()|]*\|[^()]*[/:][^()]*\)',
        'nested or crossed grouping factors are not supported; metabeta fits one grouping factor',
    ),
    (
        r'(?:[\w.]+\s*[:*]\s*){2,}[\w.]+',
        'interactions of more than two terms are not supported',
    ),
    (
        r'(?i)(?<![\w.])([\w.]+)\s*[:*]\s*\1(?![\w.])',
        'a term cannot interact with itself; for a quadratic term add the squared column to '
        'the DataFrame and name it',
    ),
    (
        r'[A-Za-z_][\w.]*\([^()]*\)',
        'function calls are not supported; transform the column in the DataFrame and name the '
        'new column (for factor() or C(), convert it to strings, which are dummy-coded)',
    ),
)

ROUTING_KEYS = (
    'likelihood_family',
    'min_d',
    'max_d',
    'min_q',
    'max_q',
    'min_m',
    'max_m',
    'min_n',
    'max_n',
    'max_n_total',
    'min_bg_df',
    'min_within_df',
    'shape_profile',
    'model_id',
    'data_id',
)

Y_TYPE_TO_LIKELIHOOD = {
    'continuous': 0,
    'binary': 1,
    'count': 2,
}

FFX_FAMILY_NAME_TO_ID = {name: i for i, name in enumerate(FFX_FAMILIES)}
SIGMA_FAMILY_NAME_TO_ID = {name: i for i, name in enumerate(SIGMA_FAMILIES)}

CANONICAL_PRIOR_KEYS = {
    'nu_ffx',
    'tau_ffx',
    'family_ffx',
    'tau_rfx',
    'family_sigma_rfx',
    'tau_eps',
    'family_sigma_eps',
    'eta_rfx',
}
TERM_PRIOR_KEYS = {'fixed', 'random_sd', 'sigma_eps', 'corr_rfx', 'name'}


@dataclass(frozen=True)
class FormulaSpec:
    """Minimal formula representation for router-side design construction."""

    target: str | None
    fixed_terms: tuple[str, ...]
    random_terms: tuple[str, ...]
    group_name: str | None
    intercept: bool = True
    correlated: bool = True  # False for (... || g)


@dataclass
class ScaleInfo:
    """Scale metadata for back-transforming standardized coefficient samples.

    Produced by the router when a fitted DataPreprocessor is used.  Stored on
    RouterResult so that display and plot functions can opt into original-X units.

    After _rescale_proposal the proposal stores:
      ffx[0] (intercept): sd_y * alpha_z     (Δy from y_mean at mean(X))
      ffx[j] (slope):     sd_y * beta_z_j    (Δy per one SD of predictor j)

    to_original_scale() converts to:
      ffx[0]: expected y at X=0  (comparable to lme4/statsmodels intercept)
      ffx[j]: Δy per one unit of predictor j

    The random effects get the same map restricted to their columns, so per draw b ↦ A b and
    Σ ↦ A Σ Aᵀ.
    """

    y_mean: float
    y_std: float
    x_means: np.ndarray  # shape (d,) - 0.0 for intercept, dummy and product columns
    x_stds: np.ndarray  # shape (d,) - 1.0 for intercept, dummy and product columns
    param_names: list[str]
    random_names: list[str]  # 'Intercept' or a name in param_names, in the random-effect order
    has_intercept: bool = True
    # one (a, b, m, s) per product column 'a:b' = (z_a z_b - m) / s (build_products); a class
    # attribute, so a result saved without it loads
    products: tuple[tuple[str, str, float, float], ...] = ()

    def ffx_map(self) -> np.ndarray:
        """M (d, d), mapping the fixed effects in y units on the centered, standardized basis to
        the original one; the intercept also gains y_mean.

        A slope on predictor j is divided by its SD s_j, and the intercept moves to x = 0 by
        subtracting Σ_j μ_j β_j / s_j. A product p = (z_a z_b - m) / s with coefficient β_p is
        γ (a - μ_a)(b - μ_b) - β_p m / s with γ = β_p / (s s_a s_b): γ is the coefficient of
        a b, and expanding moves -γ μ_b to a, -γ μ_a to b and γ μ_a μ_b - β_p m / s to the
        intercept.
        """
        x_means = np.asarray(self.x_means, dtype=float)
        x_stds = np.asarray(self.x_stds, dtype=float)
        M = np.diag(1.0 / x_stds)
        if self.has_intercept:
            M[0] -= x_means / x_stds  # x_means[0] = 0 for the intercept column
        for a, b, m, s in self.products:
            i, j, k = (self.param_names.index(name) for name in (a, b, f'{a}:{b}'))
            gamma = 1.0 / (s * x_stds[i] * x_stds[j])
            M[k, k] = gamma
            M[i, k] = -gamma * x_means[j]
            M[j, k] = -gamma * x_means[i]
            if self.has_intercept:
                M[0, k] = gamma * x_means[i] * x_means[j] - m / s
        return M

    def _offset(self, d: int) -> np.ndarray:
        """(d,) added after M: y_mean on the intercept."""
        offset = np.zeros(d)
        if self.has_intercept:
            offset[0] = self.y_mean
        return offset

    def to_original_scale(self, ffx: torch.Tensor) -> torch.Tensor:
        """Back-transform ffx (..., d_padded) to original y/X units.

        Only the first len(x_stds) columns are transformed; any padding columns
        beyond that are returned unchanged.
        """
        d = len(self.x_stds)
        if d == 0:
            return ffx
        M = torch.tensor(self.ffx_map(), dtype=torch.float64, device=ffx.device)
        offset = torch.tensor(self._offset(d), dtype=torch.float64, device=ffx.device)
        active_orig = (ffx[..., :d].double() @ M.T + offset).to(ffx.dtype)
        return torch.cat([active_orig, ffx[..., d:]], dim=-1)

    def ffx_prior_to_original(
        self, loc: np.ndarray, scale: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Location and scale (d,) in original y/X units of independent fixed-effect priors with
        ``loc`` and ``scale`` (d,) on the standardized (★) scale.

        The map of to_original_scale is linear, so locations map exactly and scales add in
        quadrature: for normal priors these are each marginal's mean and SD. The intercept at
        X = 0 collects every slope on a predictor with a nonzero mean, so it is wider than the
        intercept prior at the predictors' means.
        """
        M = self.ffx_map()
        loc_out = self.y_std * M @ np.asarray(loc, dtype=float) + self._offset(len(M))  # (d,)
        scale_out = self.y_std * np.sqrt(M**2 @ np.asarray(scale, dtype=float) ** 2)  # (d,)
        return loc_out, scale_out

    def prior_to_original(self, values: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Canonical prior arrays (the formula's order) on the standardized scale ↦ the data's
        units: each location and scale times the factor that takes its parameter to the data's
        units, y_std times the diagonal of ffx_map or rfx_map, and y_mean on the intercept's
        location.  The prior stays on the model's parameter, so where a row of the map mixes in
        others (the intercept, a product's main effect, a random intercept beside random
        slopes) it applies at the means those stand for.  η and the families have no units."""
        f_ffx, f_rfx = self._prior_factors()
        out = dict(values)
        out['nu_ffx'] = np.asarray(values['nu_ffx']) * f_ffx + self._offset(len(f_ffx))
        out['tau_ffx'] = np.asarray(values['tau_ffx']) * f_ffx
        out['tau_rfx'] = np.asarray(values['tau_rfx']) * f_rfx
        if 'tau_eps' in values:
            out['tau_eps'] = np.asarray(values['tau_eps']) * self.y_std
        return out

    def prior_to_standardized(self, values: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The inverse of prior_to_original."""
        f_ffx, f_rfx = self._prior_factors()
        out = dict(values)
        out['nu_ffx'] = (np.asarray(values['nu_ffx']) - self._offset(len(f_ffx))) / f_ffx
        out['tau_ffx'] = np.asarray(values['tau_ffx']) / f_ffx
        out['tau_rfx'] = np.asarray(values['tau_rfx']) / f_rfx
        if 'tau_eps' in values:
            out['tau_eps'] = np.asarray(values['tau_eps']) / self.y_std
        return out

    def _prior_factors(self) -> tuple[np.ndarray, np.ndarray]:
        """(d,) and (q,): y_std times the diagonals of ffx_map and rfx_map."""
        return self.y_std * np.diag(self.ffx_map()), self.y_std * np.abs(np.diag(self.rfx_map()))

    def rfx_map(self) -> np.ndarray:
        """A (q, q), mapping the centered, standardized random-effect basis to the original: M
        restricted to the random columns."""
        idx = [self.param_names.index(name) for name in self.random_names]
        return self.ffx_map()[np.ix_(idx, idx)]

    def rfx_to_original(self, rfx: torch.Tensor) -> torch.Tensor:
        """Per-group effects (..., q_padded) ↦ A b; padding columns are returned unchanged."""
        q = len(self.random_names)
        A = torch.tensor(self.rfx_map(), dtype=rfx.dtype, device=rfx.device)
        return torch.cat([rfx[..., :q] @ A.T, rfx[..., q:]], dim=-1)

    def sd_corr_to_original(
        self, sigma: torch.Tensor, corr: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """SDs (..., q_padded) and correlations (..., q_padded, q_padded) of the random effects
        ↦ those of A Σ Aᵀ; padding entries are returned unchanged. A model with a single random
        effect has no correlations (None)."""
        q = len(self.random_names)
        A = torch.tensor(self.rfx_map(), dtype=torch.float64, device=sigma.device)
        sd = sigma[..., :q].double()
        R = sd.new_ones(1, 1) if corr is None else corr[..., :q, :q].double()
        cov = sd.unsqueeze(-1) * R * sd.unsqueeze(-2)  # (..., q, q)
        cov = A @ cov @ A.T
        sd_orig = cov.diagonal(dim1=-2, dim2=-1).sqrt()  # (..., q)
        corr_orig = cov / (sd_orig.unsqueeze(-1) * sd_orig.unsqueeze(-2))
        sigma_out = torch.cat([sd_orig.to(sigma.dtype), sigma[..., q:]], dim=-1)
        if corr is None:
            return sigma_out, None
        corr_out = corr.clone()
        corr_out[..., :q, :q] = corr_orig.to(corr.dtype)
        return sigma_out, corr_out


def route_value(entry: Mapping[str, Any], key: str) -> Any:
    routing = entry.get('routing', {})
    if key in routing:
        return routing[key]
    model_cfg = entry.get('model_cfg', {})
    if key == 'max_d':
        return model_cfg.get('d_ffx')
    if key == 'max_q':
        return model_cfg.get('d_rfx')
    return None


def routing_sort_key(entry: Mapping[str, Any]) -> tuple[float, str]:
    # For current checkpoint families, max_q and the n/m bounds are tied to
    # max_d. If that changes, sort by those routing markers here too.
    value = route_value(entry, 'max_d')
    return (float('inf') if value is None else float(value), str(entry['id']))


def parse_formula(formula: str | None) -> FormulaSpec:
    if formula is None:
        return FormulaSpec(
            target=None,
            fixed_terms=(),
            random_terms=(),
            group_name=None,
        )

    if '~' not in formula:
        raise ValueError('formula must contain "~"')
    lhs, rhs = formula.split('~', 1)
    target = lhs.strip().lower()
    if not target:
        raise ValueError('formula target is empty')
    for pattern, hint in UNSUPPORTED_SYNTAX:
        if found := re.search(pattern, rhs):
            raise NotImplementedError(f'unsupported formula syntax {found.group(0)}: {hint}')

    random_matches = re.findall(r'\(([^|]+)(\|\|?)([^)]+)\)', rhs)
    if len(random_matches) > 1:
        raise NotImplementedError('router formula support currently accepts one random term')

    random_terms: tuple[str, ...] = ()
    group_name = None
    correlated = True
    if random_matches:
        random_rhs, bar, group_name = random_matches[0]
        correlated = bar == '|'
        group_name = group_name.strip()
        raw_rfx = [t.strip() for t in random_rhs.split('+') if t.strip()]
        written = _expand_products([t for t in raw_rfx if t not in {'0', '-1', '1'}])
        if not any(t in {'0', '-1'} for t in raw_rfx):
            written = ['1', *written]
        _require_main_effects(written, group_name=group_name)
        if len(written) > MAX_ROUTER_Q:
            raise ValueError(
                f'random-effect dimension q must be <= {MAX_ROUTER_Q}, but the random term has '
                f'{len(written)} effects: {", ".join(written)}'
            )
        random_terms = tuple(term.lower() for term in written)
        group_name = group_name.lower()

    fixed_rhs = re.sub(r'\([^|]+\|[^)]+\)', '', rhs)
    fixed_terms = []
    intercept = True
    for term in fixed_rhs.split('+'):
        term = term.strip()
        if not term:
            continue
        if term in {'1'}:
            intercept = True
            continue
        if term in {'0', '-1'}:
            intercept = False
            continue
        fixed_terms.append(term)
    fixed_terms = _expand_products(fixed_terms)
    _require_main_effects(fixed_terms)

    return FormulaSpec(
        target=target,
        fixed_terms=tuple(term.lower() for term in fixed_terms),
        random_terms=random_terms,
        group_name=group_name,
        intercept=intercept,
        correlated=correlated,
    )


def _expand_products(terms: Sequence[str]) -> list[str]:
    """`terms` with a*b written as a + b + a:b and repeats dropped, the main effects first and
    the products after them, each in the written order (lmer's order) and spelling."""
    mains: dict[str, str] = {}  # lowercase -> as first written
    products: dict[str, str] = {}
    for term in terms:
        factors = [factor.strip() for factor in re.split(r'[:*]', term)]
        if len(factors) == 1 or '*' in term:
            for factor in factors:
                mains.setdefault(factor.lower(), factor)
        if len(factors) == 2:
            product = ':'.join(factors)
            products.setdefault(product.lower(), product)
    return [*mains.values(), *products.values()]


def _require_main_effects(terms: Sequence[str], group_name: str | None = None) -> None:
    """Every product a:b among the fixed `terms` needs a and b among them, and among the random
    terms of `group_name` the random intercept too: without both main effects the centered
    product is a different model from lme4's a:b, and the random-effect map is exact only for a
    random a:b with a random 1, a and b (ScaleInfo.rfx_map)."""
    present = {term.lower() for term in terms}
    for term in terms:
        if ':' not in term:
            continue
        factors = term.split(':')
        needed = factors if group_name is None else ['1', *factors]
        missing = [factor for factor in needed if factor.lower() not in present]
        if not missing:
            continue
        listed = ' and '.join(missing)
        plural = 's' if len(missing) > 1 else ''
        if group_name is not None:
            raise ValueError(
                f'the random interaction {term} needs the random effect{plural} {listed}: '
                f'write ({"*".join(factors)} | {group_name})'
            )
        raise ValueError(
            f'the interaction {term} needs the main effect{plural} {listed}: write '
            f'{"*".join(factors)}, since without both main effects the centered product is a '
            f"different model from lme4's {term}"
        )


def default_random_terms(q: int, columns: Sequence[str]) -> tuple[str, ...]:
    if q < 1:
        raise ValueError('q must be positive')
    if q > MAX_ROUTER_Q:
        raise ValueError(f'random-effect dimension q must be <= {MAX_ROUTER_Q}')
    if q - 1 > len(columns):
        raise ValueError(f'q={q} requires {q - 1} non-intercept predictor columns')
    return tuple(['1', *[columns[i] for i in range(q - 1)]])


def resolve_fixed_indices(terms: Sequence[str], columns: Sequence[str]) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for term in terms:
        for idx in resolve_column_term(term, columns):
            if idx not in seen:
                out.append(idx)
                seen.add(idx)
    return out


def resolve_column_term(term: str, columns: Sequence[str]) -> list[int]:
    """The columns a term names: the column itself, a categorical's dummies '{term}_{level}',
    or for 'a:b' the product column '{A}:{B}' of every column A of a with every column B of b."""
    term = term.strip().lower()
    lower_columns = [column.lower() for column in columns]
    if ':' in term:
        a, b = term.split(':')
        products = [
            f'{lower_columns[i]}:{lower_columns[j]}'
            for i in resolve_column_term(a, columns)
            for j in resolve_column_term(b, columns)
        ]
        if all(product in lower_columns for product in products):
            return [lower_columns.index(product) for product in products]
        raise KeyError(f'formula term not found in preprocessed columns: {term}')

    exact = [i for i, column in enumerate(lower_columns) if column == term]
    if exact:
        return exact

    prefix = f'{term}_'
    prefixed = [
        i
        for i, column in enumerate(lower_columns)
        if column.startswith(prefix) and ':' not in column
    ]
    if prefixed:
        return prefixed

    raise KeyError(f'formula term not found in preprocessed columns: {term}')


def build_products(
    X_pre: np.ndarray, columns: Sequence[str], spec: FormulaSpec
) -> tuple[np.ndarray, tuple[str, ...], tuple[tuple[str, str, float, float], ...]]:
    """The preprocessed design (n, d) and its columns, with one column '{A}:{B}' appended per
    product the formula names, and one record (A, B, m, s) per product (ScaleInfo.products).

    A column of only 0 and 1 is a dummy and enters as 0/1. The product of two continuous
    columns, z_A z_B, is re-standardized on this dataset, (z_A z_B - m) / s; a product with a
    dummy stays as built (m = 0, s = 1); a product of two dummies raises.
    """
    parts: list[np.ndarray] = []
    names: list[str] = []
    records: list[tuple[str, str, float, float]] = []
    for term in dict.fromkeys(t for t in (*spec.fixed_terms, *spec.random_terms) if ':' in t):
        a, b = term.split(':')
        for i in resolve_column_term(a, columns):
            for j in resolve_column_term(b, columns):
                name = f'{columns[i]}:{columns[j]}'
                if name in names:  # named twice, e.g. by 'f:b' and 'f_B:b'
                    continue
                dummy = [bool(np.isin(X_pre[:, k], (0.0, 1.0)).all()) for k in (i, j)]
                if all(dummy):
                    raise NotImplementedError(
                        f'the product {name} of two dummies is not supported, since the '
                        'networks fit it poorly. To fit it anyway, center both columns and add '
                        "their product as its own column, e.g. df['a_b'] = (df['a'] - "
                        "df['a'].mean()) * (df['b'] - df['b'].mean()), then name a_b as a fixed "
                        'term (code a categorical column as 0/1 first)'
                    )
                p = X_pre[:, i] * X_pre[:, j]  # (n,)
                share = np.unique(p, return_counts=True)[1].max() / len(p)
                if share > PRODUCT_SHARE_MAX:
                    raise ValueError(
                        f'the product {name} is near-constant: its most frequent value covers '
                        f'{share:.0%} of the rows (an empty or rare cell)'
                    )
                m, s = (0.0, 1.0) if any(dummy) else (float(p.mean()), float(p.std()))
                parts.append((p - m) / s)
                names.append(name)
                records.append((columns[i], columns[j], m, s))
    if not parts:
        return X_pre, tuple(columns), ()
    X, columns = np.column_stack([X_pre, *parts]), (*columns, *names)
    fixed = resolve_fixed_indices(spec.fixed_terms, columns)
    for k in range(X_pre.shape[1], X.shape[1]):
        for j in (j for j in fixed if j != k and X[:, j].std() > 0):
            r = abs(np.corrcoef(X[:, k], X[:, j])[0, 1])
            if r > PRODUCT_CORR_MAX:
                raise ValueError(
                    f'the product {columns[k]} is nearly collinear with {columns[j]} '
                    f'(|r| = {r:.2f} > {PRODUCT_CORR_MAX:g})'
                )
    return X, columns, tuple(records)


def restore_column_case(columns: Sequence[str], raw_columns: Sequence[str]) -> list[str]:
    """Spell preprocessed column names as the DataFrame did.

    DataPreprocessor lowercases names, and a one-hot dummy is '{column}_{level}', so each
    name is a raw column or starts with one and '_'; the longest such column is its stem.
    """
    spelling = {str(c).lower(): str(c) for c in raw_columns}
    stems = sorted(spelling, key=len, reverse=True)
    restored = []
    for column in columns:
        stem = column
        if stem not in spelling:
            stem = next(s for s in stems if column.startswith(f'{s}_'))
        restored.append(spelling[stem] + column[len(stem) :])
    return restored


def build_random_design(
    X_pre: np.ndarray,
    columns: Sequence[str],
    random_terms: Sequence[str],
) -> np.ndarray:
    if len(random_terms) > MAX_ROUTER_Q:
        raise ValueError(f'random-effect dimension q must be <= {MAX_ROUTER_Q}')

    parts = []
    for term in random_terms:
        term = term.strip().lower()
        if term == '1':
            parts.append(np.ones((X_pre.shape[0], 1), dtype=float))
            continue
        for idx in resolve_column_term(term, columns):
            parts.append(X_pre[:, idx : idx + 1])
    if not parts:
        return np.empty((X_pre.shape[0], 0), dtype=float)
    return np.concatenate(parts, axis=1)


def resolve_likelihood_family(likelihood_family: int | str | None, y_type: str) -> int:
    if likelihood_family is None:
        try:
            return Y_TYPE_TO_LIKELIHOOD[y_type]
        except KeyError as exc:
            raise ValueError(f'unsupported y_type for router inference: {y_type}') from exc

    if isinstance(likelihood_family, str):
        key = likelihood_family.lower()
        try:
            return LIKELIHOOD_NAME_TO_ID[key]
        except KeyError as exc:
            raise ValueError(f'unknown likelihood family: {likelihood_family}') from exc
    return int(likelihood_family)


def coerce_priors(
    priors: Mapping[str, Any] | None,
    *,
    d: int,
    q: int,
    likelihood_family: int,
    y: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    if q > MAX_ROUTER_Q:
        raise ValueError(f'random-effect dimension q must be <= {MAX_ROUTER_Q}')

    values = api_default_priors(d, q, likelihood_family=likelihood_family, y=y)
    if priors is not None:
        # copies, since the term priors write into them and several priors may share one array
        values.update({str(key): np.array(value) for key, value in priors.items()})

    required = ['nu_ffx', 'tau_ffx', 'tau_rfx', 'eta_rfx', 'family_ffx', 'family_sigma_rfx']
    if has_sigma_eps(likelihood_family):
        required += ['tau_eps', 'family_sigma_eps']
    missing = [key for key in required if key not in values]
    if missing:
        raise KeyError(f'priors are missing required keys: {missing}')

    values['likelihood_family'] = np.array(likelihood_family)
    values['nu_ffx'] = np.asarray(values['nu_ffx'], dtype=float)
    values['tau_ffx'] = np.asarray(values['tau_ffx'], dtype=float)
    values['tau_rfx'] = np.asarray(values['tau_rfx'], dtype=float)
    values['eta_rfx'] = np.asarray(values['eta_rfx'], dtype=float)
    values['family_ffx'] = np.asarray(values['family_ffx'], dtype=np.int64)
    values['family_sigma_rfx'] = np.asarray(values['family_sigma_rfx'], dtype=np.int64)
    if has_sigma_eps(likelihood_family):
        values['tau_eps'] = np.asarray(values['tau_eps'], dtype=float)
        values['family_sigma_eps'] = np.asarray(values['family_sigma_eps'], dtype=np.int64)

    if values['nu_ffx'].shape != (d,):
        raise ValueError(f'nu_ffx must have shape ({d},), got {values["nu_ffx"].shape}')
    if values['tau_ffx'].shape != (d,):
        raise ValueError(f'tau_ffx must have shape ({d},), got {values["tau_ffx"].shape}')
    if values['tau_rfx'].shape != (q,):
        raise ValueError(f'tau_rfx must have shape ({q},), got {values["tau_rfx"].shape}')
    return values


def resolve_priors(
    priors: Any,
    *,
    fixed_names: Sequence[str],
    random_names: Sequence[str],
    likelihood_family: int,
    y: np.ndarray | None = None,
    correlated: bool = True,
) -> list[tuple[str | None, dict[str, np.ndarray]]]:
    """Resolve one or more prior specifications to canonical model prior arrays.  ``y`` is the
    response of a model whose first fixed effect is the intercept, which the defaults may
    depend on (api_default_priors).  Uncorrelated random effects, (... || g), take eta_rfx = 0,
    which the networks were trained on, and refuse a correlation prior."""

    d = len(fixed_names)
    q = len(random_names)
    out = []
    for name, prior in _prior_variants(priors):
        values = _resolve_single_prior(
            prior,
            fixed_names=fixed_names,
            random_names=random_names,
            d=d,
            q=q,
            likelihood_family=likelihood_family,
            y=y,
        )
        if not correlated:
            if prior is not None and {'corr_rfx', 'eta_rfx'} & set(prior):
                raise ValueError(
                    "the formula's || makes the random effects uncorrelated, so the priors "
                    'cannot set their correlation: drop corr_rfx, or write | to estimate it'
                )
            values['eta_rfx'] = np.asarray(0.0)
        out.append((name, values))
    return out


def resolve_original_priors(
    priors: Any, scale_info: ScaleInfo, **kwargs: Any
) -> list[tuple[str | None, dict[str, np.ndarray]]]:
    """resolve_priors for priors in the data's units (``prior_scale='original'``): each prior
    is resolved over the defaults in those units, and the whole set then maps to the
    standardized scale, so an unset entry keeps its default."""
    defaults = scale_info.prior_to_original(resolve_priors(None, **kwargs)[0][1])
    base = {
        key: defaults[key] for key in ('nu_ffx', 'tau_ffx', 'tau_rfx', 'tau_eps') if key in defaults
    }
    layered = [
        {**base, **(prior or {})} | ({} if name is None else {'name': name})
        for name, prior in _prior_variants(priors)
    ]
    return [
        (name, scale_info.prior_to_standardized(values))
        for name, values in resolve_priors(layered, **kwargs)
    ]


def _prior_variants(priors: Any) -> list[tuple[str | None, Mapping[str, Any] | None]]:
    if priors is None:
        return [(None, None)]

    if isinstance(priors, Sequence) and not isinstance(priors, (str, bytes, bytearray, Mapping)):
        if len(priors) == 0:
            raise ValueError('priors sequence cannot be empty')
        out = []
        for prior in priors:
            if not isinstance(prior, Mapping):
                raise TypeError('each prior specification must be a mapping')
            out.append((str(prior['name']) if 'name' in prior else None, prior))
        return out

    if isinstance(priors, Mapping):
        if _is_named_prior_collection(priors):
            return [(str(name), prior) for name, prior in priors.items()]
        return [(str(priors['name']) if 'name' in priors else None, priors)]

    raise TypeError('priors must be None, a mapping, a sequence of mappings, or a named mapping')


def _is_named_prior_collection(priors: Mapping[str, Any]) -> bool:
    keys = {str(key) for key in priors}
    if keys & (CANONICAL_PRIOR_KEYS | TERM_PRIOR_KEYS):
        return False
    return all(isinstance(value, Mapping) or value is None for value in priors.values())


def _resolve_single_prior(
    prior: Mapping[str, Any] | None,
    *,
    fixed_names: Sequence[str],
    random_names: Sequence[str],
    d: int,
    q: int,
    likelihood_family: int,
    y: np.ndarray | None,
) -> dict[str, np.ndarray]:
    if prior is None:
        return coerce_priors(None, d=d, q=q, likelihood_family=likelihood_family, y=y)

    canonical = {key: value for key, value in prior.items() if key in CANONICAL_PRIOR_KEYS}
    values = coerce_priors(canonical, d=d, q=q, likelihood_family=likelihood_family, y=y)

    if 'fixed' in prior:
        _apply_fixed_term_priors(values, prior['fixed'], fixed_names)
    if 'random_sd' in prior:
        _apply_random_sd_term_priors(values, prior['random_sd'], random_names)
    if 'sigma_eps' in prior:
        if not has_sigma_eps(likelihood_family):
            raise ValueError('sigma_eps prior is only valid for likelihood_family=normal')
        _apply_sigma_eps_prior(values, prior['sigma_eps'])
    if 'corr_rfx' in prior:
        _apply_correlation_prior(values, prior['corr_rfx'])

    return coerce_priors(values, d=d, q=q, likelihood_family=likelihood_family)


def _apply_fixed_term_priors(
    values: dict[str, np.ndarray],
    spec: Any,
    fixed_names: Sequence[str],
) -> None:
    if not isinstance(spec, Mapping):
        raise TypeError('fixed priors must be a mapping from term name to prior spec')

    _GLOBAL_FIXED_KEYS = {'nu', 'mu', 'tau', 'sigma', 'family'}

    family_id: int | None = None
    for term, term_spec in spec.items():
        if str(term) in _GLOBAL_FIXED_KEYS and not isinstance(term_spec, Mapping):
            # global shorthand: {'nu': 0.5} or {'tau': 0.8} applies to all fixed effects
            if term in ('nu', 'mu'):
                values['nu_ffx'][:] = float(term_spec)
            elif term in ('tau', 'sigma'):
                values['tau_ffx'][:] = float(term_spec)
            elif term == 'family':
                family_id = _ffx_family_id(term_spec)
            continue
        idxs = _term_indices(str(term), fixed_names)
        term_spec = _require_mapping(term_spec, f'fixed prior for {term}')
        if 'family' in term_spec:
            term_family = _ffx_family_id(term_spec['family'])
            family_id = term_family if family_id is None else family_id
            if term_family != family_id:
                raise ValueError('per-term fixed-effect prior families are not supported')
        if 'mu' in term_spec:
            values['nu_ffx'][idxs] = float(term_spec['mu'])
        if 'nu' in term_spec:
            values['nu_ffx'][idxs] = float(term_spec['nu'])
        if 'sigma' in term_spec:
            values['tau_ffx'][idxs] = float(term_spec['sigma'])
        if 'tau' in term_spec:
            values['tau_ffx'][idxs] = float(term_spec['tau'])

    if family_id is not None:
        values['family_ffx'] = np.array(family_id)


def _apply_random_sd_term_priors(
    values: dict[str, np.ndarray],
    spec: Any,
    random_names: Sequence[str],
) -> None:
    if not isinstance(spec, Mapping):
        raise TypeError('random_sd priors must be a mapping from term name to prior spec')

    _GLOBAL_RFXSD_KEYS = {'family'}

    family_id: int | None = None
    for term, term_spec in spec.items():
        if str(term) in _GLOBAL_RFXSD_KEYS and not isinstance(term_spec, Mapping):
            if term == 'family':
                family_id = _sigma_family_id(term_spec)
            continue
        idxs = _term_indices(str(term), random_names)
        term_spec = _require_mapping(term_spec, f'random_sd prior for {term}')
        if 'family' in term_spec:
            term_family = _sigma_family_id(term_spec['family'])
            family_id = term_family if family_id is None else family_id
            if term_family != family_id:
                raise ValueError('per-term random-effect SD prior families are not supported')
        if 'sigma' in term_spec:
            values['tau_rfx'][idxs] = float(term_spec['sigma'])
        if 'tau' in term_spec:
            values['tau_rfx'][idxs] = float(term_spec['tau'])

    if family_id is not None:
        values['family_sigma_rfx'] = np.array(family_id)


def _apply_sigma_eps_prior(values: dict[str, np.ndarray], spec: Any) -> None:
    spec = _require_mapping(spec, 'sigma_eps prior')
    if 'family' in spec:
        values['family_sigma_eps'] = np.array(_sigma_family_id(spec['family']))
    if 'sigma' in spec:
        values['tau_eps'] = np.asarray(float(spec['sigma']))
    if 'tau' in spec:
        values['tau_eps'] = np.asarray(float(spec['tau']))


def _apply_correlation_prior(values: dict[str, np.ndarray], spec: Any) -> None:
    spec = _require_mapping(spec, 'corr_rfx prior')
    if 'eta' in spec:
        values['eta_rfx'] = np.asarray(float(spec['eta']))


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f'{label} must be a mapping')
    return value


def _term_indices(term: str, names: Sequence[str]) -> list[int]:
    try:
        return resolve_column_term(term, names)
    except KeyError:
        raise KeyError(f'prior term not found in model design: {term}')


def _ffx_family_id(value: Any) -> int:
    if isinstance(value, str):
        try:
            return FFX_FAMILY_NAME_TO_ID[value.lower()]
        except KeyError as exc:
            raise ValueError(f'unknown fixed-effect prior family: {value}') from exc
    return int(value)


def _sigma_family_id(value: Any) -> int:
    if isinstance(value, str):
        try:
            return SIGMA_FAMILY_NAME_TO_ID[value.lower()]
        except KeyError as exc:
            raise ValueError(f'unknown sigma prior family: {value}') from exc
    return int(value)


def preprocessed_sd_y(preprocessed: Mapping[str, Any]) -> float:
    if 'sd_y' in preprocessed:
        return float(np.asarray(preprocessed['sd_y']).item())
    return 1.0


def pad_vector(values: np.ndarray, size: int, fill: float = 0.0) -> np.ndarray:
    values = np.asarray(values)
    if values.shape == ():
        return values
    if values.shape[0] > size:
        raise ValueError(f'cannot pad vector with leading shape {values.shape[0]} to {size}')
    out = np.full((size, *values.shape[1:]), fill, dtype=values.dtype)
    out[: values.shape[0]] = values
    return out


def pad_model_dataset(
    dataset: Mapping[str, np.ndarray],
    *,
    max_d: int,
    max_q: int,
) -> dict[str, np.ndarray]:
    d = int(np.asarray(dataset['d']).item())
    q = int(np.asarray(dataset['q']).item())
    if d > max_d:
        raise ValueError(f'd={d} exceeds selected model max_d={max_d}')
    if q > max_q:
        raise ValueError(f'q={q} exceeds selected model max_q={max_q}')

    out = {key: np.array(value, copy=True) for key, value in dataset.items()}
    n = out['X'].shape[0]
    if out['X'].shape[-1] < max_d:
        X = np.zeros((n, max_d), dtype=out['X'].dtype)
        X[:, :d] = out['X'][:, :d]
        out['X'] = X
        for key in ('ffx', 'nu_ffx', 'tau_ffx'):
            out[key] = pad_vector(out[key], max_d)

    if out['Z'].shape[-1] < max_q:
        Z = np.zeros((n, max_q), dtype=out['Z'].dtype)
        Z[:, :q] = out['Z'][:, :q]
        out['Z'] = Z
        for key in ('sigma_rfx', 'tau_rfx'):
            out[key] = pad_vector(out[key], max_q)

        m = int(np.asarray(out['m']).item())
        rfx = np.zeros((m, max_q), dtype=out['rfx'].dtype)
        rfx[:, :q] = out['rfx'][:, :q]
        out['rfx'] = rfx

        corr = np.eye(max_q, dtype=out['corr_rfx'].dtype)
        corr[:q, :q] = out['corr_rfx'][:q, :q]
        out['corr_rfx'] = corr

    return out


def is_preprocessed_dict(data: Mapping[str, Any]) -> bool:
    return (
        'X' in data
        and isinstance(data['X'], np.ndarray)
        and data['X'].ndim == 2
        and 'groups' in data
        and 'columns' in data
        and 'mask_n' not in data
        and 'Z' not in data
    )


def is_model_dataset(data: Mapping[str, Any]) -> bool:
    return (
        'X' in data
        and 'Z' in data
        and isinstance(data['X'], np.ndarray)
        and isinstance(data['Z'], np.ndarray)
        and data['X'].ndim == 2
        and data['Z'].ndim == 2
        and 'nu_ffx' in data
        and 'tau_rfx' in data
    )


def is_collated_batch(data: Mapping[str, Any]) -> bool:
    return 'X' in data and torch.is_tensor(data['X']) and data['X'].dim() == 4 and 'mask_n' in data


def return_prepared_stage(
    batch: dict[str, torch.Tensor],
    stage: str,
) -> dict[str, torch.Tensor]:
    if stage != 'batch':
        raise ValueError(f'cannot return stage={stage!r} from already-collated input')
    return batch


def attach_preprocessor_metadata(
    data: dict[str, np.ndarray],
    preprocessor: Any,
) -> dict[str, np.ndarray]:
    data = dict(data)
    if 'sd_y' not in data and hasattr(preprocessor, '_y_std'):
        data['sd_y'] = np.array(float(preprocessor._y_std))
    if 'y_mean' not in data and hasattr(preprocessor, '_y_mean'):
        data['y_mean'] = np.array(float(preprocessor._y_mean))
    if 'x_means' not in data and hasattr(preprocessor, '_num_transformer'):
        n_num = len(getattr(preprocessor, '_numeric_cols', []))
        n_dum = max(0, len(data.get('columns', [])) - n_num)
        nt = preprocessor._num_transformer
        if nt is not None and nt.mean_ is not None:
            x_means_num = nt.mean_.copy()
            x_stds_num = nt.std_.copy()
        else:
            x_means_num = np.zeros(n_num)
            x_stds_num = np.ones(n_num)
        data['x_means'] = np.concatenate([x_means_num, np.zeros(n_dum)])
        data['x_stds'] = np.concatenate([x_stds_num, np.ones(n_dum)])
    return data


def join_checkpoints(
    checkpoints: Mapping[str, str | Path] | Sequence[str | Path],
    output_path: str | Path | None = None,
    *,
    prefixes: Mapping[str, str] | Sequence[str] | str | None = None,
    ids: Sequence[str] | None = None,
    map_location: str | torch.device = 'cpu',
) -> Path:
    """Join model weights from multiple checkpoints into one routed checkpoint.

    The source checkpoints are expected to be trusted local training checkpoints.
    They may contain optimizer and RNG state, but this function writes only
    model weights plus the config metadata needed by the router.

    If ``output_path`` is omitted, the checkpoint is written to
    ``metabeta/outputs/checkpoints/joint_{family}_v{version}.pt``. If
    ``output_path`` is a directory, the same default filename is used inside it.
    """

    entries = _normalize_checkpoint_entries(checkpoints, prefixes=prefixes, ids=ids)

    submodels: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for entry in entries:
        submodel_id = entry['id']
        if submodel_id in seen_ids:
            raise ValueError(f'duplicate checkpoint id: {submodel_id}')
        seen_ids.add(submodel_id)

        checkpoint_path = _resolve_checkpoint_path(entry['path'], entry['prefix'])
        payload = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        if 'model_state' not in payload:
            raise KeyError(f'checkpoint is missing model_state: {checkpoint_path}')

        trainer_cfg = _sanitize_config(payload.get('trainer_cfg', {}))
        data_cfg = _sanitize_config(payload.get('data_cfg', {}))
        model_cfg = _sanitize_config(payload.get('model_cfg', {}))

        submodels.append(
            {
                'id': submodel_id,
                'source': str(checkpoint_path),
                'prefix': entry['prefix'],
                'trainer_cfg': trainer_cfg,
                'data_cfg': data_cfg,
                'model_cfg': model_cfg,
                'routing': _routing_metadata(trainer_cfg, data_cfg, model_cfg),
                'model_state': _cpu_model_state(payload['model_state']),
            }
        )

    output_path = _resolve_output_path(output_path, submodels)
    joint_payload = {
        '_version': JOINT_CHECKPOINT_VERSION,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'submodels': submodels,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + '.tmp')
    torch.save(joint_payload, tmp_path)
    tmp_path.replace(output_path)
    return output_path


def _resolve_output_path(
    output_path: str | Path | None, submodels: Sequence[Mapping[str, Any]]
) -> Path:
    filename = _joint_checkpoint_filename(submodels)
    if output_path is None:
        return CHECKPOINT_DIR / filename

    path = Path(output_path)
    if path.exists() and path.is_dir():
        return path / filename
    if path.suffix == '':
        return path / filename
    return path


def _joint_checkpoint_filename(submodels: Sequence[Mapping[str, Any]]) -> str:
    family_ids = {
        submodel.get('routing', {}).get('likelihood_family')
        for submodel in submodels
        if submodel.get('routing', {}).get('likelihood_family') is not None
    }
    if len(family_ids) != 1:
        raise ValueError('default joint checkpoint naming requires one shared likelihood_family')

    family_id = int(family_ids.pop())
    family = (
        LIKELIHOOD_FAMILIES[family_id]
        if 0 <= family_id < len(LIKELIHOOD_FAMILIES)
        else f'family{family_id}'
    )
    return f'joint_{family}_v{JOINT_CHECKPOINT_VERSION}.pt'


def _normalize_checkpoint_entries(
    checkpoints: Mapping[str, str | Path] | Sequence[str | Path],
    *,
    prefixes: Mapping[str, str] | Sequence[str] | str | None,
    ids: Sequence[str] | None,
) -> list[dict[str, Any]]:
    if isinstance(checkpoints, Mapping):
        if ids is not None:
            raise ValueError('ids cannot be provided when checkpoints is a mapping')
        return [
            {
                'id': str(checkpoint_id),
                'path': Path(path),
                'prefix': _prefix_for(checkpoint_id, prefixes),
            }
            for checkpoint_id, path in checkpoints.items()
        ]

    if isinstance(checkpoints, (str, Path)):
        raise TypeError('checkpoints must be a mapping or a sequence of checkpoint paths')

    if ids is not None and len(ids) != len(checkpoints):
        raise ValueError('ids must have the same length as checkpoints')
    if (
        isinstance(prefixes, Sequence)
        and not isinstance(prefixes, str)
        and len(prefixes) != len(checkpoints)
    ):
        raise ValueError('prefixes must have the same length as checkpoints')

    entries = []
    for i, path in enumerate(checkpoints):
        checkpoint_path = Path(path)
        checkpoint_id = str(ids[i]) if ids is not None else checkpoint_path.stem
        prefix_key = checkpoint_id if isinstance(prefixes, Mapping) else i
        entries.append(
            {
                'id': checkpoint_id,
                'path': checkpoint_path,
                'prefix': _prefix_for(prefix_key, prefixes),
            }
        )
    return entries


def _prefix_for(
    key: str | int, prefixes: Mapping[str, str] | Sequence[str] | str | None
) -> str | None:
    if prefixes is None:
        return None
    if isinstance(prefixes, str):
        return prefixes
    if isinstance(prefixes, Mapping):
        return prefixes.get(str(key))
    return prefixes[int(key)]


def _resolve_checkpoint_path(path: Path, prefix: str | None) -> Path:
    if path.is_dir():
        if prefix is not None:
            candidate = path / f'{prefix}.pt'
            if not candidate.exists():
                raise FileNotFoundError(f'checkpoint not found: {candidate}')
            return candidate

        for default_prefix in DEFAULT_CHECKPOINT_PREFIXES:
            candidate = path / f'{default_prefix}.pt'
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            f'checkpoint directory contains none of: {", ".join(DEFAULT_CHECKPOINT_PREFIXES)}'
        )

    if prefix is not None:
        raise ValueError(f'checkpoint prefix was provided for a file path: {path}')
    if not path.exists():
        raise FileNotFoundError(f'checkpoint not found: {path}')
    return path


def _cpu_model_state(model_state: Mapping[str, Any]) -> dict[str, Any]:
    cpu_state = {}
    for key, value in model_state.items():
        if isinstance(value, torch.Tensor):
            cpu_state[key] = value.detach().cpu()
        else:
            cpu_state[key] = value
    return cpu_state


def _routing_metadata(
    trainer_cfg: Mapping[str, Any],
    data_cfg: Mapping[str, Any],
    model_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    routing: dict[str, Any] = {}
    for key in ROUTING_KEYS:
        value = _first_config_value(key, data_cfg, trainer_cfg, model_cfg)
        if value is not None:
            routing[key] = value

    if 'max_d' not in routing and 'd_ffx' in model_cfg:
        routing['max_d'] = model_cfg['d_ffx']
    if 'max_q' not in routing and 'd_rfx' in model_cfg:
        routing['max_q'] = model_cfg['d_rfx']

    return routing


def _first_config_value(key: str, *configs: Mapping[str, Any]) -> Any:
    for cfg in configs:
        if key in cfg:
            return cfg[key]
    return None


def _sanitize_config(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _sanitize_config(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_config(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_config(v) for v in value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)
