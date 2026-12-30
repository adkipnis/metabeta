"""Checkpoint packaging utilities for routed model inference."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, overload
import contextlib
import itertools
import math
import os
import warnings

import numpy as np
import pandas as pd
import torch
from tabulate import tabulate
from tqdm import tqdm

import metabeta
from metabeta.datasets.preprocessor import DataPreprocessor, PreprocessReport
from metabeta.evaluation import predictive as _predictive
from metabeta.evaluation import scores as _scores
from metabeta.models.approximator import Approximator
from metabeta.posthoc.evidence import t_evidence
from metabeta.posthoc.laplace_glmm import exact_importance_sampler
from metabeta.posthoc.metropolis import (
    IMH_ACCEPT_WARN,
    IMH_BURNIN,
    IMH_ESS_WARN,
    IMH_N_CHAINS,
    LocalMoves,
    MetropolisSampler,
    suggest_pool_size,
)
from metabeta.posthoc.warmnuts import nuts_rows
from metabeta.utils.config import ApproximatorConfig
from metabeta.utils.families import (
    family_dist,
    sample_corr_torch,
    sample_ffx_torch,
    sample_sigma_torch,
)
from metabeta.utils.constants import (
    FFX_FAMILIES,
    LIKELIHOOD_FAMILIES,
    SIGMA_FAMILIES,
    STUDENT_DF,
    has_sigma_eps,
)
from metabeta.utils.dataloader import (
    Dataloader,
    chunk_rows,
    collate_grouped,
    concat_batches,
    row_sizes,
    slice_batch,
    to_device,
    trim_batch_padding,
)
from metabeta.utils.priors import TRAINED_RANGE, outside_trained_range
from metabeta.utils.results import Proposal, concat_proposals_batch
from metabeta.utils.api import (
    JOINT_CHECKPOINT_VERSION,
    ScaleInfo,
    attach_preprocessor_metadata,
    build_products,
    build_random_design,
    default_random_terms,
    is_collated_batch,
    is_model_dataset,
    is_preprocessed_dict,
    pad_model_dataset,
    pad_vector,
    parse_formula,
    preprocessed_sd_y,
    resolve_fixed_indices,
    resolve_likelihood_family,
    resolve_original_priors,
    resolve_priors,
    restore_column_case,
    route_value,
    routing_sort_key,
    return_prepared_stage,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

REQUIRED_BATCH_KEYS = (
    'X',
    'Z',
    'y',
    'ns',
    'm',
    'n',
    'mask_d',
    'mask_q',
    'mask_n',
    'mask_m',
    'mask_mq',
    'mask_corr',
    'nu_ffx',
    'tau_ffx',
    'tau_rfx',
    'eta_rfx',
    'family_ffx',
    'family_sigma_rfx',
)

# Safeguard defaults. PSIS_K_THRESHOLD follows Yao et al. (2018): k̂ < 0.7 certifies the
# flow posterior as a usable importance proposal; above it the correction is unreliable
# and exact MCMC is recommended. MAP_Z_THRESHOLD flags posteriors whose mean drifts too
# far (in posterior SDs) from the flow-independent analytical MAP anchor; calibrate with
# experiments/evaluation/map_z_calibration.py on cached validation samples.
PSIS_K_THRESHOLD = 0.7
MAP_Z_THRESHOLD = 5.0
MIN_SAFEGUARD_SAMPLES = 64
# IMH min ESS below which the random-walk moves are least likely to close the gap (the warning
# says so); the IMH chain layout and flag thresholds live in posthoc/metropolis.py
IMH_ESS_NUTS = 10
# sample(random_walk=True): random-walk moves after the IMH on the datasets IMH_ESS_WARN flags.
# A CPU step costs in proportion to chains × IS² draws per group, a GPU step barely, so the GPU
# runs more of both: K=4 and 500 chains (half the sequential steps of 250 for the same draws).
RANDOM_WALK_DEFAULT = {
    'cpu': LocalMoves(n_inner=2, gate_ess=IMH_ESS_WARN),
    'cuda': LocalMoves(n_chains=500, n_inner=4, gate_ess=IMH_ESS_WARN),
}
# the safeguards whose flag a refit can clear, which MetaBeta.flagged reads
REFIT_FLAGS = ('psis_fallback', 'accept_flag', 'ess_flag', 'map_z_flag')
# warnings point at the user's call, the first frame outside metabeta and torch (torch's no_grad
# wrapper sits between MetaBeta.sample and its caller)
INTERNAL_PREFIXES = tuple(str(Path(m.__file__).parent) + os.sep for m in (metabeta, torch))

# rows (dataset × prior) per chunk of ``sample`` when ``batch_size`` is None, fewer where the
# chunk would pass the element budget (``chunk_rows``); the CUDA value is measured in #42
CHUNK_ROWS = {'cpu': 64, 'cuda': 256}
# largest share of padding in a chunk of a list of datasets when ``batch_size`` is None: on a laptop
# CPU, 50 datasets with 10-80 groups ran slower than a loop from 0.1 on at 4,000 draws (#119)
CHUNK_PADDING = {'cpu': 0.05, 'cuda': 1.0}
# warnings list at most this many datasets or rows, then the count
LISTED_ROWS = 5
# A submodel's limits on a dataset's dimensions: below a minimum or above a hard maximum it cannot
# take the dataset; above a soft maximum (more groups or rows than its training data) it takes it,
# and sample flags it.  (label, dimension checked against the minimum, dimension checked against
# the maximum, minimum key, maximum key, hard maximum)
ROUTING_LIMITS = (
    ('groups', 'm', 'm', 'min_m', 'max_m', False),
    ('rows per group', 'min_n_i', 'max_n_i', 'min_n', 'max_n', False),
    ('fixed effects', 'd', 'd', 'min_d', 'max_d', True),
    ('random effects', 'q', 'q', 'min_q', 'max_q', True),
    ('rows', 'n', 'n', None, 'max_n_total', False),
)

# the prior draws behind a plot: enough for a smooth density, few enough for its KDE to stay fast
PRIOR_DRAWS = 20_000
# the posterior draws whose replicates plot_ppd shows, evenly spaced: their KDEs take 0.25 s for 500
# outcomes, against 4 s for those of 1,000 draws
PPD_REPLICATIONS = 64

# what predict returns per row: the linear predictor, the expected response or a replicate
PREDICTION_KINDS = ('linear', 'mean', 'response')

K = TypeVar('K', bound=Hashable)
# a warning about the data found while preparing it, as data: (category, message)
Note = tuple[type[Warning], str]


def map_z_scores(
    proposal: 'Proposal',
    stats: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
) -> np.ndarray:
    """Per-dataset max |posterior mean − MAP| / posterior SD over valid parameter dims.

    The MAP estimates come from the (flow-independent) analytical GLMM fit that already
    conditions the summarizer, so a large max-z means the flow posterior drifted away
    from a likelihood-based anchor on this dataset - a symptom of data outside the
    training distribution.  Proposal and stats must live in the same (standardized)
    outcome scale.
    """
    eps = 1e-8

    def _z(samples: torch.Tensor, est: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mean = samples.float().mean(dim=-2)
        sd = samples.float().std(dim=-2).clamp_min(eps)
        return ((mean - est.float()).abs() / sd) * mask.float()

    z_parts = [_z(proposal.ffx, stats['beta_est'], batch['mask_d'])]
    if 'sigma_rfx_est' in stats:
        z_parts.append(_z(proposal.sigma_rfx, stats['sigma_rfx_est'], batch['mask_q']))
    if proposal.has_sigma_eps and 'sigma_eps_est' in stats:
        z_parts.append(
            _z(
                proposal.sigma_eps.unsqueeze(-1),
                stats['sigma_eps_est'],
                torch.ones_like(stats['sigma_eps_est']),
            )
        )
    return torch.cat(z_parts, dim=-1).max(dim=-1).values.cpu().numpy()


@dataclass
class RouterResult:
    """Inference output and routing metadata."""

    proposal: Proposal | None
    routes: list[str]
    validation: list[dict[str, Any]]
    log_probs: dict[str, torch.Tensor] | None = None
    diagnostics: dict[str, Any] | None = None
    param_names: dict[str, list[str]] | None = None
    formula: str | None = None
    priors_str: str | None = None
    group_names: list[str] | None = None
    prior_params: dict[str, np.ndarray] | None = None
    scale_info: 'ScaleInfo | None' = None
    batch: 'dict[str, torch.Tensor] | None' = None
    ns: np.ndarray | None = None
    safeguards: dict[str, Any] | None = None
    evidence: dict[str, Any] | None = None
    # the fitted preprocessor of a DataFrame call, through which predict and log_lik take new rows
    preprocessor: DataPreprocessor | None = None
    # the draws before _rescale_proposal and _restore_fixed_order, i.e. on the model's standardized
    # scale and in its layout, from which plot_ppd and posterior_predictive build the posterior
    # predictive on demand
    _model_draws: Proposal | None = field(default=None, repr=False)
    # the permutation from the model's fixed-effect layout to the formula's order, which
    # nuts applies to its draws as sample does
    _ffx_order: list[int] | None = field(default=None, repr=False)
    # each batch row's position (index) and label (value) in the DataFrame of a DataFrame call
    _rows: pd.Series | None = field(default=None, repr=False)


@dataclass
class _Metadata:
    """What a dataset's result carries beyond its rows: its parameter names, its scale
    information, its group labels, and the permutation from the model's fixed-effect layout
    (random slopes first) back to the formula's order."""

    param_names: dict[str, list[str]] | None = None
    scale_info: ScaleInfo | None = None
    group_names: list[str] | None = None
    ffx_order: list[int] | None = None
    preprocessor: DataPreprocessor | None = None
    rows: pd.Series | None = None


@dataclass
class _Prepared:
    """One input dataset of ``sample`` after preparation and routing: its batch at its own
    padding, whose rows are its priors, and its routes, validation, metadata (empty for
    collated input) and preparation notes."""

    label: Hashable
    batch: dict[str, torch.Tensor]
    routes: list[str]
    validation: list[dict[str, Any]]
    metadata: _Metadata
    notes: list[Note]

    @property
    def rows(self) -> int:
        return int(self.batch['X'].shape[0])


class MetaBeta:
    """Route dataloader-formatted datasets through a joint checkpoint.

    Models are instantiated lazily when their first compatible batch is run, or all at
    construction with ``warmup=True``.

    Tabular inputs are normalized through explicit stages: dataframe/parquet,
    preprocessed numpy dict, model dataset dict, then collated dataloader batch.
    Formula support is intentionally narrow and currently covers additive fixed
    terms plus one lme4-style random-effect term.  A categorical column enters as one
    indicator per level except its most frequent level, the reference; R's
    ``contr.treatment`` takes the first level instead.
    """

    @classmethod
    def from_pretrained(
        cls,
        family: str,
        *,
        cache_dir: str | Path | None = None,
        force_download: bool = False,
        device: str | torch.device = 'cpu',
        batch_size: int | None = None,
        warmup: bool = True,
        verbose: bool = True,
    ) -> 'MetaBeta':
        """Load a pretrained checkpoint for ``family`` from Hugging Face Hub.

        Downloads and caches the checkpoint automatically on first call.
        Subsequent calls reuse the cache unless the upstream tag has moved.

        Pretrained weights, downloaded by ``from_pretrained``: CC BY-NC-SA 4.0, non-commercial.

        Parameters
        ----------
        family:
            Likelihood family - ``"gaussian"`` (or ``"normal"``), ``"bernoulli"``, or
            ``"poisson"``, in any case.
        cache_dir:
            Override the default HF Hub cache (``~/.cache/huggingface/hub``).
        force_download:
            Re-download even if a cached copy exists.
        device:
            Torch device the models run on, e.g. ``"cuda"`` for a GPU.
        batch_size:
            Rows (one dataset under one prior) ``sample`` runs at a time through every
            stage, from the network pass to the diagnostics; ``None`` takes 64 rows on CPU
            and 256 on CUDA.  Large datasets run fewer rows at a time, so that a chunk's largest
            tensor stays within 1 GiB; lower it if they still run out of memory.  With ``None`` on
            CPU, a list of datasets also runs fewer rows at a time where their sizes differ, so
            that padding makes up at most 5% of a chunk and the call takes no longer than a loop.
        warmup:
            Build every submodel and run one discarded sampling pass on dummy data while
            loading, so the first ``sample`` call is as fast as later ones.  ``False`` loads
            faster and moves that cost to the first call.
        verbose:
            Print concise checkpoint download/load status messages.
        """
        from metabeta.utils.hub import download_checkpoint

        path = download_checkpoint(
            family,
            cache_dir=cache_dir,
            force_download=force_download,
            verbose=verbose,
        )
        if verbose:
            print(f'Loading metabeta checkpoint on {device}...', flush=True)
        api = cls(path, device=device, batch_size=batch_size, warmup=warmup)
        if verbose:
            print('Metabeta checkpoint ready.', flush=True)
        return api

    def __init__(
        self,
        joint_checkpoint: str | Path,
        *,
        device: str | torch.device = 'cpu',
        batch_size: int | None = None,
        warmup: bool = True,
    ) -> None:
        self.joint_checkpoint = Path(joint_checkpoint)
        self.device = torch.device(device)
        if batch_size is not None and batch_size < 1:
            raise ValueError(f'batch_size must be at least 1 or None (got {batch_size!r})')
        self.batch_size = batch_size

        payload = torch.load(self.joint_checkpoint, map_location='cpu', weights_only=True)
        if payload.get('_version') != JOINT_CHECKPOINT_VERSION:
            raise ValueError(f'unsupported joint checkpoint version: {payload.get("_version")!r}')
        if 'submodels' not in payload:
            raise KeyError('joint checkpoint is missing submodels')
        self.submodels = list(payload['submodels'])
        if not self.submodels:
            raise ValueError('joint checkpoint contains no submodels')
        self.submodels.sort(key=routing_sort_key)
        self._submodel_by_id = {str(entry['id']): entry for entry in self.submodels}
        if len(self._submodel_by_id) != len(self.submodels):
            raise ValueError('joint checkpoint contains duplicate submodel ids')
        self._models: dict[str, Approximator] = {}

        if warmup:
            # the first call's cost is paid once per process, not per submodel, so one pass on
            # the smallest submodel suffices; building the others spares their first batch (#19)
            self._warmup_submodel(self.submodels[0])
            for entry in self.submodels:
                self.model(str(entry['id']))

    def model(self, submodel_id: str) -> Approximator:
        """Return the lazily instantiated model for ``submodel_id``."""

        if submodel_id in self._models:
            return self._models[submodel_id]

        try:
            entry = self._submodel_by_id[submodel_id]
        except KeyError as exc:
            raise KeyError(f'unknown submodel id: {submodel_id}') from exc

        model_cfg = ApproximatorConfig(**entry['model_cfg'])
        model = Approximator(model_cfg).to(self.device)
        model.load_state_dict(entry['model_state'])
        model.eval()
        self._models[submodel_id] = model
        return model

    def prepare_data(
        self,
        data: Any,
        *,
        formula: str | None = None,
        priors: Any = None,
        prior_scale: str = 'standardized',
        preprocessor: DataPreprocessor | str | Path | None = None,
        fit_preprocessor: bool = True,
        group_name: str | None = None,
        likelihood_family: int | str | None = None,
        q: int | None = None,
        stage: str = 'batch',
        dry_run: bool = False,
    ) -> dict[str, torch.Tensor] | dict[str, np.ndarray] | list[
        dict[str, np.ndarray]
    ] | PreprocessReport:
        """Normalize supported input stages to a collated dataloader-style batch.

        Stages are intentionally layered:

        - DataFrames/parquet paths are tabular inputs.
        - ``DataPreprocessor`` turns tabular inputs into numpy dictionaries.
        - Formula/prior handling turns numpy dictionaries into model datasets.
        - ``collate_grouped`` turns model datasets into the tensor batch consumed
          by the router and approximator.

        A batch built from a formula carries the prior index and name of each row.
        """
        prepared, _, notes = self._prepare(
            data,
            formula=formula,
            priors=priors,
            prior_scale=prior_scale,
            preprocessor=preprocessor,
            fit_preprocessor=fit_preprocessor,
            group_name=group_name,
            likelihood_family=likelihood_family,
            q=q,
            stage=stage,
            dry_run=dry_run,
        )
        _warn_notes(notes)
        return prepared

    def _prepare(
        self,
        data: Any,
        *,
        formula: str | None = None,
        priors: Any = None,
        prior_scale: str = 'standardized',
        preprocessor: DataPreprocessor | str | Path | None = None,
        fit_preprocessor: bool = True,
        group_name: str | None = None,
        likelihood_family: int | str | None = None,
        q: int | None = None,
        stage: str = 'batch',
        dry_run: bool = False,
    ) -> tuple[Any, _Metadata, list[Note]]:
        """``prepare_data``'s stage, with the dataset's metadata (empty unless built from a
        formula) and its notes, the warnings about its data, which the caller emits."""
        if stage not in {'preprocessed', 'dataset', 'batch'}:
            raise ValueError(f'unknown prepare_data stage: {stage}')
        if prior_scale not in ('standardized', 'original'):
            raise ValueError(
                f"prior_scale must be 'standardized' or 'original', got {prior_scale!r}"
            )
        if prior_scale == 'original' and not _has_units(data):
            raise ValueError(
                "prior_scale='original' needs a DataFrame, a parquet path or preprocessed data "
                'that carry the means and SDs of the data, not a model dataset or a batch'
            )

        if isinstance(data, Dataloader):
            batch = data.full_batch()
            return return_prepared_stage(batch, stage), _Metadata(), []
        fitted: tuple[DataPreprocessor, pd.Series] | None = None

        if isinstance(data, (str, Path)):
            path = Path(data)
            if path.suffix == '.npz':
                loader = Dataloader(path, batch_size=self.batch_size)
                batch = loader.full_batch()
                return return_prepared_stage(batch, stage), _Metadata(), []
            if path.suffix == '.parquet':
                data = pd.read_parquet(path)
            else:
                raise ValueError(f'unsupported router input path suffix: {path.suffix}')

        if isinstance(data, pd.DataFrame):
            # a requested family resolves without the response type
            poisson = (
                likelihood_family is not None
                and resolve_likelihood_family(likelihood_family, y_type='count') == 2
            )
            preprocessed = self._preprocess_tabular(
                data,
                formula=formula,
                preprocessor=preprocessor,
                fit_preprocessor=fit_preprocessor,
                group_name=group_name,
                count_y=poisson,
                dry_run=dry_run,
            )
            if dry_run:
                return preprocessed, _Metadata(), []
            preprocessed, prep = preprocessed
            if stage == 'preprocessed':
                return preprocessed, _Metadata(), []
            positions = preprocessed['rows']
            fitted = (prep, pd.Series(data.index[positions], index=positions))
            data = preprocessed

        if isinstance(data, Mapping) and is_collated_batch(data):
            return return_prepared_stage(dict(data), stage), _Metadata(), []

        if isinstance(data, Mapping) and is_model_dataset(data):
            dataset = {str(k): v for k, v in data.items()}
            if stage == 'dataset':
                return dataset, _Metadata(), []
            batch = collate_grouped([dataset])
            return return_prepared_stage(batch, stage), _Metadata(), []

        if isinstance(data, Mapping) and is_preprocessed_dict(data):
            if stage == 'preprocessed':
                return {str(k): v for k, v in data.items()}, _Metadata(), []
            datasets, metadata, notes = self._build_model_datasets(
                data,
                formula=formula,
                priors=priors,
                prior_scale=prior_scale,
                likelihood_family=likelihood_family,
                q=q,
            )
            if fitted is not None:
                metadata.preprocessor, metadata.rows = fitted
            if stage == 'dataset':
                return (datasets[0] if len(datasets) == 1 else datasets), metadata, notes
            batch = self._collate_for_selected_submodel(datasets)
            return return_prepared_stage(batch, stage), metadata, notes

        if not isinstance(data, Mapping):
            raise TypeError('router input must be tabular, path-backed, preprocessed, or collated')
        raise TypeError('router input mapping does not match a supported data stage')

    def route(self, data: Any, **prepare_kwargs: Any) -> list[str]:
        """Return the selected submodel id for each dataset in ``data``, warning where a dataset
        lies outside what its submodel was trained on, as ``sample`` does."""

        batch, _, notes = self._prepare(data, **prepare_kwargs)
        if not isinstance(batch, dict) or not is_collated_batch(batch):
            raise TypeError('route requires data prepared to batch stage')
        routes, validation = self._route_batch(batch)
        self._warn_safeguards(_routing_flags(validation), None, _prior_texts(validation), notes)
        return routes

    def prior_table(self, data: Any, **prepare_kwargs: Any) -> pd.DataFrame:
        """Every parameter's prior in the data's units, one row per prior and parameter, as
        ``sample`` with the same arguments would use them; no network runs.

        Parameters are named as ``posterior_draws`` names its columns.  Each row gives the
        family, its location and scale in the data's units, the degrees of freedom ``df`` of a
        Student-t, η of the LKJ prior on the correlations and ``at``, where the prior
        applies.  A prior sits on the model's parameter, which the networks center at the
        predictors' means: the intercept is the response at the means with dummies at 0, a main
        effect of ``a:b`` the slope at the mean of ``b``, and beside random slopes the random
        intercept's SD and the correlations hold at their means.  Passing these values back
        with ``prior_scale='original'`` gives the same priors.  The summary's prior lines push
        a normal prior on the intercept and on a product's main effects to the predictors at 0
        instead, to describe the parameters it prints there.
        """
        if not _has_units(data):
            raise ValueError(
                'prior_table needs a DataFrame, a parquet path or preprocessed data that carry '
                'the means and SDs of the data'
            )
        datasets, metadata, notes = self._prepare(data, stage='dataset', **prepare_kwargs)
        _warn_notes(notes)
        datasets = [datasets] if isinstance(datasets, dict) else datasets
        rows = [
            row for k, dataset in enumerate(datasets) for row in _prior_rows(dataset, k, metadata)
        ]
        return pd.DataFrame(
            rows,
            columns=['prior', 'parameter', 'family', 'location', 'scale', 'df', 'eta', 'at'],
        )

    @overload
    def sample(
        self, data: list[pd.DataFrame] | tuple[pd.DataFrame, ...], **kwargs: Any
    ) -> list[RouterResult | None]:
        ...

    @overload
    def sample(self, data: Mapping[K, pd.DataFrame], **kwargs: Any) -> dict[K, RouterResult | None]:
        ...

    @overload
    def sample(self, data: Any, **kwargs: Any) -> RouterResult:
        ...

    @torch.no_grad()
    def sample(
        self,
        data: Any,
        *,
        n_samples: int = 1000,
        loo: bool = False,
        refine: bool | str = True,
        k_threshold: float = PSIS_K_THRESHOLD,
        map_z_threshold: float = MAP_Z_THRESHOLD,
        random_walk: LocalMoves | bool = False,
        evidence: bool = False,
        seed: int | None = None,
        **prepare_kwargs: Any,
    ) -> RouterResult | list[RouterResult | None] | dict[Any, RouterResult | None]:
        """Sample from the posterior, routing each dataset to the smallest compatible submodel.

        ``data`` is one dataset (a DataFrame, a parquet or ``.npz`` path, a preprocessed dict or a
        collated batch) or many: a list, a tuple or a dict of DataFrames under one formula, one
        set of priors and one preprocessing.  Many datasets return a list, or a dict with the
        same keys, holding one result per dataset as ``sample(df)`` would return it, with its own
        parameter names, scale information and group labels; datasets that need different
        submodels run in one call.  A dataset that cannot be prepared (a family, a number of
        effects or a minimum size outside the checkpoint's limits, a collinear named column, a
        near-constant or collinear product, a term or prior name that does not resolve) is
        skipped:
        ``None`` takes its place and one warning lists the skipped datasets with their reasons,
        and if every dataset fails the first error is raised with the dataset named.  Unsupported
        formula syntax and a wrong argument type raise at once.  Warnings name datasets by their
        key or index, and by the pair of dataset and prior under several priors; a warning about a
        dataset's data (e.g. a near-constant column) names them on its last line, so a
        ``message=`` filter still matches it.

        ``formula`` takes lme4's syntax with one grouping factor and two-way interactions:
        ``a:b``, and ``a*b`` for ``a + b + a:b``, also as random slopes, ``(a*b | g)``.  A
        product needs both main effects, a random one also the random intercept, and a product
        of two dummies raises.  The summary reads as lme4's: ``a`` is the slope at ``b = 0`` (at
        the reference level of a categorical ``b``), and ``a:b`` the change in that slope per
        unit of ``b``; a categorical ``f`` gives one ``f_B:b`` per level ``B`` besides the
        reference.  ``x_scale='standardized'`` reads ``a`` at the mean of ``b`` instead.  Priors
        address a product by that name (``'f:b'`` for all levels of ``f``) and sit on the
        model's coefficients: a prior on ``a`` is one on its slope at the mean of ``b``.
        ``(x || g)`` makes the random effects uncorrelated at the mean of ``x``, not at
        ``x = 0`` as in lme4.

        ``priors`` are on the standardized scale by default: per SD of each predictor, and of
        the response for the normal family.  ``prior_scale='original'`` takes them in the data's
        units, as brms does, and divides each location and scale by the factor that takes the
        model's coefficient there; it needs a DataFrame, a parquet path or preprocessed data.
        A prior on a slope, a product, a random slope's SD or ``σ_Residual`` then means what it
        means in lme4's parameterization, and η has no units.  The rest stay on the model's
        parameters, which the networks center at the predictors' means: the intercept is the
        response at the means with dummies at 0, a main effect of ``a:b`` the slope at the mean
        of ``b``, and beside random slopes the random intercept's SD and the correlations hold
        at the means.  ``prior_table`` lists every prior in the data's units before a fit.

        By default (``refine=True``, i.e. ``refine='imh'``) the flow posterior is refined
        by Independence Metropolis-Hastings: the flow serves as the proposal of a Markov
        chain targeting the exact rfx-marginalized posterior, in closed form (Normal) or
        through unbiased importance-sampling estimates of the marginal likelihood with a
        Laplace proposal (GLMMs, a pseudo-marginal chain), so the chain's stationary distribution does not
        depend on flow accuracy.  Both refinements redraw the rfx from their conditional at the
        accepted (or weighted) globals, so the local posterior network is not run at all:
        its cost is skipped and the analytical rfx estimate seeds the Laplace mode search
        instead (only the raw flow, ``refine=False``, samples it).  The proposal pool is
        over-drawn by the burn-in so exactly ``n_samples`` post-burn-in draws are returned.
        Per-dataset acceptance rates and a suggested pool size (the smallest ``n_samples``
        expected to reach the
        calibration-validated effective-draw target at the measured acceptance) are
        reported in ``RouterResult.safeguards``; datasets with mean acceptance below
        ``IMH_ACCEPT_WARN`` trigger a warning recommending the suggested size or NUTS
        (``nuts``, warm-started from the result).  The IMH can only revisit pool members, so where the flow lacks tail mass its
        chains repeat few states and the refined sample can be too narrow until n_samples is large;
        datasets whose minimum bulk ESS over the global parameters falls below
        ``IMH_ESS_WARN`` are flagged with a warning.  ``random_walk=True`` continues the IMH
        on the flagged datasets with pseudo-marginal random-walk moves on the same target
        (posthoc/metropolis.py, ``LocalMoves``; ``RANDOM_WALK_DEFAULT``, by device).  The
        moves may not close the gap, so the datasets they ran on still warn, recommending a
        check against NUTS (``nuts``): both modes flag the same datasets (``imh_flagged``).  A
        ``LocalMoves`` instance sets them, and its own gate, explicitly.  Per dataset, the safeguards record
        the flag ('ess_flag'), whether the moves ran ('random_walk_ran') and their acceptance
        ('random_walk_accept', NaN where they did not run).

        ``refine='is'`` selects the previous self-normalized importance-sampling
        correction instead, with the PSIS shape diagnostic k̂ (Yao et al., 2018) computed
        per dataset: datasets with k̂ <= ``k_threshold`` receive the correction, datasets
        above it keep the raw flow posterior and trigger a warning.  ``refine=False``
        returns the raw flow posterior.  Refinement (like the MAP cross-check) applies
        only when ``n_samples >= MIN_SAFEGUARD_SAMPLES`` and is skipped silently below.

        Independently of ``refine``, posterior means are cross-checked against the
        analytical MAP estimates that condition the model (a flow-independent anchor);
        datasets whose maximum |posterior mean − MAP| / posterior SD exceeds
        ``map_z_threshold`` trigger a warning.  Prior hyperparameters outside the range the
        network was trained on (``utils/priors.py``, ``TRAINED_RANGE``) trigger a warning that
        names them and their range ('prior_flag', values in 'prior_outside'): the network
        extrapolates there.  The default priors are Bambi's, with the scales outside that range
        lowered into it (``API_DEFAULT_SCALES``) and the Poisson intercept centered at
        log(mean(y)), clipped to that range, unless ``priors`` sets its mean.  A dataset larger
        than every submodel's training data (more groups, rows per group or rows) goes to the
        smallest submodel that fits it otherwise and triggers a warning that names the excess
        ('size_flag', values in 'size_outside').  All checks are reported in
        ``RouterResult.safeguards``.

        Every call also stores a fit metric (R², AUC or deviance) in
        ``RouterResult.diagnostics``; ``plot_ppd`` and ``posterior_predictive`` build the posterior
        predictive when called.  ``loo=True`` adds the PSIS-LOO NLL and its share of outcomes with
        a Pareto k̂ > 0.7, which cost about as much as the rest of the diagnostics together and
        need at least 30 draws.

        ``evidence=True`` also returns each dataset's log marginal likelihood log p(y) on the raw
        response scale in ``RouterResult.evidence``; the log Bayes factor between two models of
        the same data is the difference of their ``log_evidence``.  It costs one more likelihood
        pass (posthoc/evidence.py), needs ``n_samples >= MIN_SAFEGUARD_SAMPLES`` and warns where
        the PSIS k̂ of that pass or, with refinement, of the flow pool's weights exceeds
        ``k_threshold``.

        ``seed`` seeds torch for this call only: two calls with one seed return the same draws,
        as after ``torch.manual_seed(seed)``, and the caller's CPU and CUDA random streams stay
        as they were.  It reproduces the call as a whole, so a dataset's draws can differ between a
        batched and a separate call, and between containers that order or size datasets
        differently.
        """

        method = {True: 'imh', False: None}.get(refine, refine)
        if method not in (None, 'imh', 'is'):
            raise ValueError(f"refine must be True, False, 'imh' or 'is' (got {refine!r})")
        if random_walk is not False and method != 'imh':
            raise ValueError("random_walk requires refine='imh'")
        if evidence and n_samples < MIN_SAFEGUARD_SAMPLES:
            raise ValueError(f'evidence=True needs n_samples >= {MIN_SAFEGUARD_SAMPLES}')
        preset = 'cuda' if self.device.type == 'cuda' else 'cpu'
        moves = None
        if method == 'imh' and random_walk:
            moves = RANDOM_WALK_DEFAULT[preset] if random_walk is True else random_walk
        if n_samples < MIN_SAFEGUARD_SAMPLES:
            method = None

        labels = _as_container(data)
        container = labels is not None
        frames = [data[label] for label in labels] if container else [data]
        prepared = self._prepare_datasets(
            labels if container else [0], frames, container, prepare_kwargs
        )
        # a model's random initialization would draw from the seeded stream on its first use
        for route in {route for item in prepared.values() for route in item.routes}:
            self.model(route)

        # every stage runs per chunk of at most batch_size rows of one submodel, sorted by size,
        # and within the element budget
        order = sorted(prepared, key=lambda label: self._size_key(prepared[label]))
        max_rows = self.batch_size or CHUNK_ROWS[preset]
        # the rows of collated input are not sorted by size, so the bound would leave chunks of
        # one or two
        bounded = container and self.batch_size is None
        chunks = _cut_chunks(
            prepared,
            order,
            draws=_pool_size(n_samples, method),
            max_rows=max_rows,
            max_padding=CHUNK_PADDING[preset] if bounded else 1.0,
        )
        pieces: dict[Hashable, list[dict[str, Any]]] = {label: [] for label in prepared}
        results: dict[Hashable, RouterResult] = {}
        n_rows = sum(item.rows for item in prepared.values())
        # a one-chunk call shows no bar; otherwise `disable` stays unset so TQDM_DISABLE applies
        silent = {'disable': True} if len(chunks) == 1 else {}
        with _seeded(seed), tqdm(total=n_rows, unit='dataset', leave=False, **silent) as bar:
            for chunk in chunks:
                batch = self._chunk_batch(prepared, chunk)
                routes = [route for label, _, _ in chunk for route in prepared[label].routes]
                out = self._sample_chunk(
                    batch,
                    routes,
                    n_samples=n_samples,
                    method=method,
                    k_threshold=k_threshold,
                    map_z_threshold=map_z_threshold,
                    moves=moves,
                    evidence=evidence,
                    loo=loo,
                )
                offset = 0
                for label, start, end in chunk:
                    pieces[label].append(_slice_rows(out, offset, offset + end - start))
                    offset += end - start
                    if end == prepared[label].rows:  # its last slice: free the chunk's tensors
                        results[label] = self._assemble_result(
                            prepared[label], pieces.pop(label), prepare_kwargs
                        )
                bar.update(offset)

        ordered = [results[label] for label in prepared]  # input order
        self._warn_safeguards(
            _flag_rows(ordered, 'safeguards'),
            _flag_rows(ordered, 'evidence'),
            _row_labels(list(prepared.values()), with_dataset=container),
            _group_notes(list(prepared.values()), with_dataset=container),
        )
        if not container:
            return results[0]
        if isinstance(data, Mapping):
            return {label: results.get(label) for label in labels}
        return [results.get(label) for label in labels]

    def _prepare_datasets(
        self,
        labels: list[Hashable],
        frames: list[Any],
        container: bool,
        prepare_kwargs: dict[str, Any],
    ) -> dict[Hashable, _Prepared]:
        """Prepare and route each dataset on its own, by label.  A ``ValueError`` or
        ``KeyError`` raised for one dataset of a container skips it (absent from the result, one
        warning per call); other errors raise at once, and so does the first error when every
        dataset fails.  Each dataset keeps its notes, which ``sample`` emits with the safeguards;
        a library's warnings pass through as raised."""
        prepared: dict[Hashable, _Prepared] = {}
        skipped: list[tuple[Hashable, Exception]] = []
        for label, frame in zip(labels, frames):
            try:
                prepared[label] = self._prepare_dataset(frame, label, prepare_kwargs)
            except (ValueError, KeyError) as exc:
                skipped.append((label, exc))
        if not prepared:
            label, exc = skipped[0]
            if container:
                exc.add_note(f'raised while preparing dataset {label!r}')
            raise exc
        if skipped:
            reasons = [
                f'  {label!r}: {(str(exc).splitlines() or [type(exc).__name__])[0]}'
                for label, exc in skipped[:LISTED_ROWS]
            ]
            if len(skipped) > LISTED_ROWS:
                reasons.append(f'  ... {len(skipped)} in all')
            warnings.warn(
                f'Skipped {len(skipped)} of {len(labels)} dataset(s) that could not be prepared '
                '(None in their place):\n' + '\n'.join(reasons),
                skip_file_prefixes=INTERNAL_PREFIXES,
            )
        return prepared

    def _prepare_dataset(
        self, data: Any, label: Hashable, prepare_kwargs: dict[str, Any]
    ) -> _Prepared:
        """One dataset prepared to a batch at its own padding, validated and routed; the batch
        stays on the CPU, and ``_chunk_batch`` moves each chunk to the device."""
        batch, metadata, notes = self._prepare(data, **prepare_kwargs)
        if not isinstance(batch, dict) or not is_collated_batch(batch):
            raise TypeError('sample requires data prepared to batch stage')
        notes += self._validate_batch_format(batch)
        routes, validation = self._route_batch(batch)
        for entry in validation:
            entry['dataset'] = label
        return _Prepared(label, batch, routes, validation, metadata, notes)

    def _size_key(self, item: _Prepared) -> tuple[tuple[float, str], int, int]:
        """Submodel, then number of groups, then largest group (the batch's own padding)."""
        submodel = routing_sort_key(self._submodel_by_id[item.routes[0]])
        return submodel, item.batch['mask_n'].shape[1], item.batch['mask_n'].shape[2]

    def _chunk_batch(
        self, items: dict[Hashable, _Prepared], chunk: list[tuple[Hashable, int, int]]
    ) -> dict[str, torch.Tensor]:
        """A chunk's batch at its own padding on the device: the slices of its datasets'
        batches, joined.  A formula batch is at its own padding already; a slice of collated
        input (a Dataloader batch) keeps its parent's and shrinks."""
        slices = [slice_batch(items[label].batch, start, end) for label, start, end in chunk]
        return to_device(trim_batch_padding(concat_batches(slices)), self.device)

    def _assemble_result(
        self, item: _Prepared, pieces: list[dict[str, Any]], prepare_kwargs: dict[str, Any]
    ) -> RouterResult:
        """One dataset's result from its slices of the chunk outputs."""
        batch = item.batch
        out = _join_rows(pieces)
        proposal = out['proposal'].resize_groups(batch['mask_n'].shape[1])
        # the rescaling and the reordering below replace these tensors and leave them intact
        model_draws = Proposal(
            {'global': {'samples': proposal.samples_g}, 'local': {'samples': proposal.samples_l}},
            has_sigma_eps=proposal.has_sigma_eps,
            d_corr=proposal.d_corr,
        )
        diags = self._finish_diagnostics(batch, out['diags'])
        self._rescale_proposal(proposal, batch)
        prior_params: dict[str, np.ndarray] = {
            key: batch[key].float().cpu().numpy()
            for key in ('tau_ffx', 'nu_ffx', 'tau_rfx', 'eta_rfx', 'tau_eps')
            if key in batch
        }
        for key in ('family_ffx', 'family_sigma_rfx', 'family_sigma_eps'):
            if key in batch:
                prior_params[key] = batch[key].long().cpu().numpy()
        safeguards = out['safeguards'] | _routing_flags(item.validation)
        meta = item.metadata
        self._restore_fixed_order(proposal, prior_params, diags, safeguards, meta.ffx_order)
        return RouterResult(
            proposal=proposal,
            routes=item.routes,
            validation=item.validation,
            diagnostics=diags,
            param_names=meta.param_names,
            formula=prepare_kwargs.get('formula'),
            priors_str=_prior_str(prepare_kwargs.get('priors')),
            group_names=meta.group_names,
            prior_params=prior_params or None,
            scale_info=meta.scale_info,
            batch=batch,
            ns=batch['ns'].cpu().numpy() if 'ns' in batch else None,
            safeguards=safeguards,
            evidence=out['evidence'],
            preprocessor=meta.preprocessor,
            _model_draws=model_draws,
            _ffx_order=meta.ffx_order,
            _rows=meta.rows,
        )

    def _sample_chunk(
        self,
        batch: dict[str, torch.Tensor],
        routes: list[str],
        *,
        n_samples: int,
        method: str | None,
        k_threshold: float,
        map_z_threshold: float,
        moves: LocalMoves | None,
        evidence: bool,
        loo: bool,
    ) -> dict[str, Any]:
        """Today's pipeline on one chunk: network pass, refinement (``method`` None skips it),
        evidence, MAP check and per-row diagnostics.  Returns the chunk's proposal and its
        per-row numbers and flags; ``_join_rows`` concatenates them and ``_warn_safeguards``
        turns the flags into warnings."""
        # both refinements redraw the rfx from their conditional, so the local posterior is
        # skipped for them
        pool = _pool_size(n_samples, method)
        proposal, stats = self._run_routed(batch, routes, n_samples=pool, local=method is None)
        safeguards: dict[str, Any] = {}
        if method is not None:
            proposal, safeguards = self._refine_and_check(
                proposal,
                batch,
                method=method,
                k_threshold=k_threshold,
                n_samples=n_samples,
                moves=moves,
            )
        log_ev = None
        if evidence:
            pool_k = safeguards.get('psis_k')  # None without refinement
            log_ev = self._evidence(proposal, batch, k_threshold=k_threshold, pool_k=pool_k)
        if n_samples >= MIN_SAFEGUARD_SAMPLES:
            safeguards |= self._map_consistency(proposal, stats, batch, threshold=map_z_threshold)
        diags = self._compute_diagnostics(proposal, batch, loo=loo)
        return {'proposal': proposal, 'safeguards': safeguards, 'evidence': log_ev, 'diags': diags}

    @staticmethod
    def _warn_safeguards(
        safeguards: dict[str, Any],
        evidence: dict[str, Any] | None,
        labels: list[str],
        notes: Sequence[Note] = (),
    ) -> None:
        """The preparation ``notes``, then at most one warning per check for the rows the
        safeguards flagged.  A warning opens with the check and how many of the call's fits
        failed it, lists the first ``LISTED_ROWS`` of them by their ``labels`` with their
        values, and ends with the consequence and the remedies.  A call with one fit gets its
        value in the opening line instead."""
        _warn_notes(notes)
        sg = safeguards
        nuts = 'NUTS: MetaBeta.nuts(result)'
        check = 'Remedy: check against NUTS, MetaBeta.nuts(result)'

        def warn(
            rows: np.ndarray, header: str, rule: str, value: Callable[[int], str], tail: str
        ) -> None:
            if not rows.size:
                return
            rule = f' ({rule})' if rule else ''
            if len(labels) == 1:
                opening = f'{header}: {value(rows[0])}{rule}.'
            else:
                listed = [f'  {labels[i]}: {value(i)}' for i in rows[:LISTED_ROWS]]
                if rows.size > LISTED_ROWS:
                    listed.append(f'  ... and {rows.size - LISTED_ROWS} more')
                opening = '\n'.join(
                    [f'{header} for {rows.size} of {len(labels)} fits{rule}:', *listed]
                )
            warnings.warn(f'{opening}\n{tail}', skip_file_prefixes=INTERNAL_PREFIXES)

        if 'accept_flag' in sg:
            a_bar, ess_min, ran = sg['accept_rate'], sg['ess_min'], sg['random_walk_ran']
            a_max, e_max = f'{sg["accept_threshold"]:g}', f'{sg["ess_threshold"]:g}'
            # where the random-walk moves ran, they continued the chains the first two describe,
            # and one warning covers both: the default mode's rows warn there too
            accept = np.flatnonzero(sg['accept_flag'] & ~ran)
            ess = np.flatnonzero(sg['ess_flag'] & ~ran)
            moved = np.flatnonzero((sg['accept_flag'] | sg['ess_flag']) & ran)
            ess_floor = np.floor(ess_min)  # so a flagged 149.6 does not print as 150
            low = (ess_min[ess] < IMH_ESS_NUTS).any()
            low_moved = (ess_min[moved] < IMH_ESS_NUTS).any()
            # the caller's LocalMoves ran, but its gate left these datasets unmoved
            walk = (
                f'random_walk with gate_ess of at least {e_max}'
                if sg['refine_method'].endswith('+moves')
                else 'random_walk=True'
            )
            warn(
                accept,
                'Low IMH acceptance',
                f'acceptance < {a_max}',
                lambda i: f'acceptance {a_bar[i]:.2f}, '
                f'suggested n_samples {sg["suggested_n_samples"][i]:.0f}',
                'The network is far from the posterior, so the intervals can be too narrow. '
                'Remedies, in order:\n'
                '  1. more draws: the suggested n_samples\n'
                f'  2. {nuts}',
            )
            warn(
                ess,
                'Low effective sample size (ESS)',
                f'min ESS < {e_max}',
                lambda i: f'min ESS {ess_floor[i]:.0f}',
                'The IMH chains repeat few draws, so the intervals can be too narrow. '
                'Remedies, in order:\n'
                '  1. more draws (n_samples)\n'
                f'  2. {walk}'
                + (f' (may not suffice below min ESS {IMH_ESS_NUTS})' if low else '')
                + f'\n  3. {nuts}',
            )
            warn(
                moved,
                'Random-walk moves ran after a weak IMH',
                f'acceptance < {a_max} or min ESS < {e_max}',
                lambda i: f'acceptance {a_bar[i]:.2f}, min ESS {ess_floor[i]:.0f}',
                'The moves may not close the gap'
                + (f', least of all below min ESS {IMH_ESS_NUTS}' if low_moved else '')
                + f', so the intervals can still be too narrow.\n{check}.',
            )
        for key, header, remedy in (
            (
                'prior',
                'Prior outside the range the network was trained on',
                ', or a prior inside it',
            ),
            ('size', 'Data larger than the network was trained on', ''),
        ):
            outside = sg[f'{key}_outside']
            warn(
                np.flatnonzero(sg[f'{key}_flag']),
                header,
                '',
                lambda i: outside[i],
                f'The network extrapolates there, so the posterior can be off.\n{check}{remedy}.',
            )
        if 'psis_fallback' in sg:
            warn(
                np.flatnonzero(sg['psis_fallback']),
                'PSIS check failed',
                f'k̂ > {sg["psis_k_threshold"]:g}',
                lambda i: f'k̂ = {sg["psis_k"][i]:.2f}',
                'The importance correction does not apply there, so the raw posterior is '
                'returned and may be inaccurate. Remedies, in order:\n'
                "  1. random_walk=True with the default refine='imh'\n"
                f'  2. {nuts}',
            )
        if evidence is not None:
            warn(
                np.flatnonzero(evidence['psis_flag']),
                'Evidence check failed',
                f'k̂ > {evidence["psis_k_threshold"]:g}',
                lambda i: f'k̂ = {evidence["psis_k_max"][i]:.2f}',
                'The log-evidence and any Bayes factor built on it may be inaccurate. '
                'Treat those values with caution and consider bridge sampling on exact MCMC '
                '(e.g. NUTS) draws instead.',
            )
        if 'map_z_flag' in sg:
            warn(
                np.flatnonzero(sg['map_z_flag']),
                'MAP check failed',
                f'MAP z > {sg["map_z_threshold"]:g}',
                lambda i: f'MAP z = {sg["map_z"][i]:.1f}',
                'The posterior mean lies far from the analytical point estimate (in posterior '
                'SDs), so the data may lie outside what the network was trained on.\n'
                f'{check}.',
            )

    @staticmethod
    def _restore_fixed_order(
        proposal: Proposal,
        prior_params: dict[str, np.ndarray],
        diags: dict[str, Any],
        safeguards: dict[str, Any],
        order: list[int] | None,
    ) -> None:
        """Permute the fixed-effect columns from the model's layout (random slopes first) back
        to the user's formula order. Padding columns stay in place, and ``result.batch`` keeps
        the model's layout."""
        if order is None or order == sorted(order):
            return

        def lead(n: int) -> list[int]:
            return order + list(range(len(order), n))

        g = proposal.samples_g
        d = proposal.d
        proposal.data['global']['samples'] = torch.cat([g[..., lead(d)], g[..., d:]], dim=-1)
        for key in ('tau_ffx', 'nu_ffx'):
            if key in prior_params:
                prior_params[key] = prior_params[key][:, lead(prior_params[key].shape[1])]
        if 'ess' in safeguards:  # (B, D_g), ffx columns first
            safeguards['ess'] = safeguards['ess'][:, lead(safeguards['ess'].shape[1])]
        if 'param_summary' in diags:
            summary = diags['param_summary']['ffx']
            diags['param_summary']['ffx'] = {
                k: v[..., lead(v.shape[-1])] for k, v in summary.items()
            }

    @staticmethod
    def _dummy_response(family: int | None, n: int, rng: np.random.Generator) -> np.ndarray:
        """``n`` responses the family's checkpoint accepts: 0/1, counts, else Gaussian."""
        if family == 1:
            return rng.integers(0, 2, size=n).astype(float)
        if family == 2:
            return rng.integers(0, 10, size=n).astype(float)
        return rng.standard_normal(n)

    def _warmup_submodel(self, entry: dict) -> None:
        """Warm the default sampling path on minimal dummy data routed to ``entry``."""
        r = entry.get('routing', {})
        d = max(int(r.get('min_d', 1)), 2)  # at least intercept + one covariate
        q = int(r.get('min_q', 1))
        fam = int(r.get('likelihood_family', 0))
        min_m = max(
            5, int(r.get('min_m', 0)) + 1, max(d, q * (q + 1) // 2) + int(r.get('min_bg_df', 0)) + 1
        )
        min_n = max(4, int(r.get('min_n', 0)) + 1, q + int(r.get('min_within_df', 0)) + 1)
        n = min_m * min_n

        rng = np.random.default_rng(0)
        dummy: dict[str, Any] = {'_y': self._dummy_response(fam, n, rng)}
        for j in range(d - 1):
            dummy[f'_x{j}'] = rng.standard_normal(n)
        dummy['_g'] = np.repeat(np.arange(min_m), min_n)

        fixed = ' + '.join(f'_x{j}' for j in range(d - 1))
        rfx_slopes = (' + ' + ' + '.join(f'_x{j}' for j in range(q - 1))) if q > 1 else ''
        formula = f'_y ~ {fixed} + (1{rfx_slopes} | _g)'

        self.warmup(pd.DataFrame(dummy), formula=formula, likelihood_family=fam)

    def warmup(self, data: Any = None, **prepare_kwargs: Any) -> None:
        """Run the default sampling path once, IMH at ``MIN_SAFEGUARD_SAMPLES`` draws, so the
        first real call is as fast as later ones.  Its draws and warnings are discarded.

        ``warmup=True`` (the default) does this at ``__init__`` time; the cost it removes is
        paid once per process, so one pass serves every submodel.  Call this explicitly only
        if ``warmup=False`` was passed.

        ``data`` is optional when ``formula`` is passed as a keyword argument:
        a minimal dummy DataFrame is generated automatically from the formula
        so no real data is required.
        """
        if data is None:
            formula = prepare_kwargs.get('formula')
            if not formula:
                raise ValueError('warmup requires either data or a formula= kwarg')
            from metabeta.utils.api import parse_formula

            spec = parse_formula(formula)
            d = len(spec.fixed_terms) + (1 if spec.intercept else 0)
            q = len(spec.random_terms)

            min_m, min_n = 5, 4
            fam: int | None = None
            for entry in self.submodels:
                r = entry.get('routing', {})
                if r.get('min_d', 0) <= d <= r.get('max_d', 9999):
                    bg_df = int(r.get('min_bg_df', 0))
                    within_df = int(r.get('min_within_df', 0))
                    min_m = max(
                        min_m, int(r.get('min_m', 0)) + 1, max(d, q * (q + 1) // 2) + bg_df + 1
                    )
                    min_n = max(min_n, int(r.get('min_n', 0)) + 1, q + within_df + 1)
                    if fam is None and 'likelihood_family' in r:
                        fam = int(r['likelihood_family'])

            rng = np.random.default_rng(0)
            n = min_m * min_n
            dummy: dict[str, Any] = {}
            if spec.target:
                dummy[spec.target] = self._dummy_response(fam, n, rng)
            for term in spec.fixed_terms:
                if ':' not in term:  # sample builds each product from its main effects
                    dummy[term] = rng.standard_normal(n)
            if spec.group_name:
                dummy[spec.group_name] = np.repeat(np.arange(min_m), min_n)
            data = pd.DataFrame(dummy)
        # the draws are discarded, and so are the warnings about them
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.sample(data, n_samples=MIN_SAFEGUARD_SAMPLES, **prepare_kwargs)

    @torch.no_grad()
    def forward(self, data: Any, **prepare_kwargs: Any) -> RouterResult:
        """Evaluate the forward log-probability path for batches with parameters.

        Mixed-submodel batches are not yet supported for forward passes.  Rows outside what
        their submodel was trained on (size or prior) warn and are flagged in
        ``RouterResult.safeguards``, as in ``sample``.
        """

        batch, _, notes = self._prepare(data, **prepare_kwargs)
        if not isinstance(batch, dict) or not is_collated_batch(batch):
            raise TypeError('forward requires data prepared to batch stage')
        notes += self._validate_batch_format(batch)
        routes, validation = self._route_batch(batch)

        unique_ids = list(dict.fromkeys(routes))
        if len(unique_ids) != 1:
            raise NotImplementedError(
                'mixed-submodel forward pass is not yet supported; route one compatible '
                'dataset family at a time'
            )
        submodel_id = unique_ids[0]
        batch = to_device(batch, self.device)
        model = self.model(submodel_id)
        self._validate_batch_matches_model(batch, model)
        log_probs = model(batch)
        flags = _routing_flags(validation)
        self._warn_safeguards(flags, None, _prior_texts(validation), notes)
        return RouterResult(
            proposal=None,
            routes=routes,
            validation=validation,
            log_probs=log_probs,
            safeguards=flags,
        )

    @torch.no_grad()
    def log_prob(self, data: Any, **prepare_kwargs: Any) -> RouterResult:
        """Compute log-probability of parameters in ``data`` under the routed posterior.

        The batch must contain target parameter arrays (``ffx``, ``sigma_rfx``,
        ``rfx``).  These are included automatically when data enters through the
        formula/prior path; callers passing a raw collated batch must supply them.

        Returns a ``RouterResult`` with ``log_probs`` set to a dict containing
        ``'global'`` and ``'local'`` log-probability tensors, shape ``(B,)`` and
        ``(B, m)`` respectively.

        Mixed-submodel batches are not yet supported.  Rows outside what their submodel was
        trained on (size or prior) warn and are flagged in ``RouterResult.safeguards``, as in
        ``sample``.
        """
        batch, _, notes = self._prepare(data, **prepare_kwargs)
        if not isinstance(batch, dict) or not is_collated_batch(batch):
            raise TypeError('log_prob requires data prepared to batch stage')
        notes += self._validate_batch_format(batch)
        self._validate_parameter_keys(batch)
        routes, validation = self._route_batch(batch)

        unique_ids = list(dict.fromkeys(routes))
        if len(unique_ids) != 1:
            raise NotImplementedError(
                'mixed-submodel log_prob is not yet supported; route one compatible '
                'dataset family at a time'
            )
        submodel_id = unique_ids[0]
        batch = to_device(batch, self.device)
        model = self.model(submodel_id)
        self._validate_batch_matches_model(batch, model)
        log_probs = model(batch)
        flags = _routing_flags(validation)
        self._warn_safeguards(flags, None, _prior_texts(validation), notes)
        return RouterResult(
            proposal=None,
            routes=routes,
            validation=validation,
            log_probs=log_probs,
            safeguards=flags,
        )

    def nuts(
        self,
        result: RouterResult,
        *,
        warmup: int = 1000,
        draws: int = 1000,
        chains: int = 4,
        target_accept: float = 0.8,
        seed: int | None = None,
    ) -> RouterResult:
        """Refit a ``sample`` result with the No-U-Turn Sampler (NUTS) and return a new
        ``RouterResult``, which every report reads; the input stays as it was.

        Needs PyMC: ``pip install "metabeta[nuts]"``.

        ``result`` comes from ``sample`` under any ``refine``; pass a container's results one by
        one.  NUTS fits each row (dataset × prior) in row order, on the data, formula and priors
        the model saw: ``warmup`` tuning steps, then ``draws`` draws in each of ``chains``
        chains, with a maximum tree depth of 12 and PyMC's default number of cores.
        The warm start sets each chain's start point to one of the result's draws and the
        diagonal mass matrix to their variance, and the tuning adapts both further.

        The new result holds ``chains * draws`` draws per row, on the data's scale and in the
        formula's order, as ``sample`` returns them.  Its ``safeguards`` replace ``sample``'s
        checks with ``refine_method='nuts'`` and, per row and over every sampled parameter, the
        max R-hat ('rhat_max'), the min bulk and tail ESS ('ess_bulk_min', 'ess_tail_min') and
        the number of divergent transitions ('divergences'); the summary footer prints them.
        The fit metric, and the LOO metrics of a ``loo=True`` result, are recomputed on the NUTS
        draws.  ``evidence`` is None.

        NUTS runs on the CPU whatever the device.  The first fit in a process spends about half
        a minute compiling the model; later fits take seconds.  PyMC prints its progress bar and
        its warnings, and the call adds none.  Remedies for a poor run:

        - **R-hat above 1.01 or a low ESS** (Vehtari et al., 2021): more ``warmup`` and ``draws``.
        - **Divergences:** a higher ``target_accept``, e.g. 0.95.

        An integer ``seed`` reproduces the call, with one random stream per row, once PyTensor
        has compiled the model: the call that compiles it can draw differently.
        """
        try:
            import pymc  # noqa: F401
        except ImportError as exc:
            raise ImportError('MetaBeta.nuts needs PyMC: pip install "metabeta[nuts]"') from exc
        if not isinstance(result, RouterResult):
            raise TypeError(f'nuts takes a RouterResult, got {type(result).__name__}')
        if result._model_draws is None or result.batch is None:
            raise ValueError('nuts needs a result with draws: pass the result of sample()')

        batch = result.batch
        proposal, safeguards = nuts_rows(
            batch,
            result._model_draws,
            warmup=warmup,
            draws=draws,
            chains=chains,
            target_accept=target_accept,
            seed=seed,
        )
        # the rescaling and the reordering below replace these tensors and leave them intact
        model_draws = Proposal(
            {'global': {'samples': proposal.samples_g}, 'local': {'samples': proposal.samples_l}},
            has_sigma_eps=proposal.has_sigma_eps,
            d_corr=proposal.d_corr,
        )
        loo = 'loo_nll_vals' in (result.diagnostics or {})
        diags = self._finish_diagnostics(batch, self._compute_diagnostics(proposal, batch, loo=loo))
        self._rescale_proposal(proposal, batch)
        safeguards = {'refine_method': 'nuts'} | safeguards
        # the input's prior parameters are in the formula's order already
        self._restore_fixed_order(proposal, {}, diags, safeguards, result._ffx_order)
        return replace(
            result,
            proposal=proposal,
            diagnostics=diags,
            safeguards=safeguards,
            evidence=None,
            _model_draws=model_draws,
        )

    def flagged(
        self,
        results: Mapping[K, RouterResult | None] | Sequence[RouterResult | None],
        data: Mapping[K, pd.DataFrame] | Sequence[pd.DataFrame],
    ) -> dict[Any, pd.DataFrame]:
        """Return the datasets of ``data`` whose fit in ``results`` failed a check of ``sample``,
        keyed as ``results`` (by position for a list).

        A fit counts if any of its rows failed a check that a refit can pass: the PSIS check of
        ``refine='is'``, the IMH acceptance or ESS, or the MAP check.  A prior or dataset outside
        the trained range does not count, since a refit flags it again.  A skipped dataset
        (``None``) is left out.  Thus, ``results |= mb.sample(mb.flagged(results, data), ...)``
        refits the flagged datasets of a dict, e.g. with ``random_walk=True``.
        """
        pairs = results.items() if isinstance(results, Mapping) else enumerate(results)
        return {
            key: data[key]
            for key, result in pairs
            if result is not None
            and any(np.any(result.safeguards.get(flag, False)) for flag in REFIT_FLAGS)
        }

    def _compute_diagnostics(
        self, proposal: Proposal, batch: dict[str, torch.Tensor], *, loo: bool
    ) -> dict[str, Any]:
        """Per-row diagnostics of one chunk; ``_finish_diagnostics`` adds the whole's aggregates."""
        lf = int(batch['likelihood_family'].flatten()[0].item())
        pp = _predictive.get_posterior_predictive(proposal, batch, likelihood_family=lf)

        vals = _scores.predictive_fit(pp, batch, proposal.weights, lf)
        diags = {'fit_vals': vals}
        if not loo:
            return diags

        # PSIS over every observation, the costly part, then the PPC NLL and parameter summaries
        log_p = pp.log_prob(batch['y'].unsqueeze(-1))  # (B, m, n, S)
        ppc_nll = _scores.nll(log_p, batch['mask_n'], proposal.weights)
        loo_nll_vals, loo_k_share_vals = _scores.loo(log_p, batch['mask_n'], proposal.weights)

        def _summarize(samples: torch.Tensor, dim: int) -> dict[str, torch.Tensor]:
            s = samples.float()
            return {
                'mean': s.mean(dim=dim),
                'median': torch.quantile(s, 0.5, dim=dim),
                'lower': torch.quantile(s, 0.025, dim=dim),
                'upper': torch.quantile(s, 0.975, dim=dim),
            }

        param_summary: dict[str, Any] = {
            'ffx': _summarize(proposal.ffx, dim=-2),
            'sigma_rfx': _summarize(proposal.sigma_rfx, dim=-2),
        }
        if proposal.has_sigma_eps:
            param_summary['sigma_eps'] = _summarize(proposal.sigma_eps, dim=-1)
        return diags | {
            'ppc_nll': ppc_nll,
            'param_summary': param_summary,
            'loo_nll_vals': loo_nll_vals,
            'loo_k_share_vals': loo_k_share_vals,
        }

    @staticmethod
    def _finish_diagnostics(
        batch: dict[str, torch.Tensor], diags: dict[str, Any]
    ) -> dict[str, Any]:
        """The fit aggregates over the whole's rows."""
        lf = int(batch['likelihood_family'].flatten()[0].item())
        b = int(batch['X'].shape[0])
        label = {0: 'R²', 1: 'AUC', 2: 'Deviance'}[lf]
        agg = (lambda t: t.item()) if b == 1 else (lambda t: t.mean().item())
        out = {
            'fit': agg(diags['fit_vals']),
            'fit_label': label if b == 1 else f'Mean {label}',
        }
        if 'loo_nll_vals' in diags:
            out |= {
                'loo_nll': agg(diags['loo_nll_vals']),
                'loo_k_share': agg(diags['loo_k_share_vals']),
            }
        return diags | out

    def _validate_parameter_keys(self, batch: Mapping[str, Any]) -> None:
        missing = [k for k in ('ffx', 'sigma_rfx', 'rfx') if k not in batch]
        if missing:
            raise KeyError(f'batch is missing parameter keys for log_prob: {missing}')

        B, M, _, d = batch['X'].shape
        q = batch['Z'].shape[-1]
        if tuple(batch['ffx'].shape) != (B, d):
            raise ValueError(f'ffx must have shape ({B}, {d}), got {tuple(batch["ffx"].shape)}')
        if tuple(batch['sigma_rfx'].shape) != (B, q):
            raise ValueError(
                f'sigma_rfx must have shape ({B}, {q}), got {tuple(batch["sigma_rfx"].shape)}'
            )
        if batch['rfx'].ndim != 3 or batch['rfx'].shape[0] != B or batch['rfx'].shape[-1] != q:
            raise ValueError(
                f'rfx must have shape (B={B}, m, q={q}), got {tuple(batch["rfx"].shape)}'
            )

    @torch.no_grad()
    def _run_routed(
        self,
        batch: dict[str, torch.Tensor],
        routes: list[str],
        *,
        n_samples: int,
        local: bool = True,
    ) -> tuple[Proposal, dict[str, torch.Tensor] | None]:
        """Run inference for a single-submodel batch; returns (proposal, analytical stats).

        The analytical GLMM statistics that condition the summarizer are computed here
        once and threaded through ``estimate`` so the MAP consistency safeguard can reuse
        them without a second fit.  With ``local=False`` the local posterior is skipped and
        the analytical rfx estimate stands in for its samples (the refinements redraw the
        rfx anyway).
        """
        unique_ids = list(dict.fromkeys(routes))
        if len(unique_ids) != 1:
            # datasets given as DataFrames never share a chunk across submodels; the rows of one
            # collated batch are padded alike and can only run on one
            raise ValueError(
                f'the rows of a collated batch route to different submodels {unique_ids}; pass '
                'the datasets as a list or dict of DataFrames instead'
            )
        submodel_id = unique_ids[0]
        model = self.model(submodel_id)
        self._validate_batch_matches_model(batch, model)
        stats = model._data_statistics(batch) if model.analytical_context else None
        proposal = model.estimate(batch, n_samples=n_samples, stats=stats, local=local)
        return proposal, stats

    def _refine_and_check(
        self,
        proposal: Proposal,
        batch: dict[str, torch.Tensor],
        *,
        method: str,
        k_threshold: float,
        n_samples: int,
        moves: LocalMoves | None = None,
    ) -> tuple[Proposal, dict[str, Any]]:
        """Refine the flow posterior ('imh' or 'is') and compute the reliability flags.

        Both methods target the exact rfx-marginalized posterior for Normal. For GLMMs, both
        use unbiased IS² estimates of the marginal likelihood, so both target the exact
        posterior: 'imh' as a pseudo-marginal chain, 'is' as importance weights. Each redraws
        the rfx from the matching conditional, so the delivered draws form a consistent joint
        sample.

        'imh' (default) runs Independence Metropolis-Hastings with the flow pool as
        proposals: asymptotically exact in the pool size, no weight-degeneracy failure
        mode.  Per-dataset acceptance, a suggested pool size and the bulk ESS per global
        parameter are reported; mean acceptance below ``IMH_ACCEPT_WARN`` or a minimum ESS
        below ``IMH_ESS_WARN`` is flagged.  The post-burn-in
        draws are trimmed to exactly ``n_samples``.  ``moves`` (``LocalMoves``) runs random-walk
        moves where its gate says; the ESS stays the IMH chains' (the gate's statistic).  Both
        methods report the PSIS k̂ of the pool's weights ('psis_k'), which the evidence check
        reuses.

        'is' applies self-normalized importance sampling with PSIS smoothing; datasets
        with k̂ > ``k_threshold`` fall back to uniform weights (the raw flow globals, with
        conditionally redrawn rfx) and are flagged.  The weighted sample is systematically
        resampled back to ``n_samples`` equal-weight draws (an exact pass-through for
        fallback datasets).

        The flags are emitted as warnings by ``_warn_safeguards`` once every chunk is done.
        """
        lf = int(batch['likelihood_family'].flatten()[0].item())
        if method == 'imh':
            return self._refine_imh(proposal, batch, lf=lf, n_samples=n_samples, moves=moves)

        sampler = exact_importance_sampler(
            batch, lf, corr_prior=True, pareto=True, k_threshold=k_threshold
        )
        B = proposal.samples_g.shape[0]
        proposal = sampler(proposal)
        psis_k = proposal.is_results['pareto_k'].detach().float().cpu().numpy().copy()
        fallback = proposal.is_results['fallback'].detach().cpu().numpy().copy()

        # systematic resampling back to equal weights; uniform weights map to identity
        idx = torch.searchsorted(
            torch.cumsum(proposal.is_results['weights'], dim=-1),
            (
                torch.rand(B, 1, device=proposal.samples_g.device) / n_samples
                + torch.arange(n_samples, device=proposal.samples_g.device).view(1, -1) / n_samples
            ),
            right=True,
        ).clamp(max=proposal.samples_g.shape[-2] - 1)
        proposal.subset(idx)
        proposal.is_results = {}
        return proposal, {
            'refine_method': 'isMarginal' if lf == 0 else 'isIS2',
            'psis_k': psis_k,
            'psis_k_threshold': k_threshold,
            'psis_fallback': fallback,
        }

    def _refine_imh(
        self,
        proposal: Proposal,
        batch: dict[str, torch.Tensor],
        *,
        lf: int,
        n_samples: int,
        moves: LocalMoves | None = None,
    ) -> tuple[Proposal, dict[str, Any]]:
        """IMH-refine the flow posterior; see ``_refine_and_check`` for the contract."""
        sampler = MetropolisSampler(
            batch, n_steps=proposal.n_samples // IMH_N_CHAINS, likelihood_family=lf, moves=moves
        )
        proposal, diag = sampler(proposal)
        imh = {k: v.detach().cpu().numpy() for k, v in proposal.is_results.items()}
        proposal.is_results = {}  # forwarded below
        B = proposal.samples_g.shape[0]
        # the pool was over-drawn by the burn-in; trim to exactly n_samples
        idx = (
            torch.arange(n_samples, device=proposal.samples_g.device)
            .unsqueeze(0)
            .expand(B, n_samples)
        )
        proposal.subset(idx)

        a_bar, ess_min = imh['imh_accept_rate'].astype(np.float32), imh['imh_ess_min']
        return proposal, {
            'refine_method': ('imhMarginal' if lf == 0 else 'imhPM') + ('+moves' if moves else ''),
            'accept_rate': a_bar,
            'accept_threshold': IMH_ACCEPT_WARN,
            'accept_flag': a_bar < IMH_ACCEPT_WARN,
            'suggested_n_samples': suggest_pool_size(diag['accept_rate']).cpu().numpy(),
            'ess': diag['ess'].numpy(),  # (B, D_g): the IMH chains', NaN = padding
            'ess_min': ess_min,
            'ess_threshold': IMH_ESS_WARN,
            'ess_flag': ess_min < IMH_ESS_WARN,
            'random_walk_ran': imh['imh_moved'],
            'random_walk_accept': diag['move_accept'].numpy(),
            'psis_k': imh['imh_pool_k'],
        }

    def _map_consistency(
        self,
        proposal: Proposal,
        stats: dict[str, torch.Tensor] | None,
        batch: dict[str, torch.Tensor],
        *,
        threshold: float,
    ) -> dict[str, Any]:
        """Cross-check posterior means against the analytical MAP anchor.

        See ``map_z_scores`` for the statistic.  Datasets whose max-z exceeds
        ``threshold`` are flagged (``_warn_safeguards`` recommends exact MCMC there).  A submodel
        without analytical statistics has no anchor: its z is NaN and never flagged, so the
        chunks of every submodel carry the same keys.
        """
        if stats is None:
            map_z = np.full(proposal.samples_g.shape[0], np.nan)
        else:
            map_z = map_z_scores(proposal, stats, batch)
        flag = map_z > threshold
        return {
            'map_z': map_z,
            'map_z_threshold': threshold,
            'map_z_flag': flag,
        }

    def _evidence(
        self,
        proposal: Proposal,
        batch: dict[str, torch.Tensor],
        *,
        k_threshold: float,
        pool_k: np.ndarray | None,
    ) -> dict[str, Any]:
        """log p(y) per dataset from the unrescaled posterior.

        A dataset is flagged where the PSIS k̂ of the t pass or of the flow pool's weights (pool_k,
        None without refinement) exceeds k_threshold: the t is fitted to draws that inherit the
        pool's gaps, which the t pass's own k̂ can miss.
        """
        lf = int(batch['likelihood_family'].flatten()[0].item())
        t_pass = t_evidence(batch, proposal, lf, proposal.n_samples)
        log_ev, psis_k, eff = (t_pass[k] for k in ('log_ev', 'k', 'eff'))
        k_max = psis_k if pool_k is None else np.maximum(psis_k, pool_k)
        return {
            'log_evidence': log_ev,
            'psis_k': psis_k,
            'pool_psis_k': pool_k,
            'psis_k_max': k_max,
            'efficiency': eff,
            'psis_k_threshold': k_threshold,
            'psis_flag': k_max > k_threshold,
        }

    def _rescale_proposal(self, proposal: Proposal, batch: dict[str, torch.Tensor]) -> None:
        if 'sd_y' not in batch or 'likelihood_family' not in batch:
            return
        lf = int(batch['likelihood_family'].flatten()[0].item())
        if has_sigma_eps(lf):
            proposal.rescale(batch['sd_y'].to(proposal.samples_g.device))

    def _preprocess_tabular(
        self,
        df: pd.DataFrame,
        *,
        formula: str | None,
        preprocessor: DataPreprocessor | str | Path | None,
        fit_preprocessor: bool,
        group_name: str | None,
        count_y: bool,
        dry_run: bool,
    ) -> tuple[dict[str, np.ndarray], DataPreprocessor] | PreprocessReport:
        """The preprocessed data and the preprocessor that made them, or its audit on a dry
        run."""
        spec = parse_formula(formula)
        raw_columns = list(df.columns)
        df = df.copy()
        df.columns = df.columns.str.lower()

        target = spec.target.lower() if spec.target is not None else 'y'
        if target != 'y':
            if target not in df.columns:
                raise KeyError(f'formula target column not found: {target}')
            df = df.rename(columns={target: 'y'})

        group_name = (group_name or spec.group_name or '').lower()
        terms = {*spec.fixed_terms, *spec.random_terms}
        if preprocessor is not None:
            prep = (
                DataPreprocessor.load(preprocessor)
                if isinstance(preprocessor, (str, Path))
                else preprocessor
            )
            if dry_run:
                return prep.audit(df)
            preprocessed = prep.transform(df)
        else:
            if formula is not None and group_name:
                # fit on the formula's columns only, so an unrelated column cannot drop a named
                # one through the correlation filter; a term may name a dummy, '{column}_{level}'.
                # Without a group name the preprocessor needs every column to detect the group
                named = {c for c in df.columns for t in terms if t == c or t.startswith(f'{c}_')}
                df = df[[c for c in df.columns if c in {'y', group_name} | named]]
            prep = DataPreprocessor(group_name=group_name, count_y=count_y)
            if dry_run:
                return prep.audit(df)
            if not fit_preprocessor:
                raise ValueError(
                    'tabular router input requires a fitted preprocessor or fit_preprocessor=True'
                )
            preprocessed = prep.fit_transform(df)
        # a dropped column would resolve to another one sharing its prefix, or to none
        dropped = sorted(terms & prep._dropped_cols)
        if dropped:
            raise ValueError(
                f'the preprocessor dropped formula column(s) {dropped} as nearly collinear with '
                f'another predictor (|r| > {prep.corr_threshold:g}) or near-constant: keep one '
                'column of each collinear pair in the formula'
            )
        # every output name (parameters, summaries, plots) derives from these columns
        columns = restore_column_case(preprocessed['columns'].tolist(), raw_columns)
        preprocessed['columns'] = np.array(columns, dtype=str)
        return attach_preprocessor_metadata(preprocessed, prep), prep

    def _build_model_datasets(
        self,
        preprocessed: Mapping[str, Any],
        *,
        formula: str | None,
        priors: Any,
        prior_scale: str,
        likelihood_family: int | str | None,
        q: int | None,
    ) -> tuple[list[dict[str, np.ndarray]], _Metadata, list[Note]]:
        """One model dataset per prior, the dataset's metadata and its notes."""
        required = ('X', 'y', 'groups', 'columns', 'd', 'n', 'ns', 'm', 'y_type')
        missing = [key for key in required if key not in preprocessed]
        if missing:
            raise KeyError(f'preprocessed data is missing keys: {missing}')

        y_type = str(np.asarray(preprocessed['y_type']).item())
        if y_type == 'multiclass':
            raise ValueError('multiclass targets are not supported by the router')
        likelihood = resolve_likelihood_family(likelihood_family, y_type)
        if likelihood == 2 and y_type != 'count':
            raise ValueError(
                f"the 'poisson' family needs a count response, but it was read as {y_type}"
            )
        notes: list[Note] = []
        if y_type == 'binary' and likelihood == 0:
            notes.append(
                (
                    UserWarning,
                    "the outcome is binary (0/1) but fitted with the 'normal' family; for a binary "
                    "outcome load MetaBeta.from_pretrained('bernoulli')",
                )
            )

        X_pre = np.asarray(preprocessed['X'], dtype=float)
        y = np.asarray(preprocessed['y'])
        groups = np.asarray(preprocessed['groups'])
        columns = tuple(str(c) for c in np.asarray(preprocessed['columns']).tolist())
        if groups.ndim != 1 or len(groups) != len(y):
            raise ValueError('preprocessed groups must be a 1D array aligned with y')
        if X_pre.ndim != 2 or X_pre.shape[0] != len(y):
            raise ValueError('preprocessed X must have shape (n, d) aligned with y')

        spec = parse_formula(formula)
        X_pre, columns, products = build_products(X_pre, columns, spec)
        # no formula: every column is a fixed effect; a formula without fixed terms
        # (y ~ 1 + (1 | g)) fits the intercept only, as in lme4
        fixed_indices = (
            list(range(len(columns)))
            if formula is None
            else resolve_fixed_indices(spec.fixed_terms, columns)
        )
        notes += self._inconsistent_columns(X_pre, columns, fixed_indices)
        random_terms = spec.random_terms
        if not random_terms:
            if q is None:
                random_terms = ('1',)
            else:
                random_terms = default_random_terms(q, columns)
        # the networks were trained with the random-effect design equal to the leading
        # fixed-effect columns, so a random intercept pairs with the fixed one and every
        # random slope is a fixed term
        if '1' in random_terms and not spec.intercept:
            added = '' if spec.random_terms else ', added because the formula has no random term,'
            raise ValueError(
                f'a random intercept{added} needs a fixed intercept: drop the 0 from the fixed '
                'terms or suppress the random intercept with (0 + ... | group)'
            )
        if spec.intercept and '1' not in random_terms:
            raise ValueError(
                'a fixed intercept needs a random intercept: write (1 + ... | group) or '
                'suppress the fixed intercept with 0 +'
            )
        # the model sees the random slopes first, in the random term's order; every output
        # is mapped back to the user's order (`fixed_names`) through `ffx_order`
        slope_indices = resolve_fixed_indices([t for t in random_terms if t != '1'], columns)
        missing = [columns[idx] for idx in slope_indices if idx not in fixed_indices]
        if missing:
            raise ValueError(
                f'random slope {", ".join(missing)} is not a fixed term: add it to the fixed terms'
            )
        other_indices = [idx for idx in fixed_indices if idx not in slope_indices]
        intercept = [-1] if spec.intercept else []  # -1 stands for the column of ones
        user_columns = intercept + fixed_indices
        model_columns = intercept + slope_indices + other_indices
        ffx_order = [model_columns.index(idx) for idx in user_columns]
        fixed_names = ['Intercept' if idx < 0 else columns[idx] for idx in user_columns]
        X_parts = [np.ones(len(y)) if idx < 0 else X_pre[:, idx] for idx in model_columns]
        X = np.column_stack(X_parts) if X_parts else np.empty((X_pre.shape[0], 0))

        Z = build_random_design(X_pre, columns, random_terms)
        random_names = self._random_names(random_terms, columns)
        levels = preprocessed.get('group_levels')  # the preprocessor's label of each group code

        # Build scale info for optional back-transformation to original X units
        # a product column has neither: ScaleInfo maps it from its record
        d_pre = X_pre.shape[1]
        x_means_meta = pad_vector(np.asarray(preprocessed.get('x_means', []), dtype=float), d_pre)
        x_stds_meta = pad_vector(
            np.asarray(preprocessed.get('x_stds', []), dtype=float), d_pre, 1.0
        )
        y_mean_meta = float(np.asarray(preprocessed.get('y_mean', 0.0)).item())
        y_std_meta = float(np.asarray(preprocessed.get('sd_y', 1.0)).item())

        si_means = [0.0 if idx < 0 else float(x_means_meta[idx]) for idx in user_columns]
        si_stds = [1.0 if idx < 0 else float(x_stds_meta[idx]) for idx in user_columns]
        scale_info = ScaleInfo(
            y_mean=y_mean_meta,
            y_std=y_std_meta,
            x_means=np.array(si_means),
            x_stds=np.array(si_stds),
            param_names=list(fixed_names),
            random_names=list(random_names),
            has_intercept=spec.intercept,
            products=products,
        )
        metadata = _Metadata(
            param_names={'ffx': list(fixed_names), 'sigma_rfx': list(random_names)},
            scale_info=scale_info,
            group_names=None if levels is None else [str(v) for v in levels],
            ffx_order=ffx_order,
        )

        actual_d = int(X.shape[-1])
        actual_q = int(Z.shape[-1])
        if actual_d < 1:
            raise ValueError('fixed-effect design must include at least one column')
        if actual_q < 1:
            raise ValueError('random-effect design must include at least one column')
        if len(random_names) != actual_q:
            raise ValueError('random-effect names must align with Z columns')

        sd_y = preprocessed_sd_y(preprocessed)
        # priors are given in the user's order, by name or by position; the model takes its own
        to_model = [user_columns.index(idx) for idx in model_columns]
        prior_kwargs = dict(
            fixed_names=fixed_names,
            random_names=random_names,
            likelihood_family=likelihood,
            y=y if spec.intercept else None,
            correlated=spec.correlated,
        )
        resolved = (
            resolve_original_priors(priors, scale_info, **prior_kwargs)
            if prior_scale == 'original'
            else resolve_priors(priors, **prior_kwargs)
        )
        prior_variants = [
            (name, values | {key: values[key][to_model] for key in ('nu_ffx', 'tau_ffx')})
            for name, values in resolved
        ]

        groups = groups.astype(np.int64, copy=False)
        if np.any(groups < 0):
            raise ValueError('group indices must be non-negative')
        unique_groups = np.unique(groups)
        if not np.array_equal(unique_groups, np.arange(len(unique_groups))):
            raise ValueError('group indices must be contiguous integers starting at 0')
        ns = np.asarray(preprocessed['ns'], dtype=np.int64)
        m = int(np.asarray(preprocessed['m']).item())
        n = int(np.asarray(preprocessed['n']).item())

        base = {
            'X': X.astype(np.float64),
            'Z': Z.astype(np.float64),
            'y': y.astype(np.float64),
            'groups': groups,
            'd': np.array(actual_d),
            'q': np.array(actual_q),
            'n': np.array(n),
            'm': np.array(m),
            'ns': ns,
            'sd_y': np.array(sd_y),
            'ffx': np.zeros(actual_d, dtype=np.float64),
            'sigma_rfx': np.ones(actual_q, dtype=np.float64),
            'corr_rfx': np.eye(actual_q, dtype=np.float64),
            'rfx': np.zeros((m, actual_q), dtype=np.float64),
        }
        if has_sigma_eps(likelihood):
            base['sigma_eps'] = np.array(1.0)

        datasets = []
        for prior_index, (prior_name, prior_values) in enumerate(prior_variants):
            dataset = {**base, **prior_values}
            dataset['_router_prior_index'] = np.array(prior_index, dtype=np.int64)
            if prior_name is not None:
                dataset['_router_prior_name'] = np.array(prior_name)
            datasets.append(dataset)
        return datasets, metadata, notes

    def _collate_for_selected_submodel(
        self, datasets: list[dict[str, np.ndarray]]
    ) -> dict[str, torch.Tensor]:
        """The batch of one dataset's priors, padded to the submodel they route to (the same
        for every prior, as routing reads the dimensions only)."""
        tentative = collate_grouped(datasets[:1])
        routes, _ = self._route_batch(tentative)
        selected = self._submodel_by_id[routes[0]]
        max_d = route_value(selected, 'max_d')
        max_q = route_value(selected, 'max_q')
        if max_d is None or max_q is None:
            raise ValueError(f'selected submodel {routes[0]} is missing max_d/max_q')

        padded = [
            pad_model_dataset(dataset, max_d=int(max_d), max_q=int(max_q)) for dataset in datasets
        ]
        batch = collate_grouped(padded)
        self._attach_router_metadata(batch, padded)
        return batch

    @staticmethod
    def _inconsistent_columns(
        X_pre: np.ndarray,
        columns: tuple[str, ...],
        fixed_indices: list[int],
    ) -> list[Note]:
        """Notes on near-constant or highly correlated fixed-effect columns."""
        if not fixed_indices or X_pre.shape[0] < 2:
            return []
        X_active = X_pre[:, fixed_indices]

        stds = X_active.std(axis=0)
        near_constant = [columns[idx] for idx, s in zip(fixed_indices, stds) if s < 0.01]
        if near_constant:
            return [
                (
                    RuntimeWarning,
                    f'near-constant predictor columns in design (std < 0.01): {near_constant}. '
                    'Verify DataPreprocessor was fitted before routing.',
                )
            ]

        if X_active.shape[1] >= 2 and len(near_constant) == 0:
            corr = np.corrcoef(X_active.T)
            high_corr = [
                (columns[fixed_indices[i]], columns[fixed_indices[j]], float(corr[i, j]))
                for i in range(corr.shape[0])
                for j in range(i + 1, corr.shape[0])
                if abs(corr[i, j]) > 0.95
            ]
            if high_corr:
                pairs_str = ', '.join(f'{a}/{b} ({c:.2f})' for a, b, c in high_corr)
                return [
                    (
                        RuntimeWarning,
                        f'highly correlated predictor columns in design (|r| > 0.95): {pairs_str}. '
                        'Consider dropping one from the formula or re-fitting DataPreprocessor.',
                    )
                ]
        return []

    @staticmethod
    def _random_names(random_terms: tuple[str, ...], columns: tuple[str, ...]) -> list[str]:
        names = []
        for term in random_terms:
            if term == '1':
                names.append('Intercept')
            else:
                names.extend(columns[idx] for idx in resolve_fixed_indices([term], columns))
        return names

    @staticmethod
    def _attach_router_metadata(
        batch: dict[str, Any],
        datasets: list[dict[str, np.ndarray]],
    ) -> None:
        batch['_router_prior_index'] = torch.as_tensor(
            [int(np.asarray(dataset['_router_prior_index']).item()) for dataset in datasets],
            dtype=torch.int64,
        )
        batch['_router_prior_name'] = [
            str(np.asarray(dataset['_router_prior_name']).item())
            if '_router_prior_name' in dataset
            else None
            for dataset in datasets
        ]

    def _route_batch(
        self, batch: Mapping[str, torch.Tensor]
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Each row's submodel and its validation entry, which records where the row lies outside
        what that submodel was trained on: its size ('size_outside') and its prior
        ('prior_outside'), '' where inside."""
        self._validate_routing_inputs(batch)
        routes = []
        validation = []
        batch_size = int(batch['X'].shape[0])
        for i in range(batch_size):
            dims = self._dataset_dimensions(batch, i)
            # a batch of one dataset names no row; sample labels its datasets itself
            which = 'the dataset' if batch_size == 1 else f'dataset {i}'
            selected, failures, excess = self._select_submodel(dims, which)
            submodel_id = str(selected['id'])
            routes.append(submodel_id)
            report = {
                'index': i,
                'submodel_id': submodel_id,
                'dimensions': dims,
                'online_stats': 'stats' not in batch,
                'failures_by_submodel': failures,
                'size_outside': '; '.join(excess),
            }
            if '_router_prior_index' in batch:
                report['prior_index'] = int(batch['_router_prior_index'][i].item())
            if '_router_prior_name' in batch:
                report['prior_name'] = batch['_router_prior_name'][i]
            validation.append(report)
        # the hyperparameters outside the range the chosen submodel's family was trained on
        families = np.array(
            [int(route_value(self._submodel_by_id[r], 'likelihood_family')) for r in routes]
        )
        for family in map(int, np.unique(families)):
            rows = np.flatnonzero(families == family)
            keys = (*TRAINED_RANGE[family], 'mask_d', 'mask_q')
            hyper = {k: batch[k][rows].cpu().numpy() for k in keys if k in batch}
            for row, outside in zip(rows, outside_trained_range(hyper, family)):
                validation[row]['prior_outside'] = str(outside)
        return routes, validation

    def _select_submodel(
        self, dims: Mapping[str, int | None], which: str
    ) -> tuple[Mapping[str, Any], dict[str, list[str]], list[str]]:
        """The smallest submodel that fits a dataset of dimensions ``dims``, else the smallest
        that fits it but for its size; the failures of the submodels passed over; and the chosen
        one's excess (where the dataset is larger than its training data).  ``which`` names the
        dataset in the error raised when no submodel fits."""
        checked: dict[str, tuple[list[str], list[str]]] = {}
        for entry in self.submodels:
            hard, excess = self._compatibility_failures(dims, entry)
            if not hard and not excess:
                return entry, {k: h + e for k, (h, e) in checked.items()}, []
            checked[str(entry['id'])] = hard, excess
        # no submodel was trained on data this large: the smallest one that fits the dataset
        # otherwise takes it, and sample flags it ('size_flag')
        for entry in self.submodels:
            chosen = str(entry['id'])
            hard, excess = checked[chosen]
            if not hard:
                passed = {k: h + e for k, (h, e) in checked.items() if k != chosen}
                return entry, passed, excess
        misfit = self._misfit(dims, {k: hard for k, (hard, _) in checked.items()})
        raise ValueError(f"{which} is outside the checkpoint's limits: {misfit}")

    def _misfit(
        self, dims: Mapping[str, int | None], hard_by_submodel: dict[str, list[str]]
    ) -> str:
        """Why a dataset fits no submodel: a family the checkpoint does not fit and the dimensions
        outside the range its submodels cover together, else the hard failures of the submodel
        closest to fitting."""
        misfits = []
        family = dims['likelihood_family']
        fitted = {
            int(f) for e in self.submodels if (f := route_value(e, 'likelihood_family')) is not None
        }
        if family is not None and fitted and family not in fitted:
            name = LIKELIHOOD_FAMILIES[family]
            supported = ', '.join(repr(LIKELIHOOD_FAMILIES[f]) for f in sorted(fitted))
            misfits.append(
                f"family '{name}' (supported: {supported}); load MetaBeta.from_pretrained('{name}')"
            )
        # beyond a soft maximum (groups, rows per group, rows) a dataset is fitted and flagged
        for label, low_key, high_key, min_key, max_key, hard_max in ROUTING_LIMITS:
            low, high = dims[low_key], dims[high_key]
            lows = [
                int(v)
                for e in self.submodels
                if min_key and (v := route_value(e, min_key)) is not None
            ]
            highs = [int(v) for e in self.submodels if (v := route_value(e, max_key)) is not None]
            lo, hi = min(lows, default=None), max(highs, default=None)
            if (lo is not None and low < lo) or (hard_max and hi is not None and high > hi):
                value = low if low == high else f'{low} to {high}'
                supported = f'up to {hi}' if lo is None else f'{lo} to {hi}'
                misfits.append(f'{value} {label} (supported: {supported})')
        return '; '.join(misfits or min(hard_by_submodel.values(), key=len))

    @staticmethod
    def _compatibility_failures(
        dims: Mapping[str, int | None], entry: Mapping[str, Any]
    ) -> tuple[list[str], list[str]]:
        """Where a dataset of dimensions ``dims`` does not fit submodel ``entry``: the hard
        failures, which rule the submodel out, and the excess over its training data (more
        groups, rows per group or rows), which it is fitted with and flagged for."""
        routing = entry.get('routing', {})
        failures, excess = [], []
        for _, low_key, high_key, min_key, max_key, hard_max in ROUTING_LIMITS:
            bound = route_value(entry, min_key) if min_key else None
            if bound is not None and dims[low_key] < int(bound):
                failures.append(f'{low_key}={dims[low_key]} < {min_key}={bound}')
            bound = route_value(entry, max_key)
            if bound is not None and dims[high_key] > int(bound):
                found = f'{high_key}={dims[high_key]} > {max_key}={bound}'
                (failures if hard_max else excess).append(found)

        min_bg_df = routing.get('min_bg_df')
        if min_bg_df is not None:
            min_groups = max(dims['d'], dims['q'] * (dims['q'] + 1) // 2) + int(min_bg_df)
            if dims['m'] < min_groups:
                failures.append(f'm={dims["m"]} < min groups required by min_bg_df={min_groups}')

        min_within_df = routing.get('min_within_df')
        if min_within_df is not None:
            min_group_n = dims['q'] + int(min_within_df)
            if dims['min_n_i'] < min_group_n:
                failures.append(f'min_n_i={dims["min_n_i"]} < q + min_within_df={min_group_n}')

        likelihood_family = routing.get('likelihood_family')
        if likelihood_family is not None and dims['likelihood_family'] is not None:
            if dims['likelihood_family'] != int(likelihood_family):
                failures.append(
                    f'likelihood_family={dims["likelihood_family"]} != {likelihood_family}'
                )

        for key in ('max_d', 'max_q'):
            if route_value(entry, key) is None:
                failures.append(f'missing hard {key} routing metadata')

        return failures, excess

    def _dataset_dimensions(
        self, batch: Mapping[str, torch.Tensor], i: int
    ) -> dict[str, int | None]:
        mask_m = batch['mask_m'][i].bool()
        ns = batch['ns'][i]
        active_ns = ns[mask_m]
        likelihood_family = None
        if 'likelihood_family' in batch:
            family = batch['likelihood_family'][i]
            likelihood_family = int(family.item() if torch.is_tensor(family) else family)
        return {
            'd': int(batch['mask_d'][i].sum().item()),
            'q': int(batch['mask_q'][i].sum().item()),
            'm': int(batch['m'][i].item()),
            'n': int(batch['n'][i].item()),
            'min_n_i': int(active_ns.min().item()) if active_ns.numel() else 0,
            'max_n_i': int(active_ns.max().item()) if active_ns.numel() else 0,
            'likelihood_family': likelihood_family,
        }

    def _validate_batch_format(self, batch: Mapping[str, Any]) -> list[Note]:
        """Raise on a batch the models cannot read; return the notes on one they can read, a
        Normal response that looks unstandardized."""
        missing = [key for key in REQUIRED_BATCH_KEYS if key not in batch]
        if missing:
            raise KeyError(f'batch is missing dataloader keys: {missing}')

        if batch['X'].dim() != 4:
            raise ValueError('X must have shape (B, m, n_i, d)')
        if batch['Z'].dim() != 4:
            raise ValueError('Z must have shape (B, m, n_i, q)')
        if batch['y'].dim() != 3:
            raise ValueError('y must have shape (B, m, n_i)')
        if batch['mask_n'].shape != batch['y'].shape:
            raise ValueError('mask_n must match y shape')

        if batch['mask_d'].shape[-1] != batch['X'].shape[-1]:
            raise ValueError(
                f'mask_d width {batch["mask_d"].shape[-1]} must match X feature dim {batch["X"].shape[-1]}'
            )
        if batch['mask_q'].shape[-1] != batch['Z'].shape[-1]:
            raise ValueError(
                f'mask_q width {batch["mask_q"].shape[-1]} must match Z feature dim {batch["Z"].shape[-1]}'
            )
        active_m = batch['mask_m'].sum(dim=-1)
        if not torch.equal(active_m.to(batch['m'].dtype), batch['m']):
            raise ValueError('mask_m active count must equal m for each batch row')

        finite_keys = ('X', 'Z', 'y', 'nu_ffx', 'tau_ffx', 'tau_rfx', 'eta_rfx')
        for key in finite_keys:
            if not torch.isfinite(batch[key]).all():
                raise ValueError(f'batch contains non-finite values in {key}')

        ns_sum = (batch['ns'] * batch['mask_m'].to(batch['ns'].dtype)).sum(dim=-1)
        if not torch.equal(ns_sum, batch['n']):
            raise ValueError('n must equal ns.sum() over active groups')

        for i in range(batch['ns'].shape[0]):
            mask_m_i = batch['mask_m'][i].bool()
            ns_i = batch['ns'][i]
            if mask_m_i.any() and (ns_i[mask_m_i] <= 0).any():
                raise ValueError(f'active groups must have ns > 0 (dataset {i})')
            if (~mask_m_i).any() and (ns_i[~mask_m_i] != 0).any():
                raise ValueError(f'inactive groups must have ns == 0 (dataset {i})')

        if 'mask_mq' in batch:
            expected_mq = batch['mask_m'].unsqueeze(-1) & batch['mask_q'].unsqueeze(-2)
            if not torch.equal(batch['mask_mq'].bool(), expected_mq):
                raise ValueError('mask_mq must equal mask_m[..., None] & mask_q[:, None, :]')

        if 'stats' in batch and isinstance(batch['stats'], dict):
            stats = batch['stats']
            d_batch = batch['X'].shape[-1]
            q_batch = batch['Z'].shape[-1]
            if 'beta_est' in stats and stats['beta_est'].shape[-1] != d_batch:
                raise ValueError(
                    f'stats.beta_est last dim {stats["beta_est"].shape[-1]} must match '
                    f'X feature dim {d_batch}'
                )
            if 'sigma_rfx_est' in stats and stats['sigma_rfx_est'].shape[-1] != q_batch:
                raise ValueError(
                    f'stats.sigma_rfx_est last dim {stats["sigma_rfx_est"].shape[-1]} must match '
                    f'Z feature dim {q_batch}'
                )
            for key, val in stats.items():
                if torch.is_tensor(val) and not torch.isfinite(val).all():
                    raise ValueError(f'stats.{key} contains non-finite values')

        if 'likelihood_family' in batch:
            lf = int(batch['likelihood_family'].flatten()[0].item())
            if lf == 0 and 'sd_y' in batch:
                mask_n = batch['mask_n']
                if mask_n.any():
                    active_y = batch['y'][mask_n].float()
                    y_mean = active_y.mean().item()
                    y_std = active_y.std().item() if active_y.numel() > 1 else 1.0
                    if abs(y_mean) > 0.5 or abs(y_std - 1.0) > 0.5:
                        return [
                            (
                                RuntimeWarning,
                                f'continuous target y appears unstandardized '
                                f'(mean={y_mean:.2f}, std={y_std:.2f}); '
                                'verify DataPreprocessor was applied before routing',
                            )
                        ]
        return []

    def _validate_routing_inputs(self, batch: Mapping[str, Any]) -> None:
        missing = [
            key
            for key in ('X', 'Z', 'ns', 'm', 'n', 'mask_d', 'mask_q', 'mask_m')
            if key not in batch
        ]
        if missing:
            raise KeyError(f'batch is missing routing keys: {missing}')

    def _validate_batch_matches_model(
        self, batch: Mapping[str, torch.Tensor], model: Approximator
    ) -> None:
        d_file = int(batch['X'].shape[-1])
        q_file = int(batch['Z'].shape[-1])
        if d_file != model.d_ffx or q_file != model.d_rfx:
            raise ValueError(
                'batch padding does not match selected submodel: '
                f'batch has d={d_file}, q={q_file}; '
                f'{model.cfg.d_ffx=}, {model.cfg.d_rfx=}'
            )

    def plot_ppd(
        self,
        result: RouterResult,
        prior_ids: Sequence[int | str] | None = None,
        *,
        seed: int | None = None,
    ) -> 'Figure':
        """Plot the observed outcomes over their posterior predictive, in the data's units.

        Each prior of ``result``, or each of ``prior_ids``, gets one cell with 64 replications,
        one per posterior draw.  Binary outcomes show the share of each value, counts up to 30
        the proportion of each count, and all others their density.  ``seed`` works as in
        ``sample``.
        """
        from metabeta.plotting import plot_ppd

        labels = _prior_labels(result.validation)
        rows = (
            range(len(labels)) if prior_ids is None else [_prior_row(result, p) for p in prior_ids]
        )
        replications = []
        for y_rep in _replicate(result, rows, seed):  # (n, S)
            S = y_rep.shape[1]
            draws = np.linspace(0, S - 1, min(PPD_REPLICATIONS, S), dtype=int)
            replications.append(y_rep[:, draws].T)
        outcomes = [_observed_y(result, row).cpu().numpy() for row in rows]
        titles = [labels[row] if len(labels) > 1 else '' for row in rows]
        return plot_ppd(outcomes, replications, titles)

    def plot_agreement(
        self, result: RouterResult, reference: RouterResult, prior_id: int | str = 0
    ) -> 'Figure':
        """Plot how closely the posterior of ``result`` follows that of ``reference``, e.g. its
        refit with ``nuts``.

        Each global parameter gets the cumulative distributions of both, in SDs of the
        reference.  The box holds the distance between them: the Wasserstein-1 distance (the
        shaded area) and the probability integral transform (PIT) distance, 0 for equal
        posteriors.  ``prior_id`` picks the row in both results.
        """
        from metabeta.plotting import plot_agreement

        draws = self._draws_in_data_units(result, prior_id)
        reference_draws = self._draws_in_data_units(reference, prior_id)
        if set(draws) != set(reference_draws):
            raise ValueError(
                'plot_agreement compares results with the same parameters; only result has '
                f'{[name for name in draws if name not in reference_draws]} and only reference '
                f'{[name for name in reference_draws if name not in draws]}'
            )
        return plot_agreement(draws, reference_draws[list(draws)])

    def plot_parameters(
        self,
        result: RouterResult,
        prior_id: int | str = 0,
        with_prior: bool = True,
        pairs: bool = False,
    ) -> 'Figure':
        """Plot the posterior density of each global parameter over its prior, which
        ``with_prior=False`` leaves out.

        ``pairs=True`` plots each pair of parameters instead: the 50% and 95% regions of the
        posterior below the diagonal, its draws above.  Both show the draws of
        ``posterior_draws``, in the data's units.
        """
        from metabeta.plotting import plot_parameters

        draws = self._draws_in_data_units(result, prior_id)
        prior = self._prior_draws(result, _prior_row(result, prior_id)) if with_prior else None
        return plot_parameters(draws, prior, pairs=pairs)

    def _draws_in_data_units(self, result: RouterResult, prior_id: int | str) -> pd.DataFrame:
        """``posterior_draws`` for a plot, which cannot show the padding of a collated batch."""
        if result.scale_info is None:
            raise ValueError('the plot needs a result of a DataFrame call or preprocessed data')
        return self.posterior_draws(result, prior_id=prior_id)

    def _prior_draws(self, result: RouterResult, row: int) -> pd.DataFrame:
        """Draws from a row's priors with the columns of ``posterior_draws``, which maps them to
        the data's units as it does the posterior's.  The seed is fixed, so that a figure of
        ``result`` is reproducible."""
        prior_params = {key: value[row : row + 1] for key, value in result.prior_params.items()}
        with _seeded(0):
            proposal = _sample_prior(result, prior_params)
        return self.posterior_draws(replace(result, proposal=proposal, prior_params=prior_params))

    def posterior_summary(
        self,
        result: RouterResult,
        *,
        ci: float = 0.95,
        prior_id: int | str = 0,
        x_scale: str = 'original',
    ) -> str:
        """Return a formatted posterior summary table for a sampled RouterResult.

        ``prior_id`` picks the row: the name a prior had in ``sample(priors={name: ...})``,
        or its index.  The last line lists the safeguards, then the fit metric
        (R²/AUC/Deviance), then LOO-NLL and its share of k̂ > 0.7 when ``sample()`` was called
        with ``loo=True``.  For per-group random effects use ``rfx_summary()``.
        """
        if result.proposal is None:
            raise ValueError('RouterResult has no proposal; call sample() first')
        batch_index = _prior_row(result, prior_id)
        d = result.diagnostics or {}
        dims = (
            result.validation[batch_index]['dimensions']
            if result.validation and batch_index < len(result.validation)
            else {}
        )

        def at(values: Any, default: Any = None) -> Any:
            """This row's entry of a per-dataset array, as a Python scalar."""
            return values[batch_index].item() if values is not None else default

        fit_vals = d.get('fit_vals')
        fit = at(fit_vals, d.get('fit'))
        loo_nll = at(d.get('loo_nll_vals'), d.get('loo_nll'))
        loo_k_share = at(d.get('loo_k_share_vals'), d.get('loo_k_share'))
        fit_label = d.get('fit_label', 'fit')
        if fit_vals is not None and fit_label.startswith('Mean '):
            fit_label = fit_label[5:]
        sg = result.safeguards or {}
        psis_k = at(sg.get('psis_k'))
        map_z = at(sg.get('map_z'))
        accept = at(sg.get('accept_rate'))
        ess_min = at(sg.get('ess_min'))
        random_walk = at(sg.get('random_walk_ran'), False)
        nuts = (
            (
                at(sg['rhat_max']),
                at(sg['ess_bulk_min']),
                at(sg['ess_tail_min']),
                at(sg['divergences']),
            )
            if sg.get('refine_method') == 'nuts'
            else None
        )
        return posterior_table(
            result.proposal,
            result.param_names,
            formula=result.formula,
            priors_str=result.priors_str,
            prior_params=result.prior_params,
            fit=fit,
            fit_label=fit_label,
            loo_nll=loo_nll,
            loo_k_share=loo_k_share,
            accept_rate=accept,
            ess_min=ess_min,
            random_walk=random_walk,
            nuts=nuts,
            psis_k=psis_k,
            psis_k_threshold=sg.get('psis_k_threshold', PSIS_K_THRESHOLD),
            map_z=map_z,
            map_z_threshold=sg.get('map_z_threshold', MAP_Z_THRESHOLD),
            ci=ci,
            batch_index=batch_index,
            scale_info=result.scale_info,
            x_scale=x_scale,
            n=dims.get('n'),
            m=dims.get('m'),
        )

    def posterior_draws(
        self,
        result: RouterResult,
        *,
        prior_id: int | str = 0,
        x_scale: str = 'original',
    ) -> pd.DataFrame:
        """Return one dataset's posterior draws of the global parameters, one column each.

        The columns carry the summary's names, order and scale: the fixed effects, ``σ_<term>``
        per random effect, ``σ_Residual`` for the Gaussian family and ``Corr(<a>, <b>)`` per
        pair of correlated random effects.  Their means match ``posterior_summary`` with the same
        arguments.
        """
        if result.proposal is None:
            raise ValueError('RouterResult has no proposal; call sample() first')
        proposal, bi = result.proposal, _prior_row(result, prior_id)
        x_scale = _resolve_x_scale(x_scale, result.scale_info)
        ffx, srfx, corr = _global_draws(
            proposal, bi, result.scale_info, x_scale, result.prior_params
        )
        names = result.param_names or {}
        ffx_names = names.get('ffx') or [f'ffx_{i}' for i in range(ffx.shape[-1])]
        srfx_names = names.get('sigma_rfx') or [f'rfx_{i}' for i in range(srfx.shape[-1])]
        q = len(srfx_names)
        columns = {name: ffx[:, j] for j, name in enumerate(ffx_names)}
        columns |= {f'σ_{name}': srfx[:, j] for j, name in enumerate(srfx_names)}
        if proposal.has_sigma_eps:
            columns['σ_Residual'] = proposal.sigma_eps[bi].float()
        if corr is not None:
            columns |= {
                f'Corr({srfx_names[j]}, {srfx_names[k]})': corr[:, j, k]
                for j in range(q)
                for k in range(j + 1, q)
            }
        return pd.DataFrame({name: draws.cpu().numpy() for name, draws in columns.items()})

    def group_draws(
        self,
        result: RouterResult,
        *,
        prior_id: int | str = 0,
        x_scale: str = 'original',
    ) -> pd.DataFrame:
        """Return each group's coefficient draws for the terms with random effects: the fixed
        effect plus the group's deviation, like ``coef`` in lme4.

        One row per draw and one column per (group, term), on the scale of ``rfx_summary``.
        """
        if result.proposal is None:
            raise ValueError('RouterResult has no proposal; call sample() first')
        bi = _prior_row(result, prior_id)
        x_scale = _resolve_x_scale(x_scale, result.scale_info)
        ffx, _, _ = _global_draws(  # (S, d)
            result.proposal, bi, result.scale_info, x_scale, result.prior_params
        )
        rfx = result.proposal.rfx[bi].float()  # (m, S, q)
        if x_scale == 'original':
            rfx = result.scale_info.rfx_to_original(rfx)
        names = result.param_names or {}
        terms = names['sigma_rfx']  # each has a fixed effect: prepare_data refuses others
        groups = result.group_names or [str(i) for i in range(rfx.shape[0])]
        fixed = ffx[:, [names['ffx'].index(term) for term in terms]]  # (S, q)
        coef = fixed + rfx[: len(groups), :, : len(terms)]  # (m, S, q)
        columns = pd.MultiIndex.from_product([groups, terms], names=['group', 'term'])
        return pd.DataFrame(coef.permute(1, 0, 2).flatten(1).cpu().numpy(), columns=columns)

    def posterior_predictive(
        self,
        result: RouterResult,
        *,
        prior_id: int | str = 0,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the observed responses (n,) and one replicate per posterior draw (n, S).

        Both are in the data's units, with the rows grouped as the model sees them rather than
        in the data's order.  ``seed`` works as in ``sample``.
        """
        bi = _prior_row(result, prior_id)
        (y_rep,) = _replicate(result, [bi], seed)
        return _observed_y(result, bi).cpu().numpy(), y_rep

    def predict(
        self,
        result: RouterResult,
        data: pd.DataFrame | None = None,
        *,
        kind: str = 'response',
        random: bool = True,
        prior_id: int | str = 0,
        seed: int | None = None,
    ) -> pd.DataFrame:
        """Return (S, n) posterior draws for the rows of ``data``, the fitted data by default.

        ``kind`` picks what a draw holds: ``'linear'`` the linear predictor, ``'mean'`` the
        expected response (the inverse link of the linear predictor) and ``'response'`` a
        replicate from the family, all in the data's units.  One column per row, in the order
        of ``data`` and named by its index; rows the preprocessor drops (e.g. a missing group
        label) are left out.

        New rows go through the fit's preprocessor and product centering, so imputation,
        winsorizing, log1p and standardization take the fitted statistics, and a categorical
        level the fit did not see raises.  ``random=False`` leaves every group's effects out;
        otherwise a group the fit did not see draws its effects from N(0, Σ), once per posterior
        draw.  New data need a result of a DataFrame call, and ``data=None`` works for every
        result of ``sample``.  ``seed`` works as in ``sample``.
        """
        if kind not in PREDICTION_KINDS:
            raise ValueError(f'kind must be one of {PREDICTION_KINDS}, got {kind!r}')
        bi = _prior_row(result, prior_id)
        rows = _fitted_rows(result, bi) if data is None else _new_rows(result, data, response=False)
        with _seeded(seed):
            values = _linear_predictor(result, rows, bi, random=random)
            if kind != 'linear':
                family = _family_dist(result, values, bi)
                values = family.mean if kind == 'mean' else family.sample()
        return _by_row(_to_data_units(result, values), rows.labels)

    def log_lik(
        self,
        result: RouterResult,
        data: pd.DataFrame | None = None,
        *,
        random: bool = True,
        prior_id: int | str = 0,
        seed: int | None = None,
    ) -> pd.DataFrame:
        """Return the (S, n) pointwise log-likelihood of the rows of ``data``, the fitted data by
        default, given each draw's group effects.

        A value is the family's log density at the response in the data's units, as the
        evidence of ``sample(evidence=True)`` is, so the Gaussian's includes -log s_y for the
        response's SD s_y.  Every row needs the response.  Rows, new data, ``random`` and
        ``seed`` work as in ``predict``: a group the fit did not see draws its effects from
        N(0, Σ), once per posterior draw, so its log-likelihood varies with ``seed``.
        """
        bi = _prior_row(result, prior_id)
        rows = _fitted_rows(result, bi) if data is None else _new_rows(result, data, response=True)
        with _seeded(seed):
            eta = _linear_predictor(result, rows, bi, random=random)
        log_lik = _family_dist(result, eta, bi).log_prob(rows.y.to(eta.device))  # (S, n)
        if result.scale_info is not None:  # the Gaussian's density per unit of the response
            log_lik = log_lik - math.log(result.scale_info.y_std)
        return _by_row(log_lik, rows.labels)

    def bayes_factor(self, result: RouterResult, reference: RouterResult) -> pd.DataFrame:
        """Return the Bayes factor (BF) of ``result``'s model over ``reference``'s, per prior.

        Both results come from ``sample(evidence=True)`` on the same data; a result with one
        row pairs with every row of the other.  ``strength`` grades the BF either way after
        Kass and Raftery (1995), and ``PSIS k̂`` is the worse of the two evidence estimates'
        diagnostics.
        """
        if result.evidence is None or reference.evidence is None:
            raise ValueError('bayes_factor needs results of sample(evidence=True)')
        y, y_ref = _observed_y(result, 0), _observed_y(reference, 0)
        if y.shape != y_ref.shape or not torch.allclose(y.sort().values, y_ref.sort().values):
            raise ValueError(
                'a Bayes factor compares models of the same data; these results differ'
            )
        log_ev, log_ev_ref = result.evidence['log_evidence'], reference.evidence['log_evidence']
        log_bf = log_ev - log_ev_ref  # a one-row result broadcasts
        rows = result if len(log_ev) >= len(log_ev_ref) else reference
        return pd.DataFrame(
            {
                'log BF': log_bf,
                'BF': np.exp(log_bf),
                'strength': [_bf_strength(b) for b in log_bf],
                'PSIS k̂': np.maximum(result.evidence['psis_k'], reference.evidence['psis_k']),
            },
            index=pd.Index(_prior_labels(rows.validation), name='prior'),
        )

    def rfx_summary(
        self,
        result: RouterResult,
        *,
        ci: float = 0.95,
        prior_id: int | str = 0,
        x_scale: str = 'original',
    ) -> str:
        """Return a formatted per-group random effects summary for a sampled RouterResult.

        Produces one table per random-effect component (intercept, slope, ...), each under
        its own header, rather than a single wide table with repeated column groups.
        ``x_scale`` has the meaning it has in ``posterior_summary``: on the original scale a
        slope is per unit of its predictor and the intercept is the group's deviation at x = 0.
        """
        if result.proposal is None:
            raise ValueError('RouterResult has no proposal; call sample() first')
        batch_index = _prior_row(result, prior_id)
        fmt = 'github'
        alpha = (1 - ci) / 2
        lo_pct = f'{alpha * 100:g}%'
        hi_pct = f'{(1 - alpha) * 100:g}%'

        names = result.param_names or {}
        x_scale = _resolve_x_scale(x_scale, result.scale_info)
        _, sigma_rfx, _ = _global_draws(
            result.proposal, batch_index, result.scale_info, x_scale, result.prior_params
        )
        rfx = result.proposal.rfx[batch_index].float()  # (m, S, q)
        if x_scale == 'original':
            rfx = result.scale_info.rfx_to_original(rfx)
        m, _, q_model = rfx.shape
        srfx_names = names.get('sigma_rfx') or [f'rfx_{i}' for i in range(q_model)]
        n_rfx = len(srfx_names)
        g_names = result.group_names or [str(i) for i in range(m)]

        # per-group observation counts from the stored ns array
        ns_row: list[int] | None = None
        if result.ns is not None:
            ns_batch = result.ns[batch_index]  # (max_m,)
            ns_row = [int(ns_batch[gi]) for gi in range(m)]

        # posterior mean σ_rfx per component, used for z-scores
        sigma_rfx_mean = sigma_rfx.mean(dim=0)  # (q,)

        # posterior means per group per component - used for SD ratio
        rfx_means = rfx.mean(dim=1)  # (m, q)

        headers = ['Group']
        if ns_row is not None:
            headers += ['n']
        headers += ['Mean', 'SD', lo_pct, '50.0%', hi_pct, 'z']
        floatfmt: list[str] = (
            ['', 'g', '.3f', '.3f', '.3f', '.3f', '.3f', '.2f']
            if ns_row is not None
            else ['', '.3f', '.3f', '.3f', '.3f', '.3f', '.2f']
        )

        parts = ['Random Effects:']

        for qi, name in enumerate(srfx_names):
            rows = []
            for gi in range(m):
                col = rfx[gi, :, qi]
                mean_val = col.mean().item()
                z = (
                    mean_val / sigma_rfx_mean[qi].item()
                    if sigma_rfx_mean[qi].item() != 0
                    else float('nan')
                )
                row: list[Any] = [g_names[gi] if gi < len(g_names) else str(gi)]
                if ns_row is not None:
                    row.append(ns_row[gi])
                row += [
                    mean_val,
                    col.std().item(),
                    col.quantile(alpha).item(),
                    col.quantile(0.5).item(),
                    col.quantile(1 - alpha).item(),
                    z,
                ]
                rows.append(row)

            emp_sd = rfx_means[:, qi].std().item()
            est_sd = sigma_rfx_mean[qi].item()
            ratio = emp_sd / est_sd if est_sd > 0 else float('nan')

            parts += [
                '',
                f'{name}:',
                tabulate(rows, headers=headers, floatfmt=floatfmt, tablefmt=fmt),
                f'SD ratio = {ratio:.2f}',
            ]

        return '\n'.join(parts)


def _prior_rows(dataset: Mapping[str, Any], index: int, metadata: _Metadata) -> list[tuple]:
    """prior_table's rows of one model dataset: its priors in the formula's order, mapped to
    the data's units (ScaleInfo.prior_to_original), and the means each holds at (_held_at)."""
    si = metadata.scale_info
    ffx_names, rfx_names = metadata.param_names['ffx'], metadata.param_names['sigma_rfx']
    keys = ('nu_ffx', 'tau_ffx', 'tau_rfx', 'tau_eps')
    values = {key: np.asarray(dataset[key], dtype=float) for key in keys if key in dataset}
    for key in ('nu_ffx', 'tau_ffx'):  # the model's order -> the formula's
        values[key] = values[key][metadata.ffx_order]
    values = si.prior_to_original(values)
    label = dataset['_router_prior_name'].item() if '_router_prior_name' in dataset else index

    def row(name, family, loc, scale, held=(), eta=np.nan) -> tuple:
        df = STUDENT_DF if family in ('student', 'halfstudent') else np.nan
        at = f'mean {", ".join(held)}' if held else ''
        return (label, name, family, loc, scale, df, eta, at)

    M, A = si.ffx_map(), si.rfx_map()
    family = FFX_FAMILIES[int(dataset['family_ffx'])]
    rows = [
        row(name, family, values['nu_ffx'][i], values['tau_ffx'][i], _held_at(M[i], i, ffx_names))
        for i, name in enumerate(ffx_names)
    ]
    family = SIGMA_FAMILIES[int(dataset['family_sigma_rfx'])]
    held_rfx = [_held_at(A[j], j, rfx_names) for j in range(len(rfx_names))]
    rows += [
        row(f'σ_{name}', family, 0.0, values['tau_rfx'][j], held_rfx[j])
        for j, name in enumerate(rfx_names)
    ]
    if 'tau_eps' in values:
        family = SIGMA_FAMILIES[int(dataset['family_sigma_eps'])]
        rows.append(row('σ_Residual', family, 0.0, float(values['tau_eps'])))
    eta = float(dataset['eta_rfx'])
    if eta > 0 and len(rfx_names) > 1:
        corr_held = {name for names in held_rfx for name in names}
        held = [name for name in rfx_names if name in corr_held]
        rows += [
            row(f'Corr({a}, {b})', 'lkj', np.nan, np.nan, held, eta)
            for j, a in enumerate(rfx_names)
            for b in rfx_names[j + 1 :]
        ]
    return rows


def _has_units(data: Any) -> bool:
    """Whether ``data`` carries the scale information that priors in its units need."""
    if isinstance(data, pd.DataFrame):
        return True
    if isinstance(data, (str, Path)):
        return Path(data).suffix == '.parquet'
    return isinstance(data, Mapping) and is_preprocessed_dict(data) and 'x_means' in data


def _resolve_x_scale(x_scale: str, scale_info: 'ScaleInfo | None') -> str:
    """The scale a summary can print: 'original' needs the preprocessing's scale info."""
    if x_scale == 'original' and scale_info is None:
        warnings.warn(
            'x_scale="original" requires scale_info; falling back to standardized. '
            'Call router.sample() with fit_preprocessor=True to enable back-transformation.',
            RuntimeWarning,
            skip_file_prefixes=INTERNAL_PREFIXES,
        )
        return 'standardized'
    return x_scale


def _as_container(data: Any) -> list[Hashable] | None:
    """The labels (indices or keys) of a list, tuple or dict of DataFrames; None for one
    dataset."""
    if isinstance(data, (list, tuple)):
        labels = list(range(len(data)))
    elif isinstance(data, Mapping) and (
        not data or any(isinstance(v, pd.DataFrame) for v in data.values())
    ):
        labels = list(data)
    else:
        return None
    if not labels:
        raise ValueError('sample needs at least one dataset')
    other = [label for label in labels if not isinstance(data[label], pd.DataFrame)]
    if other:
        raise TypeError(
            f'every dataset of a list, tuple or dict must be a DataFrame; dataset(s) '
            f'{_listed(other)} are not'
        )
    return labels


def _cut_chunks(
    items: dict[Hashable, _Prepared],
    order: list[Hashable],
    *,
    draws: int,
    max_rows: int,
    max_padding: float,
) -> list[list[tuple[Hashable, int, int]]]:
    """Chunks over the items' rows in ``order`` as (label, start, end) slices, cut by
    ``chunk_rows``: a chunk never mixes submodels, and a dataset's rows may span chunks."""
    chunks: list[list[tuple[Hashable, int, int]]] = []
    for _, run in itertools.groupby(order, key=lambda label: items[label].routes[0]):
        labels = list(run)
        rows = [(label, i) for label in labels for i in range(items[label].rows)]
        sizes = [row_sizes(items[label].batch['mask_n']) for label in labels]
        m = np.concatenate([m_i for m_i, _ in sizes])
        n = np.concatenate([n_i for _, n_i in sizes])
        for start, end in chunk_rows(m, n, draws=draws, max_rows=max_rows, max_padding=max_padding):
            chunk = []
            for label, cells in itertools.groupby(rows[start:end], key=lambda row: row[0]):
                index = [i for _, i in cells]
                chunk.append((label, index[0], index[-1] + 1))
            chunks.append(chunk)
    return chunks


def _pool_size(n_samples: int, method: str | None) -> int:
    """Flow draws per row: IMH consumes the first ``IMH_BURNIN`` steps of each chain, so it
    over-draws the pool to hand back exactly ``n_samples`` post-burn-in draws."""
    if method == 'imh':
        return IMH_N_CHAINS * (math.ceil(n_samples / IMH_N_CHAINS) + IMH_BURNIN)
    return n_samples


def _posterior_predictive(
    result: RouterResult,
) -> tuple[torch.distributions.Distribution, dict[str, torch.Tensor]]:
    """A result's posterior predictive on the model's standardized scale, and its batch on the
    draws' device."""
    if result._model_draws is None or result.batch is None:
        raise ValueError('result has no posterior predictive; call sample() first')
    draws = result._model_draws
    # a copy: to_device moves the tensors of the dict it gets
    batch = to_device(dict(result.batch), draws.samples_g.device)
    lf = int(batch['likelihood_family'].flatten()[0].item())
    return _predictive.get_posterior_predictive(draws, batch, likelihood_family=lf), batch


def _replicate(result: RouterResult, rows: Sequence[int], seed: int | None) -> list[np.ndarray]:
    """Each batch row's replicates (n, S) in the data's units.  One pass samples every row of
    the result, so under one seed a row's replicates don't depend on the others in ``rows``."""
    pp, batch = _posterior_predictive(result)
    with _seeded(seed):
        y_rep = pp.sample()  # (B, m, n_i, S)
    masks = batch['mask_n'].bool()
    return [_to_data_units(result, y_rep[row][masks[row]]).cpu().numpy() for row in rows]


@dataclass
class _Rows:
    """Rows to predict, on the model's standardized scale and in its layout: the fixed (n, d)
    and random (n, q) designs, each row's group (an index into the fit's groups), the responses
    (n,), and each row's position (index) and label (value) in the data."""

    X: torch.Tensor
    Z: torch.Tensor
    groups: torch.Tensor
    y: torch.Tensor | None
    labels: pd.Series


def _fitted_rows(result: RouterResult, row: int) -> _Rows:
    """The rows a batch row was fitted on, in the batch's order (grouped)."""
    if result._model_draws is None or result.batch is None:
        raise ValueError('result has no draws to predict from; call sample() first')
    mask = _row_mask(result, row)  # (m, n_i)
    n = int(mask.sum())
    labels = result._rows if result._rows is not None else pd.Series(range(n), index=range(n))
    return _Rows(
        X=result.batch['X'][row][mask],
        Z=result.batch['Z'][row][mask],
        groups=mask.nonzero()[:, 0],
        y=result.batch['y'][row][mask],
        labels=labels,
    )


def _new_rows(result: RouterResult, data: pd.DataFrame, *, response: bool) -> _Rows:
    """New rows through the fit's preprocessor and product centering, in the model's layout;
    a group the fit did not see gets an index past the fit's groups."""
    if result.preprocessor is None:
        raise ValueError('new data need a result of a DataFrame call')
    df = data.copy()
    df.columns = df.columns.str.lower()
    target = parse_formula(result.formula).target or 'y'
    if response and (target not in df.columns or df[target].isna().any()):
        name = result.formula.split('~')[0].strip() if result.formula else 'y'
        raise ValueError(f'log_lik needs the response {name} in every row')
    df = df.rename(columns={target: 'y'})
    out = result.preprocessor.transform(df)
    n = len(out['rows'])
    # the design by column name, products centered and scaled as in the fit (build_products)
    columns = {name.lower(): out['X'][:, j] for j, name in enumerate(out['columns'])}
    columns['intercept'] = np.ones(n)
    for a, b, m, s in result.scale_info.products:
        columns[f'{a}:{b}'.lower()] = (columns[a.lower()] * columns[b.lower()] - m) / s
    names, draws = result.param_names, result._model_draws
    X = np.zeros((n, draws.ffx.shape[-1]))  # (n, d) in the model's layout, padded
    X[:, result._ffx_order or slice(len(names['ffx']))] = np.column_stack(
        [columns[name.lower()] for name in names['ffx']]
    )
    Z = np.zeros((n, draws.rfx.shape[-1]))  # (n, q), padded
    Z[:, : len(names['sigma_rfx'])] = np.column_stack(
        [columns[name.lower()] for name in names['sigma_rfx']]
    )
    fitted = {label: g for g, label in enumerate(result.group_names)}
    labels = [str(label) for label in out['group_levels'][out['groups']]]
    unseen = list(dict.fromkeys(label for label in labels if label not in fitted))
    index = fitted | {label: len(fitted) + k for k, label in enumerate(unseen)}
    return _Rows(
        X=torch.as_tensor(X, dtype=torch.float32),
        Z=torch.as_tensor(Z, dtype=torch.float32),
        groups=torch.as_tensor([index[label] for label in labels]),
        y=torch.as_tensor(out['y'], dtype=torch.float32) if response else None,
        labels=pd.Series(data.index[out['rows']], index=out['rows']),
    )


def _linear_predictor(result: RouterResult, rows: _Rows, row: int, *, random: bool) -> torch.Tensor:
    """(S, n) linear predictors on the model's standardized scale: X β plus, unless ``random`` is
    False, Z b of each row's group."""
    draws = result._model_draws
    device = draws.samples_g.device
    eta = draws.ffx[row] @ rows.X.to(device).T  # (S, n)
    if random:
        effects = draws.rfx[row]  # (m, S, q)
        unseen = int(rows.groups.max()) + 1 - effects.shape[0]
        if unseen > 0:
            q = len(result.param_names['sigma_rfx'])
            effects = torch.cat([effects, _population_draws(draws, row, unseen, q)])
        eta = eta + torch.einsum('nq,nsq->sn', rows.Z.to(device), effects[rows.groups.to(device)])
    return eta


def _population_draws(draws: Proposal, row: int, k: int, q: int) -> torch.Tensor:
    """(k, S, q_padded) effects of k groups the fit did not see: per posterior draw, one draw
    from N(0, Σ) of that draw."""
    sigma = draws.sigma_rfx[row][:, :q]  # (S, q)
    eps = torch.randn(k, *sigma.shape, device=sigma.device)  # (k, S, q)
    if draws.corr_rfx is not None:  # 0 off the diagonal under (... || g)
        L = torch.linalg.cholesky(draws.corr_rfx[row][:, :q, :q].float())  # (S, q, q)
        eps = torch.einsum('sij,ksj->ksi', L, eps)
    return torch.nn.functional.pad(sigma * eps, (0, draws.rfx.shape[-1] - q))


def _family_dist(
    result: RouterResult, eta: torch.Tensor, row: int
) -> torch.distributions.Distribution:
    """The family of a result's batch row at the linear predictors eta (S, n), on the model's
    standardized scale."""
    draws = result._model_draws
    sigma = draws.sigma_eps[row].unsqueeze(-1) if draws.has_sigma_eps else None  # (S, 1)
    return family_dist(eta, sigma, int(result.batch['likelihood_family'].flatten()[0].item()))


def _by_row(values: torch.Tensor, labels: pd.Series) -> pd.DataFrame:
    """(S, n) values in the rows' prepared order ↦ a DataFrame in the data's order, one column
    per row, named by its label."""
    order = np.argsort(labels.index.to_numpy(), kind='stable')
    return pd.DataFrame(values.cpu().numpy()[:, order], columns=labels.iloc[order].to_numpy())


def _slice_rows(out: Any, start: int, end: int) -> Any:
    """Rows [start, end) of a chunk's output: the proposal and its per-row arrays (numpy or
    torch, nested dicts included); scalars and None pass through."""
    if isinstance(out, Proposal):
        return out.slice_b(start, end)
    if isinstance(out, dict):
        return {key: _slice_rows(value, start, end) for key, value in out.items()}
    if (torch.is_tensor(out) or isinstance(out, np.ndarray)) and out.ndim:
        return out[start:end]
    return out


def _join_rows(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate the chunks' proposals and per-row arrays (numpy or torch, nested dicts
    included) along the row axis; scalars and None are the same in every chunk and come from the
    first."""
    out = {}
    for key, first in parts[0].items():
        values = [part[key] for part in parts]
        if isinstance(first, Proposal):
            # one part passes through whole: concat_proposals_batch drops tpd and reff
            out[key] = first if len(values) == 1 else concat_proposals_batch(values)
        elif isinstance(first, dict):
            out[key] = _join_rows(values)
        elif torch.is_tensor(first) and first.ndim:
            out[key] = torch.cat(values)
        elif isinstance(first, np.ndarray) and first.ndim:
            out[key] = np.concatenate(values)
        else:
            out[key] = first
    return out


def _row_labels(items: list[_Prepared], *, with_dataset: bool) -> list[str]:
    """How the warnings name each row, in the items' order: by its dataset label, or by the
    dataset label and the prior (its name, else its index) when a dataset has several priors.
    A single dataset drops the dataset half, so its rows read as its priors."""
    several = any(item.rows > 1 for item in items)
    labels = []
    for item in items:
        for prior in _prior_texts(item.validation):
            if not with_dataset:
                labels.append(prior)
            else:
                labels.append(f'{item.label!r}, {prior}' if several else repr(item.label))
    return labels


def _prior_texts(validation: list[dict[str, Any]]) -> list[str]:
    """Each row's prior as the warnings name it: its name in quotes, else its index."""
    return [repr(prior) for prior in _prior_labels(validation)]


def _prior_labels(validation: list[dict[str, Any]]) -> list[Any]:
    """Each row's prior by its name, else its index."""
    return [
        entry['index'] if entry.get('prior_name') is None else entry['prior_name']
        for entry in validation
    ]


def _flag_rows(results: list[RouterResult], attr: str) -> dict[str, Any] | None:
    """The results' safeguards or evidence joined row by row for the warnings, which read the
    per-row vectors only (``ess`` is (rows, globals) and differs in width across submodels)."""
    parts = [getattr(result, attr) for result in results]
    if parts[0] is None:
        return None
    return _join_rows([{k: v for k, v in part.items() if np.ndim(v) <= 1} for part in parts])


def _group_notes(items: list[_Prepared], *, with_dataset: bool) -> list[Note]:
    """The items' notes, one per message, each followed by the datasets that raised it (after
    the text, so a ``message=`` filter still matches); a single dataset is not named."""
    who: dict[Note, list[Hashable]] = {}
    for item in items:
        for note in dict.fromkeys(item.notes):
            who.setdefault(note, []).append(item.label)
    if not with_dataset:
        return list(who)
    return [
        (cat, f'{message}\nIn dataset(s) {_listed(labels)}.')
        for (cat, message), labels in who.items()
    ]


def _warn_notes(notes: Sequence[Note]) -> None:
    """Emit the notes, attributed to the caller's line."""
    for category, message in notes:
        warnings.warn(message, category, skip_file_prefixes=INTERNAL_PREFIXES)


def _routing_flags(validation: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """(rows,) where each row lies outside what its submodel was trained on, from its validation
    entry: its prior ('prior_flag', values in 'prior_outside') and its size ('size_flag', values
    in 'size_outside')."""
    prior = np.array([entry['prior_outside'] for entry in validation])
    size = np.array([entry['size_outside'] for entry in validation])
    return {
        'prior_flag': prior != '',
        'prior_outside': prior,
        'size_flag': size != '',
        'size_outside': size,
    }


def _listed(labels: list[Any]) -> str:
    """A list of labels, cut after ``LISTED_ROWS`` with the count."""
    if len(labels) <= LISTED_ROWS:
        return str(labels)
    return f'{str(labels[:LISTED_ROWS])[:-1]}, ... {len(labels)} in all]'


def _prior_row(result: RouterResult, prior_id: int | str) -> int:
    """The row of ``prior_id`` in ``result``: its index, or the name the prior had in
    ``sample(priors={name: ...})`` (#32)."""
    if not isinstance(prior_id, str):
        return int(prior_id)
    names = [entry.get('prior_name') for entry in result.validation]
    if prior_id not in names:
        known = [name for name in names if name is not None]
        raise KeyError(f'no prior named {prior_id!r} in this result; its priors are {known}')
    return names.index(prior_id)


@contextlib.contextmanager
def _seeded(seed: int | None) -> Iterator[None]:
    """Seed torch inside the block, then give the caller back its CPU and CUDA random state
    (#32)."""
    if seed is None:
        yield
        return
    with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
        torch.manual_seed(seed)
        yield


def _row_mask(result: RouterResult, row: int) -> torch.Tensor:
    """Which (group, slot) cells of a batch row hold data, as a boolean (m, n_i) mask."""
    return result.batch['mask_n'][row].bool()


def _to_data_units(result: RouterResult, y: torch.Tensor) -> torch.Tensor:
    """Responses on the data's scale: the Gaussian response is standardized in the batch, and
    the scale info of the other families holds mean 0 and SD 1."""
    si = result.scale_info
    return y if si is None else y * si.y_std + si.y_mean


def _observed_y(result: RouterResult, row: int) -> torch.Tensor:
    """A batch row's observed responses (n,) in the data's units, grouped as in the batch."""
    return _to_data_units(result, result.batch['y'][row][_row_mask(result, row)].float())


# Kass and Raftery (1995), JASA 90:773, p. 777: upper BF bounds of each grade of evidence;
# 'weak' shortens their "not worth more than a bare mention"
BF_STRENGTH = ((3, 'weak'), (20, 'positive'), (150, 'strong'))


def _bf_strength(log_bf: float) -> str:
    """How strongly a Bayes factor favors one of its two models, either way (#33)."""
    bf = math.exp(abs(log_bf))
    return next((label for bound, label in BF_STRENGTH if bf < bound), 'very strong')


def _global_draws(
    proposal: 'Proposal',
    batch_index: int,
    scale_info: 'ScaleInfo | None',
    x_scale: str,
    prior_params: Mapping[str, np.ndarray] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """One dataset's fixed-effect, random-effect SD and correlation draws on the scale a summary
    prints, still padded as in the proposal (#31).  Uncorrelated random effects (η = 0) have no
    correlations (None), since the one that the shift to x = 0 induces is no parameter."""
    ffx = proposal.ffx[batch_index].float()  # (S, d)
    srfx = proposal.sigma_rfx[batch_index].float()  # (S, q)
    corr = proposal.corr_rfx
    corr_b = corr[batch_index].float() if corr is not None else None  # (S, q, q)
    if x_scale == 'original':
        ffx = scale_info.to_original_scale(ffx)
        srfx, corr_b = scale_info.sd_corr_to_original(srfx, corr_b)
    if prior_params is not None and prior_params['eta_rfx'][batch_index] == 0:
        corr_b = None
    return ffx, srfx, corr_b


def _sample_prior(result: RouterResult, prior_params: Mapping[str, np.ndarray]) -> Proposal:
    """``PRIOR_DRAWS`` draws of the global parameters from one row's priors, in the units and the
    order of ``result.proposal`` but without its padding: the prior of a correlation depends on
    the number of random effects."""
    d, q = len(result.param_names['ffx']), len(result.param_names['sigma_rfx'])
    pp = {key: torch.from_numpy(value) for key, value in prior_params.items()}  # (1, ...) each
    shape = (PRIOR_DRAWS,)
    parts = [  # (S, 1, d), (S, 1, q) and (S, 1, 1)
        sample_ffx_torch(pp['nu_ffx'][:, :d], pp['tau_ffx'][:, :d], pp['family_ffx'], shape),
        sample_sigma_torch(pp['tau_rfx'][:, :q], pp['family_sigma_rfx'], shape),
    ]
    if result.proposal.has_sigma_eps:
        parts.append(sample_sigma_torch(pp['tau_eps'][:, None], pp['family_sigma_eps'], shape))
    samples = torch.cat(parts, dim=-1).movedim(0, 1) * result.scale_info.y_std  # (1, S, D)
    eta = pp['eta_rfx'].item()  # 0 for uncorrelated random effects
    corr = sample_corr_torch(eta, q, shape) if eta > 0 else torch.eye(q).expand(*shape, q, q)
    return Proposal(
        {'global': {'samples': samples}, 'local': {'samples': torch.empty(1, 0, *shape, q)}},
        has_sigma_eps=result.proposal.has_sigma_eps,
        corr_rfx=corr.unsqueeze(0),
    )


def _prior_str(priors: Any) -> str:
    if priors is None:
        return 'default'
    if isinstance(priors, str):
        return priors
    if isinstance(priors, dict):
        keys = list(priors.keys())
        suffix = '...' if len(keys) > 3 else ''
        return f'custom ({", ".join(keys[:3])}{suffix})'
    return 'custom'


SIGMA_PRIOR_SYMBOL = {'halfnormal': 'HN', 'halfstudent': 'HT₅', 'exponential': 'Exp'}


def _build_prior_lines(
    ffx_names: list[str],
    srfx_names: list[str],
    prior_params: dict[str, np.ndarray],
    batch_index: int,
    scale_info: 'ScaleInfo | None' = None,
    x_scale: str = 'original',
) -> list[str]:
    """Build per-parameter prior description lines for the summary header.

    Priors are stored on the fully-standardized (★) scale inside the model.
    This function rescales them to match whatever scale is being displayed:

    - Standardized (x_scale='standardized', standardized X, original y): multiply ν, τ by σ_y.
      This gives the effective prior on β★_k × σ_y (Δy per SD of predictor).
      Intercept location remains 0 (model is centred at mean y).

    - Original (x_scale='original', the default): each line describes the displayed parameter
      (ScaleInfo.ffx_prior_to_original): a slope's prior is scaled by σ_y/σ_{x_k}, the intercept
      at X = 0 collects the slopes' priors, and a main effect collects its products'.  A random
      slope's SD prior is scaled the same way.  Where the pushforward has no closed form (a
      Student-t coefficient whose row of the map mixes in others; a random-effect SD whose row
      does, and then the correlations), the line states the specified prior and the predictors
      at whose means it applies.
    """
    from metabeta.utils.constants import FFX_FAMILIES, SIGMA_FAMILIES, STUDENT_DF

    lines: list[str] = []
    n_ffx, n_rfx = len(ffx_names), len(srfx_names)

    # the summary prints the draws in y units on both scales (MetaBeta._rescale_proposal), so the
    # priors follow; the original scale also maps them to X units and moves the intercept to X = 0
    rescale = x_scale == 'original' and scale_info is not None
    y_std = scale_info.y_std if scale_info is not None else 1.0

    if 'tau_ffx' in prior_params and 'nu_ffx' in prior_params:
        tau = prior_params['tau_ffx'][batch_index, :n_ffx].astype(float)
        nu = prior_params['nu_ffx'][batch_index, :n_ffx].astype(float)
        fam_id = int(prior_params['family_ffx'][batch_index]) if 'family_ffx' in prior_params else 0
        fam = FFX_FAMILIES[fam_id] if fam_id < len(FFX_FAMILIES) else 'normal'
        locs, scales, notes = nu * y_std, tau * y_std, [''] * n_ffx
        if rescale:
            locs, scales = scale_info.ffx_prior_to_original(nu, tau)
            M = scale_info.ffx_map()
            for i, name in enumerate(ffx_names):
                held = _held_at(M[i], i, ffx_names)
                if fam != 'normal' and held:
                    # a sum of Student-t terms is no Student-t: state the specified prior
                    y_mean = scale_info.y_mean if name == 'Intercept' else 0.0
                    locs[i] = nu[i] * M[i, i] * y_std + y_mean
                    scales[i] = tau[i] * abs(M[i, i]) * y_std
                    notes[i] = _at_mean(held)
        symbol = 'N' if fam == 'normal' else 't₅'
        for name, loc_j, scale_j, note in zip(ffx_names, locs, scales, notes):
            loc = f'{loc_j:.4g}' if abs(loc_j) > 1e-9 else '0'
            lines.append(f'  {name} ~ {symbol}({loc}, {scale_j:.4g}){note}')

    if 'tau_rfx' in prior_params and n_rfx > 0:
        tau_r = prior_params['tau_rfx'][batch_index, :n_rfx]
        fam_id = (
            int(prior_params['family_sigma_rfx'][batch_index])
            if 'family_sigma_rfx' in prior_params
            else 0
        )
        fam = SIGMA_FAMILIES[fam_id] if fam_id < len(SIGMA_FAMILIES) else 'halfnormal'
        # σ_rfx is always displayed in y units; in original mode an effect whose row of
        # ScaleInfo.rfx_map has one entry A_jj has its SD scaled by |A_jj| (1/s_j for a slope),
        # and a row that mixes effects keeps the specified prior, as do the correlations, at the
        # means it holds at
        A = scale_info.rfx_map() if rescale else np.eye(n_rfx)
        held = [_held_at(A[j], j, srfx_names) for j in range(n_rfx)]
        for j, name in enumerate(srfx_names):
            tau_j = float(tau_r[j]) * y_std * abs(A[j, j])
            note = _at_mean(held[j])
            lines.append(f'  σ_{name} ~ {SIGMA_PRIOR_SYMBOL[fam]}({tau_j:.4g}){note}')
        if 'eta_rfx' in prior_params and n_rfx > 1:
            eta = float(prior_params['eta_rfx'][batch_index])
            if eta > 0:
                corr_held = {name for names in held for name in names}
                note = _at_mean([name for name in srfx_names if name in corr_held])
                lines.append(f'  Corr ~ LKJ({eta:.2g}){note}')

    if 'tau_eps' in prior_params:
        tau_e = float(np.asarray(prior_params['tau_eps']).ravel()[batch_index]) * y_std
        fam_id = (
            int(np.asarray(prior_params['family_sigma_eps']).ravel()[batch_index])
            if 'family_sigma_eps' in prior_params
            else 1
        )
        fam = SIGMA_FAMILIES[fam_id] if fam_id < len(SIGMA_FAMILIES) else 'halfstudent'
        lines.append(f'  σ_Residual ~ {SIGMA_PRIOR_SYMBOL[fam]}({tau_e:.4g})')

    return lines


def _at_mean(predictors: list[str]) -> str:
    """Where a prior line without closed form applies: at the means of `predictors`."""
    return f' at mean {", ".join(predictors)}' if predictors else ''


def _held_at(row: np.ndarray, i: int, names: list[str]) -> list[str]:
    """The predictors at whose means coefficient i is read, if `row`, its row of a map to the
    original scale (ScaleInfo.ffx_map or rfx_map), mixes in other coefficients: those the mixing
    columns stand for, a product 'a:b' for a and b, other than i's own."""
    held = {f for k in np.flatnonzero(row) if k != i for f in names[k].split(':')} - {names[i]}
    return [name for name in names if name in held]


def posterior_table(
    proposal: 'Proposal',
    param_names: dict[str, list[str]] | None = None,
    *,
    formula: str | None = None,
    priors_str: str | None = None,
    prior_params: dict[str, np.ndarray] | None = None,
    fit: float | None = None,
    fit_label: str = 'fit',
    loo_nll: float | None = None,
    loo_k_share: float | None = None,
    accept_rate: float | None = None,
    ess_min: float | None = None,
    random_walk: bool = False,
    nuts: tuple[float, float, float, int] | None = None,
    psis_k: float | None = None,
    psis_k_threshold: float = PSIS_K_THRESHOLD,
    map_z: float | None = None,
    map_z_threshold: float = MAP_Z_THRESHOLD,
    ci: float = 0.95,
    batch_index: int = 0,
    scale_info: 'ScaleInfo | None' = None,
    x_scale: str = 'original',
    n: int | None = None,
    m: int | None = None,
) -> str:
    """Format a posterior summary table in the style of lme4 summaries.

    Sections: Fixed Effects (mean, SD, CI, P(>0), contraction), Standard
    Deviations (sigma_rfx + residual), and Correlations (posterior mean, when
    q > 1).  For per-group random effects use ``MetaBeta.rfx_summary()``.
    Contraction requires ``prior_params`` (populated automatically by
    ``MetaBeta.sample()``).  LOO-NLL and its share of k̂ > 0.7 require ``loo=True``.  ``nuts`` holds the max R-hat,
    the min bulk and tail ESS and the divergences of a ``MetaBeta.nuts`` result.
    """
    fmt = 'github'
    alpha = (1 - ci) / 2
    lo_pct = f'{alpha * 100:g}%'
    hi_pct = f'{(1 - alpha) * 100:g}%'

    x_scale = _resolve_x_scale(x_scale, scale_info)
    ffx, srfx, corr_b = _global_draws(proposal, batch_index, scale_info, x_scale, prior_params)
    S = ffx.shape[0]

    names = param_names or {}
    ffx_names = names.get('ffx') or [f'ffx_{i}' for i in range(ffx.shape[-1])]
    srfx_names = names.get('sigma_rfx') or [f'rfx_{i}' for i in range(srfx.shape[-1])]

    def _col_stats(samples: torch.Tensor, j: int) -> tuple[float, float, float, float, float]:
        col = samples[:, j]
        return (
            col.mean().item(),
            col.std().item(),
            col.quantile(alpha).item(),
            col.quantile(0.5).item(),
            col.quantile(1 - alpha).item(),
        )

    # prior SD per ffx parameter for contraction = 1 - Var(post) / Var(prior)
    # τ is stored in standardized (★) space; rescale to match the displayed units.
    from metabeta.utils.constants import FFX_FAMILIES, STUDENT_DF

    tau_arr = None
    _ffx_prior_var_multiplier = 1.0  # 1.0 for Normal; df/(df-2) for Student-t
    if prior_params is not None and 'tau_ffx' in prior_params and 'nu_ffx' in prior_params:
        n_ffx_active = len(ffx_names)
        tau_arr = prior_params['tau_ffx'][batch_index, :n_ffx_active].astype(float)
        if x_scale == 'original':
            nu_arr = prior_params['nu_ffx'][batch_index, :n_ffx_active]
            tau_arr = scale_info.ffx_prior_to_original(nu_arr, tau_arr)[1]
        elif scale_info is not None:
            tau_arr = tau_arr * scale_info.y_std
        if 'family_ffx' in prior_params:
            fam_id = int(prior_params['family_ffx'][batch_index])
            fam = FFX_FAMILIES[fam_id] if fam_id < len(FFX_FAMILIES) else 'normal'
            if fam == 'student' and STUDENT_DF > 2:
                _ffx_prior_var_multiplier = STUDENT_DF / (STUDENT_DF - 2)

    def _contraction(post_sd: float, j: int) -> float | None:
        if tau_arr is None:
            return None
        tau_j = float(tau_arr[j])
        if tau_j <= 0:
            return None
        prior_var = tau_j**2 * _ffx_prior_var_multiplier
        return float(np.clip(1.0 - post_sd**2 / prior_var, 0.0, 1.0))

    # ── header ────────────────────────────────────────────────────────────────
    parts: list[str] = []
    if formula:
        parts.append(f'Formula:  {formula}')
    if n is not None or m is not None:
        size_parts = []
        if n is not None:
            size_parts.append(f'n = {n}')
        if m is not None:
            size_parts.append(f'm = {m}')
        parts.append('   '.join(size_parts))
    if x_scale == 'standardized':
        parts.append('Scale:    standardized covariates')
    prior_lines = (
        _build_prior_lines(
            ffx_names,
            srfx_names,
            prior_params,
            batch_index,
            scale_info=scale_info,
            x_scale=x_scale,
        )
        if prior_params is not None
        else []
    )
    prior_header = 'Priors:'
    if prior_lines:
        parts.append(prior_header)
        parts.extend(prior_lines)
    elif priors_str:
        parts.append(f'{prior_header}   {priors_str}')
    if parts:
        parts.append('')

    # ── Fixed Effects ─────────────────────────────────────────────────────────
    show_contr = tau_arr is not None
    ffx_headers = ['', 'Mean', 'SD', lo_pct, '50.0%', hi_pct, 'P(>0)']
    if show_contr:
        ffx_headers.append('Contr.')
    ffx_rows = []
    for j, name in enumerate(ffx_names):
        mean, sd, lo, med, hi = _col_stats(ffx, j)
        p_pos = (ffx[:, j] > 0).float().mean().item()
        row: list[Any] = [name, mean, sd, lo, med, hi, p_pos]
        if show_contr:
            row.append(_contraction(sd, j))
        ffx_rows.append(row)

    parts += [
        'Fixed Effects:',
        tabulate(ffx_rows, headers=ffx_headers, floatfmt='.3f', tablefmt=fmt),
        '',
    ]

    # ── Standard Deviations ───────────────────────────────────────────────────
    srfx_rows = []
    for j, name in enumerate(srfx_names):
        mean, sd, lo, med, hi = _col_stats(srfx, j)
        srfx_rows.append([name, mean, sd, lo, med, hi])

    if proposal.has_sigma_eps:
        seps = proposal.sigma_eps[batch_index].float()  # (S,)
        srfx_rows.append(
            [
                'Residual',
                seps.mean().item(),
                seps.std().item(),
                seps.quantile(alpha).item(),
                seps.quantile(0.5).item(),
                seps.quantile(1 - alpha).item(),
            ]
        )

    parts += [
        'Standard Deviations:',
        tabulate(
            srfx_rows,
            headers=['', 'Mean', 'SD', lo_pct, '50.0%', hi_pct],
            floatfmt='.3f',
            tablefmt=fmt,
        ),
    ]

    # ── Correlations ──────────────────────────────────────────────────────────
    n_rfx = len(srfx_names)
    if n_rfx > 1:
        if corr_b is not None:
            corr_mean = corr_b.mean(0) if corr_b.dim() == 3 else corr_b
            corr_rows = [
                [srfx_names[j]] + [corr_mean[j, k].item() for k in range(n_rfx)]
                for j in range(n_rfx)
            ]
            parts += [
                '',
                'Correlations:',
                tabulate(
                    corr_rows,
                    headers=[''] + srfx_names,
                    floatfmt='.3f',
                    tablefmt=fmt,
                ),
            ]

    # ── footer ────────────────────────────────────────────────────────────────
    # safeguards first, then the fit metrics
    footer_parts = [f'draws = {S}']
    if nuts is not None:
        rhat, ess_bulk, ess_tail, divergences = nuts
        footer_parts += [
            f'max R-hat = {rhat:.3f}',
            f'min ESS = {ess_bulk:.0f} bulk, {ess_tail:.0f} tail',
            f'divergences = {divergences}',
        ]
    if accept_rate is not None:
        footer_parts.append(f'acceptance = {accept_rate:.2f}')
    if ess_min is not None:
        note = ' (random-walk moves ran)' if random_walk else ''
        footer_parts.append(f'min ESS = {ess_min:.0f}{note}')
    if psis_k is not None:
        note = '' if psis_k <= psis_k_threshold else ' (unreliable - consider MCMC)'
        footer_parts.append(f'PSIS k̂ = {psis_k:.3f}{note}')
    if map_z is not None and not math.isnan(map_z):  # NaN: the submodel has no MAP anchor
        note = '' if map_z <= map_z_threshold else ' (disagrees with MAP - consider MCMC)'
        footer_parts.append(f'MAP z = {map_z:.1f}{note}')
    if fit is not None:
        footer_parts.append(f'{fit_label} = {fit:.3f}')
    if loo_nll is not None:
        footer_parts.append(f'LOO-NLL = {loo_nll:.3f}')
    if loo_k_share is not None:
        footer_parts.append(f'LOO k̂ > {_scores.LOO_K_MAX:g} = {loo_k_share:.1%}')
    parts += ['', '   '.join(footer_parts)]

    return '\n'.join(parts)
