import logging
import argparse
import yaml
from typing import cast
from dataclasses import dataclass
from pathlib import Path
from tqdm import tqdm
from joblib import Parallel, delayed
import numpy as np

from metabeta.simulation import (
    hypersample,
    bambi_default_priors,
    Prior,
    Synthesizer,
    Scammer,
    Emulator,
    Simulator,
)
from metabeta.simulation.emulator import Subsampler
from metabeta.utils.constants import has_sigma_eps, LIKELIHOOD_FAMILIES
from metabeta.utils.names import dataset_filename
from metabeta.utils.sampling import trunc_log_uni
from metabeta.utils.padding import aggregate
from metabeta.utils.templates import setup_config_parser, generate_simulation_config

logger = logging.getLogger(__name__)

# Seeds for non-training partitions; training uses the epoch number directly.
_PARTITION_SEEDS: dict[str, int] = {'valid': 10_000, 'test': 20_000}
_TRAIN_SEED_EXTENSION_OFFSET = 20_000


def _generation_seed(partition: str, epoch: int = 0) -> int:
    if partition == 'train':
        # Keep legacy train/valid/test seeds fixed; shift only new high epochs away from
        # the already-generated valid/test seed values.
        return epoch if epoch < 10_000 else epoch + _TRAIN_SEED_EXTENSION_OFFSET
    return _PARTITION_SEEDS[partition]


# -----------------------------------------------------------------------------
# config
# fmt: off
def setup() -> argparse.Namespace:
    """Parse command line arguments.

    Usage modes
    -----------
    Fresh start (template-based):
        python generate.py --size small --family 0 --ds_type toy

        Generates config from size/family/ds_type presets and writes all
        partitions (train/valid/test) to outputs/data/{data_id}/. The data_id
        is auto-derived as '{size}-{family_char}-{ds_type}' (e.g. small-n-toy).

    Generate a single partition:
        python generate.py --size small --family 0 --ds_type toy --partition train
        python generate.py --size small --family 0 --ds_type toy --partition valid --bs_valid 512

    Resume / extend training epochs:
        python generate.py --size small --family 0 --ds_type toy --partition train -b 11 -e 30

        Generates epochs 11-30, leaving already-generated epochs untouched.

    Load config from a saved YAML:
        python generate.py --config outputs/data/small-n-toy/config.yaml --partition train -b 21 -e 40

        Reproduces the exact data dimensions from a previous run. Explicit CLI
        args (e.g. -b, -e, --partition) still override the loaded YAML.
    """
    parser = argparse.ArgumentParser(
        epilog='Data dimension overrides (max_d, max_q, min_m, max_m, min_n, max_n, max_n_total) can be set via --config.',
    )

    # Template-based config generation (primary interface)
    parser.add_argument('--size', type=str, default='small', help='Size preset: tiny|small|medium|large|huge')
    parser.add_argument('--family', type=int, default=0, help='Likelihood family: 0=normal, 1=bernoulli, 2=poisson')
    parser.add_argument('--ds_type', type=str, default='mixed', help='Dataset type: toy|flat|scm|mixed|sampled|real')
    parser.add_argument('--shape_profile', type=str, default='standard', help='Dataset-shape preset controlling m/n/n_i independently of d/q')

    # Alternative: load config from a saved YAML (e.g. outputs/data/{data_id}/config.yaml)
    parser.add_argument('--config', type=str, help='Path to a saved config.yaml; explicit CLI args override its values')

    # Batch dimensions
    parser.add_argument('--bs_train', type=int, default=4096, help='Number of datasets per training epoch file (default = 4096)')
    parser.add_argument('--bs_valid', type=int, default=512, help='Number of datasets in the validation file (default = 512)')
    parser.add_argument('--bs_test', type=int, default=512, help='Number of datasets in the test file (default = 512); split into equal chunks for uncertainty estimates')
    parser.add_argument('--bs_mini', type=int, default=32, help='Mini-batch size for grouping m/q/d across datasets (default = 32)')

    # Partitions and sources
    parser.add_argument('--partition', type=str, default='all', help='Which partition(s) to generate: train|valid|test|eval|all (default = all)')
    parser.add_argument('-b', '--begin', type=int, default=1, help='First training epoch to generate (default = 1)')
    parser.add_argument('-e', '--epochs', type=int, default=20, help='Last training epoch to generate (default = 20)')
    parser.add_argument('--source', type=str, default='all', help='Dataset source key for sampled/real ds_type (default = all)')
    parser.add_argument('--sgld', action='store_true', help='Use SGLD sampler when ds_type=sampled (default = False)')
    parser.add_argument('--loop', action='store_true', help='Generate datasets sequentially instead of in parallel with joblib (default = False)')

    return setup_config_parser(parser, generate_simulation_config, 'Generate hierarchical datasets.')
# fmt: on


# -----------------------------------------------------------------------------
# Generator class


@dataclass
class Generator:
    cfg: argparse.Namespace
    outdir: Path = Path(__file__).resolve().parent / '..' / 'outputs' / 'data'

    def __post_init__(self):
        self.outdir.mkdir(parents=True, exist_ok=True)

        self.max_m_feasible = min(self.cfg.max_m, self.cfg.max_n_total // self.cfg.min_n)
        if self.max_m_feasible < self.cfg.min_m:
            raise ValueError(
                'incompatible bounds: require min_m <= floor(max_n_total / min_n), '
                f'but got min_m={self.cfg.min_m}, min_n={self.cfg.min_n}, '
                f'max_n_total={self.cfg.max_n_total}'
            )

        self.max_d_feasible = self.cfg.max_d
        if self.cfg.ds_type == 'real':
            subsampler = Subsampler(
                np.random.default_rng(0),
                source=self.cfg.source,
                likelihood_family=self.cfg.likelihood_family,
                min_m=self.cfg.min_m,
                min_n=self.cfg.min_n,
                max_n=self.cfg.max_n,
            )
            self.max_d_feasible = min(self.cfg.max_d, subsampler.max_compatible_d())
            min_d = getattr(self.cfg, 'min_d', 2)
            if self.max_d_feasible < min_d:
                raise ValueError(
                    f'real source pool only supports max_d={self.max_d_feasible}, '
                    f'but requested minimum d is {min_d}'
                )
            self.cfg.max_d = self.max_d_feasible

    @staticmethod
    def _sample_skewed_beta_int(
        rng: np.random.Generator,
        low: np.ndarray,
        max_val: int,
        mode_frac: float,
        mode_cap: float,
        concentration: int,
    ) -> np.ndarray:
        """Sample integers from a left-skewed Beta(a, b) vectorised over low.

        The mode is placed at low + min(mode_frac * (max_val - low), mode_cap),
        and concentration controls how tightly mass is gathered around the mode.
        """
        high = float(max_val + 1)  # exclusive upper bound for np.floor(uniform)
        excess = (max_val - low).astype(float)
        mode = np.clip(
            low + np.minimum(mode_frac * excess, mode_cap),
            low + 1e-3,
            max_val - 1e-3,
        ).astype(float)
        t = (mode - low) / (high - low)
        a = 1.0 + t * (concentration - 1)
        b = 1.0 + (1.0 - t) * (concentration - 1)
        return np.floor(low + (high - low) * rng.beta(a, b)).astype(int).clip(low, max_val)

    @staticmethod
    def _sample_wide_m(
        rng: np.random.Generator,
        low: np.ndarray,
        max_val: int,
        wide_min: int,
    ) -> np.ndarray:
        """Sample a high-m coverage regime without tying it to d/q size presets."""
        wide_low = np.minimum(np.maximum(low, wide_min), max_val)
        draw = np.empty_like(wide_low)
        fixed = wide_low >= max_val
        draw[fixed] = wide_low[fixed]
        if np.any(~fixed):
            draw[~fixed] = rng.integers(wide_low[~fixed], max_val + 1)
        return draw

    def _sample_mean_group_n(
        self,
        rng: np.random.Generator,
        m: np.ndarray,
    ) -> np.ndarray:
        """Sample mean group size with weak positive m/n coupling."""
        m = m.astype(float)
        min_n = float(self.cfg.min_n)
        max_mean_n = np.minimum(float(self.cfg.max_n), float(self.cfg.max_n_total) / m)
        max_mean_n = np.maximum(max_mean_n, min_n)

        log_low = np.log(min_n)
        log_high = np.log(max_mean_n)
        log_span = np.maximum(log_high - log_low, 0.0)

        m_log_low = np.log(float(self.cfg.min_m))
        m_log_high = np.log(float(self.max_m_feasible))
        m_span = max(m_log_high - m_log_low, 1e-12)
        m_frac = np.clip((np.log(m) - m_log_low) / m_span, 0.0, 1.0)

        center_frac = np.clip(
            getattr(self.cfg, 'mean_n_log_frac', 0.15)
            + getattr(self.cfg, 'mean_n_log_m_slope', 0.65) * m_frac,
            0.0,
            1.0,
        )
        noise_sd = getattr(self.cfg, 'mean_n_log_noise', 0.25) * log_span
        log_mean_n = log_low + center_frac * log_span + rng.normal(0.0, noise_sd)
        mean_n = np.round(np.exp(np.clip(log_mean_n, log_low, log_high))).astype(int)
        return mean_n.clip(self.cfg.min_n, self.cfg.max_n)

    def _gen_dims(
        self,
        rng: np.random.Generator,
        n_datasets: int,
        mini_batch_size: int,
        partition: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample mini-batch-uniform d, q, m arrays."""
        assert (
            n_datasets % mini_batch_size == 0
        ), 'number of datasets must be divisible by mini batch size'
        n_mini = n_datasets // mini_batch_size

        if partition is None:
            partition = getattr(self.cfg, 'partition', 'train')

        # d is drawn uniformly; q is drawn log-uniformly (favouring small q).
        min_d = getattr(self.cfg, 'min_d', 2)
        max_d = self.max_d_feasible if self.cfg.ds_type == 'real' else self.cfg.max_d
        d_uniq = rng.integers(min_d, max_d + 1, size=n_mini)
        d = np.repeat(d_uniq, mini_batch_size)

        # min_q respects the preset band for non-training partitions so each
        # test/valid regime exercises a clearly distinct slice of problem space.
        min_q = getattr(self.cfg, 'min_q', 1) if partition != 'train' else 1
        q_max_i = np.minimum(self.cfg.max_q, d_uniq).astype(float)  # (n_mini,) upper bound
        q_uniq = trunc_log_uni(rng, low=float(min_q), high=q_max_i + 1.0, round=True)
        q_uniq = q_uniq.clip(min_q, np.minimum(self.cfg.max_q, d_uniq))
        q = np.repeat(q_uniq, mini_batch_size)

        # Two identifiability constraints for variance-component estimation:
        #   (1) Fixed effects β: m > d  (m − d is the between-group df in
        #       Henderson Method 3; needed for the q=1 compacted path)
        #   (2) Random-effects covariance Ψ (q×q, q(q+1)/2 free parameters):
        #       m > q(q+1)/2 so there are enough group-level observations to
        #       identify Ψ regardless of likelihood family.
        # m_low = max(d, q(q+1)/2) + min_bg_df satisfies both simultaneously.
        # m is drawn from skewed_beta(m_low, max_m, mode=m_low+min(0.08*excess,20), c=8)
        # The absolute mode cap of 20 keeps the mode near real-data cluster regardless
        # of max_m (real test-set: p50≈19, p75≈71).  c=8 concentrates mass to the
        # left of the mode so the bulk of draws stay near small m even for huge presets.
        min_bg_df = getattr(self.cfg, 'min_bg_df', 0)
        psi_df = q_uniq * (q_uniq + 1) // 2  # free parameters in q×q Ψ
        m_low = np.minimum(
            np.maximum(self.cfg.min_m, np.maximum(d_uniq, psi_df) + min_bg_df),
            self.max_m_feasible,
        )
        m = self._sample_skewed_beta_int(
            rng, m_low, self.max_m_feasible, mode_frac=0.08, mode_cap=20.0, concentration=8
        )
        m_wide_prob = getattr(self.cfg, 'm_wide_prob', 0.0)
        if m_wide_prob > 0:
            wide = rng.random(n_mini) < m_wide_prob
            if np.any(wide):
                m[wide] = self._sample_wide_m(
                    rng,
                    m_low[wide],
                    self.max_m_feasible,
                    wide_min=getattr(self.cfg, 'm_wide_min', 60),
                )
        m = np.repeat(m, mini_batch_size)

        return d, q, m

    # Fraction of datasets that get perfectly balanced group sizes (all n_g equal).
    # Real grouped benchmark datasets are mostly near-balanced; keep imbalance as
    # robustness coverage, but make balanced/near-balanced panels the default regime.
    _P_BALANCED = 0.65
    # Dirichlet concentration α ~ LogUniform(low, high) for the variable regime.
    # α=40 is nearly balanced; α=8 still gives mild variation.  This keeps the
    # synthetic group-size entropy closer to the continuous real test pool, whose
    # lower quartile is already very close to one.
    _ALPHA_LOW = 8.0
    _ALPHA_HIGH = 40.0

    def _gen_ns(
        self,
        rng: np.random.Generator,
        n_datasets: int,
        m: np.ndarray,
        min_ng: np.ndarray | None = None,
    ) -> np.ndarray:
        """Sample per-group observation counts with per-dataset entropy variation.

        Each dataset independently draws a regime:
          - balanced  (p=_P_BALANCED): all active groups get the same n -> H_ratio=1.
          - variable  (p=1-_P_BALANCED): group sizes drawn from Dirichlet(α·1_m)
            where α ~ LogUniform(_ALPHA_LOW, _ALPHA_HIGH) controls spread.

        min_ng: optional (n_datasets,) int array of per-dataset minimum group
                sizes.  When provided (e.g. from min_within_df), each group in
                dataset i gets at least min_ng[i] observations before capping.
        """
        # Per-dataset regime: True = balanced panel
        is_balanced = rng.random(n_datasets) < self._P_BALANCED  # (n_datasets,)

        # Mean n per dataset: used as fixed n for balanced panels and as the
        # total-budget basis for variable panels.  It is sampled conditionally
        # on m so total n grows with group count within the memory envelope.
        mean_n = self._sample_mean_group_n(rng, m).astype(float)

        # Active-group mask: (n_datasets, max_m)
        active = np.arange(self.cfg.max_m)[None, :] < m[:, None]

        # --- balanced path: broadcast single n to all active columns ---
        ns_bal = np.where(active, mean_n[:, None], 0.0)

        # --- variable path: Dirichlet-proportioned allocation ---
        alpha = np.exp(
            rng.uniform(np.log(self._ALPHA_LOW), np.log(self._ALPHA_HIGH), size=n_datasets)
        )  # (n_datasets,)
        # Gamma(α_i) draws; inactive groups zeroed before normalising so proportions
        # sum to 1 over active groups only.
        gamma_raw = rng.standard_gamma(
            np.where(active, alpha[:, None], 1.0)  # dummy shape=1 for inactive; zeroed next
        )  # (n_datasets, max_m)
        gamma_raw = np.where(active, gamma_raw, 0.0)
        props = gamma_raw / np.maximum(gamma_raw.sum(axis=1, keepdims=True), 1e-12)

        n_budget = np.clip(
            mean_n * m,
            m * self.cfg.min_n,
            np.minimum(m * self.cfg.max_n, self.cfg.max_n_total),
        )
        ns_var = np.round(props * n_budget[:, None]).clip(self.cfg.min_n, self.cfg.max_n)

        # --- merge regimes ---
        ns = np.where(is_balanced[:, None], ns_bal, ns_var).astype(int)

        if min_ng is not None:
            ns = np.maximum(ns, min_ng[:, None])

        effective_min_n = self.cfg.min_n if min_ng is None else int(np.max(min_ng))
        return self._mask_and_cap_ns(
            ns=ns,
            m=m,
            max_m=self.cfg.max_m,
            min_n=effective_min_n,
            max_n=self.cfg.max_n,
            max_n_total=self.cfg.max_n_total,
        )

    @staticmethod
    def _mask_and_cap_ns(
        ns: np.ndarray,
        m: np.ndarray,
        max_m: int,
        min_n: int,
        max_n: int,
        max_n_total: int,
    ) -> np.ndarray:
        idx = np.arange(max_m)
        active = idx[None, :] < m[:, None]
        ns = np.where(active, ns, 0)

        n_total = ns.sum(axis=1)
        n_total_min = m * min_n
        over = n_total > max_n_total
        if np.any(over):
            active_over = active[over]
            base = min_n * active_over.astype(int)
            extra = ns[over] - base
            target_extra = max_n_total - n_total_min[over]
            extra_total = extra.sum(axis=1)

            # smooth compression of extras to hit max_n_total without rejection sampling
            factor = target_extra / np.maximum(extra_total, 1)
            extra_f = extra * factor[:, None]
            extra_scaled = np.floor(extra_f).astype(int)

            cap_extra = max_n - min_n
            extra_scaled = np.clip(extra_scaled, 0, cap_extra)

            rem = target_extra - extra_scaled.sum(axis=1)
            if np.any(rem > 0):
                spare = cap_extra - extra_scaled
                residual = extra_f - extra_scaled
                residual = np.where((spare > 0) & active_over, residual, -1.0)

                order = np.argsort(-residual, axis=1)
                rank = np.empty_like(order)
                rows = np.arange(order.shape[0])[:, None]
                rank[rows, order] = np.arange(order.shape[1])[None, :]

                add = (rank < rem[:, None]).astype(int)
                add = np.minimum(add, spare)
                extra_scaled += add

            ns[over] = base + extra_scaled

        return ns

    def _gen_ns_slices(
        self,
        rng: np.random.Generator,
        n_datasets: int,
        d: np.ndarray,
        q: np.ndarray,
        m: np.ndarray,
    ) -> tuple[list[np.ndarray], list[int]]:
        """Pre-sample per-dataset group-size arrays and effective minimum group sizes.

        Returns (ns_slices, min_n_effs) where ns_slices[i] has shape (m[i],) and
        min_n_effs[i] is the per-dataset effective minimum group size (0 = use cfg.min_n).
        """
        if self.cfg.ds_type in ('sampled', 'real'):
            min_ng = np.full(n_datasets, self.cfg.min_n)
            if self.cfg.ds_type == 'sampled':
                min_within_df = getattr(self.cfg, 'min_within_df', 0)
                if min_within_df:
                    min_ng = np.maximum(self.cfg.min_n, q + min_within_df)

            # Emulator/Subsampler override ns internally based on source dataset constraints;
            # only req_m = len(ns_i) and req_n = sum(ns_i) survive as loose hints.
            # Draw req_n the same way the flat/scm path does: sample a per-group n
            # conditional on m and multiply by m.  This aligns the req_n scale with
            # what _gen_ns produces, so the Emulator receives a similar total-n
            # budget regardless of which sub-type mixed resolves to.
            n_hint_pg = np.maximum(self._sample_mean_group_n(rng, m), min_ng)
            n_hint = np.clip(
                n_hint_pg * m,
                m * min_ng,
                np.minimum(m * self.cfg.max_n, self.cfg.max_n_total),
            )
            ns_slices = [
                np.full(int(m[i]), int(n_hint[i]) // int(m[i]), dtype=int)
                for i in range(n_datasets)
            ]
            min_n_effs = (
                [int(min_ng[i]) for i in range(n_datasets)]
                if self.cfg.ds_type == 'sampled'
                else [0] * n_datasets
            )
            return ns_slices, min_n_effs
        else:
            # toy, flat, scm, mixed: ns is used directly by Synthesizer/Scammer/Emulator.
            # Enforce within-group df floor: n_g >= q + min_within_df so that ZtZ_g
            # has at least min_within_df residual df for per-group variance estimation.
            # Mirrors min_bg_df (between-group floor) but applied within each group.
            min_within_df = getattr(self.cfg, 'min_within_df', 0)
            min_ng = np.maximum(self.cfg.min_n, q + min_within_df) if min_within_df else None
            ns = self._gen_ns(rng, n_datasets, m, min_ng=min_ng)
            ns_slices = [ns[i][: m[i]] for i in range(n_datasets)]
            min_n_effs = (
                [int(min_ng[i]) for i in range(n_datasets)]
                if min_ng is not None
                else [0] * n_datasets
            )
            return ns_slices, min_n_effs

    @staticmethod
    def _gen_dataset(
        cfg: argparse.Namespace,
        seedseq: np.random.SeedSequence,
        d: int,
        q: int,
        ns: np.ndarray,
        min_n_eff: int = 0,  # per-dataset effective min_n (from min_within_df); 0 = use cfg.min_n
    ) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seedseq)

        # sample prior
        likelihood_family = cfg.likelihood_family
        hyperparams = hypersample(rng, d, q, likelihood_family=likelihood_family)
        prior = Prior(rng, hyperparams)

        # instantiate design
        ds_type = cfg.ds_type
        if ds_type == 'mixed':
            ds_type = rng.choice(['flat', 'sampled', 'scm'])

        if ds_type == 'real':
            subsampler = Subsampler(
                rng,
                source=cfg.source,
                likelihood_family=likelihood_family,
                min_m=cfg.min_m,
                min_n=cfg.min_n,
                max_n=cfg.max_n,
            )
            obs = subsampler.sample(d, ns)

            # bambi-default hyperparameters
            m = len(obs['ns'])
            n = len(obs['y'])
            hyperparams = bambi_default_priors(d, q, likelihood_family)

            # NaN placeholders for ground-truth parameters
            out = {
                'ffx': np.full(d, np.nan),
                'sigma_rfx': np.full(q, np.nan),
                'corr_rfx': np.full((q, q), np.nan),
                'rfx': np.full((m, q), np.nan),
                **hyperparams,
                'y': obs['y'],
                'X': obs['X'],
                'groups': obs['groups'],
                'm': np.array(m),
                'n': np.array(n),
                'ns': obs['ns'],
                'd': np.array(d),
                'q': np.array(q),
                'sd_y': obs['sd_y'],
                'source': obs['source'],
            }
            if has_sigma_eps(likelihood_family):
                out['sigma_eps'] = np.array(np.nan)
                out['r_squared'] = np.array(np.nan)
            return out

        if ds_type in ['toy', 'flat']:
            design = Synthesizer(rng, toy=(ds_type == 'toy'))
        elif ds_type == 'scm':
            design = Scammer(rng)
        elif ds_type == 'sampled':
            min_bg_df = getattr(cfg, 'min_bg_df', 0)
            design = Emulator(
                rng,
                source=cfg.source,
                use_sgld=getattr(cfg, 'sgld', False),
                min_m=max(
                    cfg.min_m, d + min_bg_df
                ),  # ensure m >= d+min_bg_df for GLS identifiability
                min_n=max(cfg.min_n, min_n_eff),  # respect per-dataset min_within_df floor
                max_n=cfg.max_n,
            )
        else:
            raise NotImplementedError(f'design sampler type {ds_type} is not implemented')

        # sample from simulator
        sim = Simulator(rng, prior, design, ns)
        return sim.sample()

    def _gen_batch(
        self,
        n_datasets: int,
        mini_batch_size: int,
        partition: str,
        epoch: int = 0,
    ) -> list[dict[str, np.ndarray]]:
        """Generate list of n_datasets keeping m, d, q constant per mini-batch."""
        main_seed = _generation_seed(partition, epoch)
        rng = np.random.default_rng(main_seed)
        seedseqs = np.random.SeedSequence(main_seed).spawn(n_datasets)
        desc = f'{epoch:02d}/{self.cfg.epochs:02d}' if partition == 'train' else ''

        d, q, m = self._gen_dims(rng, n_datasets, mini_batch_size, partition=partition)
        ns_slices, min_n_effs = self._gen_ns_slices(rng, n_datasets, d, q, m)

        min_bg_df = getattr(self.cfg, 'min_bg_df', 0)
        _max_retries = 20

        if getattr(self.cfg, 'loop', False) or self.cfg.ds_type in ('scm', 'mixed'):
            datasets = []
            for i in tqdm(range(n_datasets), desc=desc):
                # If min_bg_df is set, retry until m − d >= min_bg_df.  Trimming X
                # while keeping Y intact creates mismatched ground truth (dropped
                # predictors inflate sigma_eps), so we redraw instead.
                retry_seeds = seedseqs[i].spawn(_max_retries)
                for attempt in range(_max_retries + 1):
                    seed = seedseqs[i] if attempt == 0 else retry_seeds[attempt - 1]
                    dataset = self._gen_dataset(
                        self.cfg,
                        seed,
                        d[i],
                        q[i],
                        ns_slices[i],
                        min_n_eff=min_n_effs[i],
                    )
                    m_i = int(dataset['ns'].shape[0])
                    d_i = int(dataset['d'])
                    if min_bg_df == 0 or m_i - d_i >= min_bg_df:
                        break
                datasets.append(dataset)
        else:
            datasets = Parallel(n_jobs=-1, backend='loky', batch_size='auto')(
                delayed(Generator._gen_dataset)(
                    self.cfg,
                    seedseqs[i],
                    d[i],
                    q[i],
                    ns_slices[i],
                    min_n_effs[i],
                )
                for i in tqdm(range(n_datasets), desc=desc)
            )
            # joblib returns list[Any], so for type safety we cast it
            datasets = cast(list[dict[str, np.ndarray]], datasets)

        # Enforce min_bg_df for q (trimming q is safe: rfx are zero-mean latents
        # that don't create Y-X mismatch the way dropping X columns would).
        if min_bg_df > 0:
            datasets = [Generator._clamp_q(ds, min_bg_df) for ds in datasets]

        return datasets

    @staticmethod
    def _clamp_q(ds: dict[str, np.ndarray], min_bg_df: int) -> dict[str, np.ndarray]:
        """Reduce q so that q(q+1)/2 + min_bg_df <= m (Ψ identifiability).

        Handles cases where the Emulator returned fewer groups than requested,
        causing m to fall below the identifiability floor for the current q.
        Trimming q is safe because rfx are zero-mean latents: dropping rfx
        columns does not create a Y-X mismatch the way dropping X columns would
        (the residuals absorb the dropped rfx variance symmetrically, without
        systematically inflating sigma_eps).  d is left unchanged since
        fixed-effect estimation pools over all n observations, not group means.

        The largest feasible q satisfies q(q+1)/2 <= m − min_bg_df, solved via
        the positive root of the quadratic: q* = floor((√(1+8k)−1)/2), k = m−min_bg_df.
        """
        m = int(ds['ns'].shape[0])
        q = int(ds['q'])
        k = max(0, m - min_bg_df)
        q_max_feasible = max(1, int(np.floor((np.sqrt(1 + 8 * k) - 1) / 2)))
        if q_max_feasible >= q:
            return ds
        q_new = q_max_feasible
        ds = dict(ds)
        ds['q'] = np.array(q_new)
        ds['rfx'] = ds['rfx'][:, :q_new]
        ds['sigma_rfx'] = ds['sigma_rfx'][:q_new]
        ds['corr_rfx'] = ds['corr_rfx'][:q_new, :q_new]
        return ds

    @staticmethod
    def _cast_compact_types(batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for key, value in batch.items():
            if (
                isinstance(value, np.ndarray)
                and value.dtype.kind == 'f'
                and value.dtype != np.float32
            ):
                out[key] = value.astype(np.float32)
            elif (
                isinstance(value, np.ndarray)
                and value.dtype.kind in ('i', 'u')
                and value.dtype.itemsize > np.dtype(np.int32).itemsize
            ):
                lo, hi = np.iinfo(np.int32).min, np.iinfo(np.int32).max
                v_min = value.min()
                v_max = value.max()
                if lo <= v_min and v_max <= hi:
                    out[key] = value.astype(np.int32)
                else:
                    out[key] = value
            else:
                out[key] = value
        return out

    def save_config(self):
        """Save generation config to dataset directory for reproducibility."""
        dataset_dir = self.outdir / self.cfg.data_id
        dataset_dir.mkdir(parents=True, exist_ok=True)

        # Save full resolved config (excluding runtime-only params)
        cfg_dict = vars(self.cfg).copy()
        # Remove runtime-only values that shouldn't be persisted
        for key in ['partition', 'begin', 'epochs', 'loop']:
            cfg_dict.pop(key, None)

        config_path = dataset_dir / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(cfg_dict, f, sort_keys=False, default_flow_style=False)
        logger.info(f'Saved config to {config_path}')

    def _save_batch(
        self, partition: str, n_datasets: int, mini_batch_size: int, epoch: int = 0
    ) -> None:
        """Generate one batch, aggregate, compact-cast, and save to disk."""
        datasets = self._gen_batch(
            n_datasets=n_datasets,
            mini_batch_size=mini_batch_size,
            partition=partition,
            epoch=epoch,
        )
        datasets = aggregate(datasets)
        datasets = self._cast_compact_types(datasets)
        dataset_dir = self.outdir / self.cfg.data_id
        dataset_dir.mkdir(parents=True, exist_ok=True)
        fn = dataset_dir / dataset_filename(partition, epoch)
        np.savez_compressed(fn, **datasets, allow_pickle=True)
        logger.info(f'Saved {partition} set to {fn}')

    def gen_test(self):
        logger.info('Generating test set...')
        self._save_batch('test', self.cfg.bs_test, mini_batch_size=1)

    def gen_valid(self):
        logger.info('Generating validation set...')
        self._save_batch('valid', self.cfg.bs_valid, mini_batch_size=1)

    def gen_train(self):
        if self.cfg.begin <= 0:
            raise ValueError('starting training partition must be a positive integer')
        if self.cfg.begin > self.cfg.epochs:
            raise ValueError('starting epoch larger than goal epoch')
        logger.info(
            f'Generating {self.cfg.epochs} training partitions of {self.cfg.bs_train} datasets each...'
        )
        for epoch in range(self.cfg.begin, self.cfg.epochs + 1):
            self._save_batch('train', self.cfg.bs_train, self.cfg.bs_mini, epoch=epoch)

    @property
    def info(self) -> str:
        cfg = self.cfg
        epoch_range = f'{cfg.begin}-{cfg.epochs}' if cfg.partition in ['train', 'all'] else 'n/a'
        return f"""
====================
data id:    {cfg.data_id}
likelihood: {LIKELIHOOD_FAMILIES[cfg.likelihood_family]}
ds type:    {cfg.ds_type}
partition:  {cfg.partition}
epochs:     {epoch_range}
d:          {cfg.min_d}-{cfg.max_d}
q:          1-{cfg.max_q}
m:          {cfg.min_m}-{self.max_m_feasible}
n:          {cfg.min_n}-{cfg.max_n}
n_total:    <={cfg.max_n_total}
bs_train:   {cfg.bs_train}
bs_valid:   {cfg.bs_valid}
bs_test:    {cfg.bs_test}
===================="""

    def go(self):
        self.save_config()
        partition = self.cfg.partition
        if partition == 'test':
            self.gen_test()
        elif partition == 'valid':
            self.gen_valid()
        elif partition == 'train':
            self.gen_train()
        elif partition == 'eval':
            self.gen_valid()
            self.gen_test()
        elif partition == 'all':
            self.gen_valid()
            self.gen_test()
            self.gen_train()
        else:
            raise NotImplementedError(
                f'the partition type must be in [train, valid, test], but is {partition}'
            )


# -----------------------------------------------------------------------------
def main() -> None:
    cfg = setup()
    generator = Generator(cfg)
    print(generator.info)
    generator.go()


if __name__ == '__main__':
    main()
