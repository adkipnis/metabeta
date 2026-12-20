import os

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import random
import time
import logging
import argparse
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import wandb
import schedulefree

from metabeta.utils.logger import setup_logging
from metabeta.utils.device import set_device
from metabeta.utils.names import dataset_filename, run_name
from metabeta.utils.constants import LIKELIHOOD_FAMILIES
from metabeta.utils.sampling import set_seed
from metabeta.utils.config import (
    model_from_yaml,
    ApproximatorConfig,
    assimilate_config,
    load_data_config,
)
from metabeta.utils.templates import (
    setup_config_parser,
    generate_training_config,
    save_config_to_checkpoint,
    CLI_ONLY_PARAMS,
)
from metabeta.utils.dataloader import Dataloader, to_device
from metabeta.utils.fits import fit_path
from metabeta.utils.preprocessing import rescale_data
from metabeta.utils.evaluation import (
    SUMMARY_SUFFIX,
    EvaluationSummary,
    dict_mean,
)
from metabeta.utils.results import Proposal, concat_proposals_batch
from metabeta.models.approximator import Approximator
from metabeta.posthoc.importance import ImportanceSampler
from metabeta.evaluation.summary import get_summary, summary_table
from metabeta.evaluation.predictive import get_posterior_predictive, posterior_predictive_nll
from metabeta.plotting import (
    plot_recovery,
    plot_coverage,
    plot_sbc,
)

logger = logging.getLogger('train.py')


# fmt: off
def setup() -> argparse.Namespace:
    """Parse command line arguments.

    Usage modes
    -----------
    Fresh start (template-based):
        python train.py --size small --family 0 --ds_type toy

        Generates config from size/family/ds_type presets. The checkpoint
        directory name is derived from the config (e.g. normal_dsmall-n-toy_msmall_s42).
        Model architecture is loaded from configs/models/{model_id}.yaml, which
        defaults to the same value as --size but can be overridden with --model_id.

    Continue from checkpoint config:
        python train.py --config path/to/checkpoint/config.yaml --load_latest

        Loads the full config from a saved YAML. Explicit CLI args (e.g. --max_epochs)
        override the YAML values. Use --load_latest to resume from the most recent
        saved weights, or --load_best to resume from the best validation checkpoint.

    Override individual fields:
        python train.py --size tiny --family 0 --ds_type toy --lr 1e-4 --bs 64

        Any training hyperparameter can be overridden on top of both template-based
        configs and loaded YAML configs.

    Decouple model and data size:
        python train.py --size small --model_id large

        Uses small-size data dimensions but loads the large model architecture.
    """
    parser = argparse.ArgumentParser(
        argument_default=argparse.SUPPRESS,
        epilog='Advanced options (max_grad_norm, rescale, save_latest, save_best) can be set via --config.',
    )

    # Template-based config generation (primary interface)
    parser.add_argument('--size', type=str, default='tiny', help='Size preset: tiny|small|medium|large|huge')
    parser.add_argument('--family', type=int, default=0, help='Likelihood family: 0=normal, 1=bernoulli, 2=poisson')
    parser.add_argument('--ds_type', type=str, default='toy', help='Training dataset type: toy|flat|scm|mixed|sampled|observed')
    parser.add_argument('--valid_ds_type', type=str, default='toy', help='Validation dataset type: toy|flat|scm|mixed|sampled|observed')

    # Alternative: load config from a saved YAML (e.g. a checkpoint config.yaml)
    parser.add_argument('--config', type=str, help='Path to a saved config.yaml; explicit CLI args override its values')
    parser.add_argument('--data_id', type=str, help='Training dataset ID (subfolder name under outputs/data/)')
    parser.add_argument('--data_id_valid', type=str, help='Validation dataset ID (defaults to data_id with valid_ds_type suffix)')
    parser.add_argument('--model_id', type=str, help='Model architecture ID; loads configs/models/{model_id}.yaml (defaults to --size)')

    # CLI-only runtime params (never written to config.yaml)
    parser.add_argument('--device', type=str, default='cpu', help='Compute device: cpu|cuda')
    parser.add_argument('--wandb', action=argparse.BooleanOptionalAction, default=False, help='Log metrics to Weights & Biases')
    parser.add_argument('--wandb_suffix', type=str, default='', help='Suffix for WandB project name')
    parser.add_argument('--seed', type=int, default=42, help='Global random seed')
    parser.add_argument('--verbosity', type=int, default=1, help='Logging verbosity level')

    # Training hyperparameters (override template or loaded YAML)
    parser.add_argument('-e', '--max_epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--bs', type=int, help='Batch size (number of datasets per step, default = 32)')
    parser.add_argument('--lr', type=float, help='Learning rate')
    parser.add_argument('--accum_steps', type=int, help='Gradient accumulation steps; effective batch size = bs × accum_steps (default = 1)')
    parser.add_argument('--loss_type', type=str, help='Loss type: forward|backward|mixed|predictive (default = forward)')
    parser.add_argument('--n_loss_samples', type=int, help='Posterior samples for backward KL and predictive NLL loss modes (default = 64)')
    parser.add_argument('--pred_nll_weight', type=float, help='Weight for predictive NLL auxiliary term when loss_type=predictive (default = 0.1)')
    parser.add_argument('--kl_mix_weight', type=float, help='Backward KL coefficient in mixed loss: total = fkl + kl_mix_weight * alpha * bkl (default = 0.05)')
    parser.add_argument('--n_samples', type=int, help='Posterior samples drawn per evaluation dataset (default = 512)')
    parser.add_argument('--patience', type=int, help='Early stopping patience in epochs; 0 = disabled (default = 0)')
    parser.add_argument('--valid_interval', type=int, help='Run validation loss every N epochs (default = 5)')
    parser.add_argument('--sample_interval', type=int, help='Run full posterior evaluation every N epochs (default = 25)')
    parser.add_argument('--cores', type=int, help='CPU thread count passed to torch.set_num_threads (default = 8)')
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction, help='Compile model with torch.compile (default = False)')
    parser.add_argument('--reproducible', action=argparse.BooleanOptionalAction, help='Enable deterministic algorithms for reproducibility (default = True)')
    parser.add_argument('--permute', action=argparse.BooleanOptionalAction, help='Permute feature columns per epoch during training (default = False)')

    # Evaluation settings
    parser.add_argument('--plot', action=argparse.BooleanOptionalAction, help='Generate evaluation plots after each epoch')
    parser.add_argument('--skip_ref', action=argparse.BooleanOptionalAction, help='Skip the pre-training reference evaluation (valid + sample at epoch 0)')
    parser.add_argument('--live_compute', action=argparse.BooleanOptionalAction, default=False, help='Recompute analytical fits live, ignoring precomputed stats in the dataset')

    # Saving & loading
    parser.add_argument('--r_tag', type=str, help='Run tag suffix appended to the checkpoint directory name')
    parser.add_argument('--load_latest', action=argparse.BooleanOptionalAction, help='Resume training from latest.pt in the checkpoint directory')
    parser.add_argument('--load_best', action=argparse.BooleanOptionalAction, help='Resume training from best.pt in the checkpoint directory')
    return setup_config_parser(parser, generate_training_config, 'Train neural approximators.')
# fmt: on


def _coerce_rng_state_byte_tensor(state: object) -> torch.Tensor:
    """Normalize serialized RNG state to the CPU ByteTensor format PyTorch expects."""
    if isinstance(state, torch.Tensor):
        return state.detach().to(device='cpu', dtype=torch.uint8)
    if isinstance(state, np.ndarray):
        return torch.as_tensor(state, dtype=torch.uint8, device='cpu')
    if isinstance(state, (bytes, bytearray)):
        return torch.tensor(list(state), dtype=torch.uint8)
    return torch.tensor(state, dtype=torch.uint8)


def _coerce_cuda_rng_states(states: object) -> list[torch.Tensor]:
    """Normalize serialized per-device CUDA RNG states for torch.cuda.set_rng_state_all()."""
    if isinstance(states, torch.Tensor | np.ndarray | bytes | bytearray):
        return [_coerce_rng_state_byte_tensor(states)]
    return [_coerce_rng_state_byte_tensor(state) for state in states]


# -----------------------------------------------------------------------------
class EarlyStopping:
    def __init__(self, patience: int = 0) -> None:
        self.patience = patience
        self.counter = 0
        self.stop = False

    def update(self, improved: bool) -> None:
        if improved:
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True


# -----------------------------------------------------------------------------
class Trainer:
    def __init__(self, cfg: argparse.Namespace) -> None:
        self.cfg = cfg
        self.dir = Path(__file__).resolve().parent

        if cfg.reproducible:
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic = True
        set_seed(cfg.seed)

        # misc setup
        self.device = set_device(self.cfg.device)
        torch.set_num_threads(cfg.cores)

        # init data, model and optimizer
        self._init_data()
        self._init_model()
        self.model.live_compute_fits = getattr(self.cfg, 'live_compute', False)
        self._valid_stats_cache: list[dict] = []
        if self.model.analytical_context:
            self._precompute_valid_stats()

        # checkpoint dir
        self.timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
        self.run_name = run_name(vars(self.cfg))
        self.ckpt_dir = Path(self.dir, '..', 'outputs', 'checkpoints', self.run_name)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Save resolved config to checkpoint dir for reproducibility
        save_config_to_checkpoint(vars(self.cfg), self.ckpt_dir)

        # plot dir
        self.plot_dir = None
        if getattr(self.cfg, 'plot', False):
            self.plot_dir = Path(self.dir, '..', 'outputs', 'plots', self.run_name)
            self.plot_dir.mkdir(parents=True, exist_ok=True)

        # tracking & logging
        self.current_epoch = 0
        self.best_nrmse = float('inf')
        self.best_median_nll = float('inf')
        self.best_epoch = 0
        self.global_step = 0
        self.wandb_run = None
        self.wandb_run_id = None
        self.stopper = EarlyStopping(self.cfg.patience) if self.cfg.patience > 0 else None
        if self.stopper is not None and not getattr(self.cfg, 'save_best', True):
            logger.warning('early stopping enabled without saving best checkpoints!')

    def _init_data(self) -> None:
        self.data_cfg_train = load_data_config(self.cfg.data_id)
        assimilate_config(self.cfg, self.data_cfg_train)

        self.cfg.data_id_valid = getattr(self.cfg, 'data_id_valid', self.cfg.data_id)
        self.data_cfg_valid = load_data_config(self.cfg.data_id_valid)

        self.dl_valid = self._get_data_loader('valid', batch_size=8)

    def _get_data_loader(
        self, partition: str, epoch: int = 0, batch_size: int | None = None
    ) -> Dataloader:
        data_cfg = self.data_cfg_train if partition == 'train' else self.data_cfg_valid
        data_fname = dataset_filename(partition, epoch)
        data_subdir = data_cfg['data_id']
        data_path = Path(self.dir, '..', 'outputs', 'data', data_subdir, data_fname)
        sortish = batch_size is not None
        do_permute = getattr(self.cfg, 'permute', False) and partition == 'train'
        return Dataloader(
            data_path,
            batch_size=batch_size,
            sortish=sortish,
            shuffle=partition == 'train',
            permute=do_permute,
            permute_seed=epoch,
            bucket_mult=50,
            sort_seed=epoch,
            max_d=data_cfg.get('max_d'),
            max_q=data_cfg.get('max_q'),
        )

    def _init_model(self) -> None:
        if hasattr(self.cfg, 'model_cfg'):
            assert isinstance(self.cfg.model_cfg, ApproximatorConfig), 'wrong model cfg class'
            self.model_cfg = self.cfg.model_cfg
        else:
            model_cfg_path = Path(self.dir, '..', 'configs', 'models', f'{self.cfg.model_id}.yaml')
            self.model_cfg = model_from_yaml(
                model_cfg_path,
                d_ffx=self.cfg.max_d,
                d_rfx=self.cfg.max_q,
                likelihood_family=self.cfg.likelihood_family,
            )

        if analytical_refinement := getattr(self.cfg, 'analytical_refinement', None):
            self.model_cfg = self.model_cfg.model_copy(
                update={'analytical_refinement': analytical_refinement}
            )

        # init model
        self.model = Approximator(self.model_cfg).to(self.device)
        if self.cfg.compile and self.device.type == 'cuda':
            self.model.compile()

        # init optimizer
        self.optimizer = schedulefree.AdamWScheduleFree(self.model.parameters(), lr=self.cfg.lr)

    @torch.no_grad()
    def _precompute_valid_stats(self) -> None:
        """Precompute GLMM statistics for all validation batches.

        GLMM outputs depend only on the data, not on model parameters, so they
        are identical every epoch.  Computing them once and caching avoids
        redundant MAP/EB solves on the (fixed) validation set.  Stats are stored
        on the training device so injection into each batch is copy-free.
        """
        for batch in self.dl_valid:
            batch = to_device(batch, self.device)
            if 'stats' in batch and not self.model.live_compute_fits:
                self._valid_stats_cache.append(batch['stats'])
            else:
                self._valid_stats_cache.append(self.model._data_statistics(batch))

    def _init_wandb(self) -> None:
        output_dir = Path(self.dir, '..', 'outputs')
        output_dir.mkdir(parents=True, exist_ok=True)
        project = 'metabeta'
        if suffix := getattr(self.cfg, 'wandb_suffix', ''):
            project += f'-{suffix}'
        init_kwargs = dict(
            project=project,
            name=self.run_name,
            config=vars(self.cfg),
            dir=output_dir,
            id=self.wandb_run_id,
            resume='must' if self.wandb_run_id is not None else None,
        )
        try:
            self.wandb_run = wandb.init(**init_kwargs)
        except wandb.errors.UsageError:
            print(f'WARNING: Could not resume wandb run {self.wandb_run_id!r}; starting a new run.')
            init_kwargs.update(id=None, resume=None)
            self.wandb_run = wandb.init(**init_kwargs)
        wandb.config.update(
            {'data_cfg': self.data_cfg_train, 'model_cfg': self.model_cfg.to_dict()}
        )
        wandb.define_metric('train/loss_step', step_metric='step/global')
        wandb.define_metric('train/grad_norm', step_metric='step/global')
        wandb.define_metric('train/loss_epoch', step_metric='step/epoch')
        wandb.define_metric('valid/loss_epoch', step_metric='step/epoch')
        wandb.define_metric('valid/mean_nrmse_epoch', step_metric='step/epoch')
        wandb.define_metric('valid/mean_eace_epoch', step_metric='step/epoch')
        wandb.define_metric('valid/median_nll_epoch', step_metric='step/epoch')
        for _metric in ('mean_nrmse', 'mean_eace', 'median_nll'):
            wandb.define_metric(f'ref/nuts/{_metric}', step_metric='step/epoch')

    def close(self) -> None:
        if self.wandb_run is not None:
            wandb.finish()

    def _log_fit_reference(self) -> None:
        """Load NUTS valid summary from cache; print it and optionally log to WandB."""
        data_dir = Path(self.dir, '..', 'outputs', 'data', self.cfg.data_id_valid)
        fit_file = fit_path(data_dir / 'valid.npz', 'nuts')
        cache_path = data_dir / f'summary_valid_nuts{SUMMARY_SUFFIX}'
        cache_cmd = f'uv run python metabeta/evaluation/cache.py --data_id {self.cfg.data_id_valid} --partition valid'

        if not cache_path.exists():
            logger.warning(
                'NUTS reference cache not found: %s\n  Build it with: %s',
                cache_path,
                cache_cmd,
            )
            return

        ref_mtime = fit_file.stat().st_mtime if fit_file.exists() else 0.0
        if cache_path.stat().st_mtime < ref_mtime:
            logger.warning(
                'NUTS reference cache is stale (older than %s).\n  Refresh it with: %s',
                fit_file.name,
                cache_cmd,
            )
            return

        try:
            ref_summary = EvaluationSummary.load(cache_path)
        except Exception as e:
            logger.warning(
                'Could not load NUTS reference cache (%s).\n  Rebuild with: %s',
                e,
                cache_cmd,
            )
            return

        table = summary_table(ref_summary, self.cfg.likelihood_family)
        print(f'\nNUTS reference (validation):\n{table}')

        if self.wandb_run is not None:
            mean_nrmse, mean_eace, median_nll = self.get_tracking_metrics(ref_summary)
            wandb.log(
                {
                    'ref/nuts/table': wandb.Html(f'<pre>{table}</pre>'),
                    'ref/nuts/mean_nrmse': float(mean_nrmse),
                    'ref/nuts/mean_eace': float(mean_eace),
                    'ref/nuts/median_nll': float(median_nll),
                    'step/epoch': 0,
                }
            )

    def save(self, prefix: str = 'latest') -> None:
        path = Path(self.ckpt_dir, prefix + '.pt')
        payload = {
            'timestamp': self.timestamp,
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'best_epoch': self.best_epoch,
            'best_nrmse': self.best_nrmse,
            'best_median_nll': self.best_median_nll,
            'trainer_cfg': {k: v for k, v in vars(self.cfg).items() if k not in CLI_ONLY_PARAMS},
            'data_cfg': self.data_cfg_train.copy(),
            'model_cfg': self.model_cfg.to_dict(),
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'wandb_run_id': self.wandb_run.id if self.wandb_run is not None else None,
            'rng_torch': torch.get_rng_state(),
            'rng_torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'rng_numpy': np.random.get_state(),
            'rng_python': random.getstate(),
        }
        tmp_path = path.with_suffix(path.suffix + '.tmp')
        torch.save(payload, tmp_path)
        tmp_path.replace(path)
        logger.debug(f'Saved checkpoint to {path}')

    def load(self, prefix: str = 'latest') -> int:
        path = Path(self.ckpt_dir, prefix + '.pt')
        assert path.exists(), f'checkpoint not found: {path}'
        # Checkpoints store optimizer state and RNG snapshots, so use the full
        # loader for trusted local resume files.
        payload = torch.load(path, map_location=self.device, weights_only=False)

        # compare configs
        if self.data_cfg_train != payload['data_cfg']:
            logger.warning('data config mismatch between current and checkpoint')
        if self.model_cfg.to_dict() != payload['model_cfg']:
            logger.warning('model config mismatch between current and checkpoint')

        # load states
        self.model.load_state_dict(payload['model_state'])
        self.optimizer.load_state_dict(payload['optimizer_state'])
        self.timestamp = payload['timestamp']
        self.global_step = payload.get('global_step', 0)
        self.best_epoch = payload['best_epoch']
        self.best_nrmse = payload['best_nrmse']
        self.best_median_nll = payload['best_median_nll']
        self.wandb_run_id = payload.get('wandb_run_id')

        # restore RNG states for reproducibility
        if 'rng_torch' in payload:
            torch.set_rng_state(_coerce_rng_state_byte_tensor(payload['rng_torch']))
        if payload.get('rng_torch_cuda') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(_coerce_cuda_rng_states(payload['rng_torch_cuda']))
        if 'rng_numpy' in payload:
            np.random.set_state(payload['rng_numpy'])
        if 'rng_python' in payload:
            random.setstate(payload['rng_python'])

        return int(payload.get('epoch', 0))  # last completed epoch

    def get_tracking_metrics(self, eval_summary: EvaluationSummary) -> tuple[float, float, float]:
        mean_nrmse = dict_mean(eval_summary.aggregated.nrmse)
        mean_eace = dict_mean(eval_summary.aggregated.eace)
        median_nll = eval_summary.per_dataset.mloonll or 0.0
        return mean_nrmse, mean_eace, median_nll

    @property
    def info(self) -> str:
        precision = {torch.float32: 32.0, torch.float64: 64.0}
        if self.model.dtype in precision:
            p = precision[self.model.dtype]
        else:
            raise ValueError(f'model has unknown dtype {self.model.dtype}')
        return f"""
====================
data id:    {self.cfg.data_id}
valid id:   {self.cfg.data_id_valid}
model id:   {self.cfg.model_id}
likelihood: {LIKELIHOOD_FAMILIES[self.cfg.likelihood_family]}
# params:   {self.model.n_params}
size [mb]:  {self.model.n_params * (p / 8.0) * 1e-6:.3f}
seed:       {self.cfg.seed}
device:     {self.cfg.device}
compiled:   {self.cfg.compile and self.model.device.type == 'cuda'}
loss type:  {self.cfg.loss_type}
lr:         {self.cfg.lr}
batch size: {self.cfg.bs}{f' × {self.cfg.accum_steps} = {self.cfg.bs * self.cfg.accum_steps} (effective)' if self.cfg.accum_steps > 1 else ''}
===================="""

    def loss(
        self,
        batch: dict[str, torch.Tensor],
        summaries: tuple[torch.Tensor, torch.Tensor] | None = None,
        mode: str = '',
    ) -> torch.Tensor:
        if not mode:
            mode = self.cfg.loss_type

        m = batch['m']  # number of groups
        mask = batch['mask_m']  # group mask
        if mode == 'backward':
            m = m.unsqueeze(-1)
            mask = mask.unsqueeze(-1)

        # precompute summaries
        if summaries is None:
            summaries = self.model.summarize(batch)

        # forward KL loss
        if mode == 'forward':
            log_probs = self.model.forward(batch, summaries)
            lq_g = log_probs['global']
            lq_l = log_probs['local'] * mask
            lq = lq_g + lq_l.sum(1) / m
            return -lq.mean()

        # backward KL loss (globals-only for Normal; joint for other families)
        # TODO: runs trained with this loss before the 2026-07-28 CouplingFlow.sample()
        # log-det sign fix consumed a corrupted lq (proposal log-prob off by -2*log|det|),
        # i.e. a biased objective - re-evaluate any pre-fix conclusions about this mode.
        elif mode == 'backward':
            proposal = self.model.backward(
                batch, summaries, n_samples=getattr(self.cfg, 'n_loss_samples', 64)
            )
            lf = self.cfg.likelihood_family
            if lf == 0:
                # Analytic marginal likelihood: gradient flows only through global flow,
                # avoiding rfx-sample noise that obscures sigma_rfx overdispersion signal.
                lq_g, _ = proposal.log_probs
                ll, lp = ImportanceSampler(
                    batch, marginal=True, likelihood_family=lf
                ).unnormalized_posterior(proposal)
                return (lq_g - lp - ll).mean()
            else:
                lq_g, lq_l = proposal.log_probs
                lq_l = lq_l * mask
                lq = lq_g + lq_l.sum(1) / m
                ll, lp = ImportanceSampler(batch, likelihood_family=lf).unnormalized_posterior(
                    proposal
                )
                return (lq - lp - ll).mean()

        # mixed KL loss
        # TODO: inherits the pre-2026-07-28 contamination via its backward term (see above);
        # pre-fix results for this mode should also be re-evaluated.
        elif mode == 'mixed':
            fkl = self.loss(batch, summaries, mode='forward')
            bkl = self.loss(batch, summaries, mode='backward')
            w = getattr(self.cfg, 'kl_mix_weight', 0.05)
            alpha = (fkl.detach().abs() / (bkl.detach().abs() + 1e-8)).clamp(max=1.0)
            return fkl + w * alpha * bkl

        # forward KL + predictive NLL auxiliary (globals detached: posterior_g trained by L_fkl)
        elif mode == 'predictive':
            fkl = self.loss(batch, summaries, mode='forward')
            proposal = self.model.backward(
                batch,
                summaries,
                n_samples=getattr(self.cfg, 'n_loss_samples', 64),
                detach_global=True,
            )
            pp = get_posterior_predictive(proposal, batch, self.cfg.likelihood_family)
            L_pred = posterior_predictive_nll(pp, batch, w=proposal.weights).mean()
            pred_nll_weight = getattr(self.cfg, 'pred_nll_weight', 0.1)
            return fkl + pred_nll_weight * L_pred

        else:
            raise ValueError(f'unknown loss type: {mode}')

    def train(self) -> float:
        dl_train = self._get_data_loader('train', self.current_epoch, batch_size=self.cfg.bs)
        n_batches = len(dl_train)
        accum_steps = self.cfg.accum_steps
        iterator = tqdm(
            dl_train,
            desc=f'Epoch {self.current_epoch:02d}/{self.cfg.max_epochs:02d} [T]',
        )
        loss_train = running_sum = 0.0
        self.model.train()
        self.optimizer.train()
        self.optimizer.zero_grad(set_to_none=True)
        # size of the final (possibly partial) accumulation window
        trailing = n_batches % accum_steps or accum_steps  # accum_steps when evenly divisible
        for i, batch in enumerate(iterator):
            batch = to_device(batch, self.device)
            is_step = (i + 1) % accum_steps == 0 or i == n_batches - 1
            # trailing window: correct divisor so its effective lr matches full windows
            in_trailing = i >= n_batches - trailing
            window_size = trailing if in_trailing else accum_steps
            raw_loss = self.loss(batch)
            (raw_loss / window_size).backward()

            # write loss (track unscaled value so it's comparable to valid loss)
            running_sum += raw_loss.item()
            loss_train = running_sum / (i + 1)
            iterator.set_postfix_str(f'Loss: {loss_train:.3f}')

            # optimizer step at accumulation boundary or end of epoch
            if is_step:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.max_grad_norm
                )
                step_taken = torch.isfinite(grad_norm)
                if step_taken:
                    self.optimizer.step()
                    self.global_step += 1
                self.optimizer.zero_grad(set_to_none=True)
                if self.wandb_run is not None:
                    wandb.log(
                        {
                            'train/loss_step': float(loss_train),
                            'train/grad_norm': float(grad_norm),
                            'train/step_skipped': int(not step_taken),
                            'step/global': self.global_step,
                        }
                    )
        return float(loss_train)

    @torch.no_grad()
    def valid(self) -> float:
        iterator = tqdm(
            self.dl_valid,
            desc=f'Epoch {self.current_epoch:02d}/{self.cfg.max_epochs:02d} [V]',
        )
        loss_valid = total_weighted_loss = 0.0
        total_count = 0
        self.model.eval()
        self.optimizer.eval()
        for i, batch in enumerate(iterator):
            batch = to_device(batch, self.device)
            cached = self._valid_stats_cache[i] if self._valid_stats_cache else None
            summaries = self.model.summarize(batch, stats=cached)
            loss = self.loss(batch, summaries=summaries)
            batch_size = batch['X'].shape[0]
            total_weighted_loss += loss.item() * batch_size
            total_count += batch_size
            loss_valid = total_weighted_loss / max(total_count, 1)
            iterator.set_postfix_str(f'Loss: {loss_valid:.3f}')
        return float(loss_valid)

    @torch.no_grad()
    def sample(self) -> EvaluationSummary:
        iterator = tqdm(
            self.dl_valid,
            desc=f'Epoch {self.current_epoch:02d}/{self.cfg.max_epochs:02d} [S]',
        )
        self.model.eval()
        self.optimizer.eval()
        proposals = []
        n_datasets = 0
        t0 = time.perf_counter()
        for i, batch in enumerate(iterator):
            batch = to_device(batch, self.device)
            cached = self._valid_stats_cache[i] if self._valid_stats_cache else None
            summaries = self.model.summarize(batch, stats=cached)
            proposal = self.model.estimate(batch, summaries=summaries, n_samples=self.cfg.n_samples)
            if self.cfg.rescale and self.cfg.likelihood_family == 0:
                proposal.rescale(batch['sd_y'])
            proposal.to('cpu')
            proposals.append(proposal)
            n_datasets += batch['X'].shape[0]
        t1 = time.perf_counter()

        proposal = concat_proposals_batch(proposals)
        batch = self.dl_valid.full_batch()
        batch = to_device(batch, 'cpu')
        if self.cfg.rescale and self.cfg.likelihood_family == 0:
            batch = rescale_data(batch)

        proposal.tpd = (t1 - t0) / max(n_datasets, 1)
        eval_summary = get_summary(
            proposal,
            batch,
            likelihood_family=self.cfg.likelihood_family,
        )
        table = summary_table(eval_summary, self.cfg.likelihood_family)
        logger.info(table)
        if self.cfg.wandb:
            wandb.log(
                {
                    'summary/table': wandb.Html(f'<pre>{table}</pre>'),
                    'step/epoch': self.current_epoch,
                }
            )

        # make plots
        if getattr(self.cfg, 'plot', False):
            self.plot(proposal, eval_summary, batch)
        return eval_summary

    def plot(
        self,
        proposal: Proposal,
        eval_summary: EvaluationSummary,
        batch: dict[str, torch.Tensor],
    ) -> None:
        show = not self.cfg.wandb
        show_corr_rfx = self.model.d_corr > 0
        path_r = plot_recovery(
            eval_summary,
            batch,
            plot_dir=self.plot_dir,
            epoch=self.current_epoch,
            show=show,
            show_corr_rfx=show_corr_rfx,
        )
        path_c = plot_coverage(
            eval_summary,
            proposal,
            plot_dir=self.plot_dir,
            epoch=self.current_epoch,
            show=show,
            show_corr_rfx=show_corr_rfx,
        )
        path_s = plot_sbc(
            proposal,
            batch,
            plot_dir=self.plot_dir,
            epoch=self.current_epoch,
            show=show,
            show_corr_rfx=show_corr_rfx,
        )
        if self.cfg.wandb:
            wandb.log(
                {
                    'plot/recovery': wandb.Image(str(path_r)),
                    'plot/coverage': wandb.Image(str(path_c)),
                    'plot/sbc': wandb.Image(str(path_s)),
                    'step/epoch': self.current_epoch,
                }
            )

    def go(self) -> None:
        # optionally load previous checkpoint
        if getattr(self.cfg, 'load_best', False):
            self.current_epoch = self.load('best')
            print(f'Resumed best checkpoint at epoch {self.current_epoch}.')
        elif getattr(self.cfg, 'load_latest', False):
            self.current_epoch = self.load('latest')
            print(f'Resumed latest checkpoint at epoch {self.current_epoch}.')

        # optionally init wandb (after potential loading and reference run)
        if self.cfg.wandb:
            self._init_wandb()

        # print NUTS reference baseline; also logs to wandb if enabled
        self._log_fit_reference()

        # optionally get performance before (resumed) training
        if not self.cfg.skip_ref:
            print('\nPerformance before training:')
            self.valid()
            self.sample()

        print(f'\nTraining for {self.cfg.max_epochs - self.current_epoch} epochs...')
        for epoch in range(self.current_epoch + 1, self.cfg.max_epochs + 1):
            self.current_epoch = epoch
            loss_train = self.train()
            loss_valid = self.valid() if epoch % self.cfg.valid_interval == 0 else None
            mean_nrmse = mean_eace = median_nll = None

            if epoch % self.cfg.sample_interval == 0:
                eval_summary = self.sample()
                mean_nrmse, mean_eace, median_nll = self.get_tracking_metrics(eval_summary)

            if self.wandb_run is not None:
                logs = {
                    'train/loss_epoch': float(loss_train),
                    'step/epoch': self.current_epoch,
                }
                if loss_valid is not None:
                    logs['valid/loss_epoch'] = float(loss_valid)
                if mean_nrmse is not None:
                    logs['valid/mean_nrmse_epoch'] = float(mean_nrmse)
                    logs['valid/mean_eace_epoch'] = float(mean_eace)  # type: ignore
                    logs['valid/median_nll_epoch'] = float(median_nll)  # type: ignore
                wandb.log(logs)

            if mean_nrmse is not None:
                improved_nrmse = mean_nrmse < (self.best_nrmse - 1e-6)
                improved_nll = median_nll < (self.best_median_nll - 1e-6)  # type: ignore
                improved = improved_nrmse or improved_nll
                if improved_nrmse:
                    self.best_nrmse = mean_nrmse
                if improved_nll:
                    self.best_median_nll = median_nll  # type: ignore
                if improved:
                    self.best_epoch = self.current_epoch
                    if getattr(self.cfg, 'save_best', True):
                        self.save('best')
                if self.stopper is not None:
                    self.stopper.update(improved)
                    if self.stopper.stop:
                        logger.info(f'early stopping at epoch {self.current_epoch}.')
                        if getattr(self.cfg, 'save_latest', True):
                            self.save('latest')
                        break

            if getattr(self.cfg, 'save_latest', True):
                self.save('latest')


# =============================================================================
def main() -> None:
    cfg = setup()
    setup_logging(cfg.verbosity)
    trainer = Trainer(cfg)
    logger.info(trainer.info)
    trainer.go()
    trainer.close()


if __name__ == '__main__':
    main()
