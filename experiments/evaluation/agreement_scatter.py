"""
experiments/evaluation/agreement_scatter.py - Location and spread: MB (IMH-refined) vs NUTS.

Compares the IMH-refined MB posterior against NUTS on the strictly NUTS-converged datasets of the
requested real-data test sets (default: small-*-real and medium-*-real), one panel per set, with
BayesVet's `location_scale`: each active parameter's sigma ratio (1 = matched spread, < 1 = MB
underdispersed) against its bias in NUTS SDs, colored by parameter type (beta, sigma, rho; random
effects only with --rfx, as they outnumber the global parameters ~10:1).

Proposals are read from the sample caches written by posterior_eval (load_or_sample_mb /
load_or_refine); on a cache miss, MB sampling and IMH refinement run live (slow for the medium
sets on CPU). Sets are processed one at a time to bound peak memory.

Usage (from within experiments/evaluation/):
    uv run python agreement_scatter.py
    uv run python agreement_scatter.py --data_ids small-n-real medium-n-real
"""

import argparse
import logging
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from agreement_marginals import CKPTS, class_draws, load_proposals
from bayesvet import plotting
from metabeta.utils.sampling import set_seed
from metabeta.utils.logger import setup_logging
from metabeta.utils.plot import VECTOR_RASTER_DPI
from metabeta.utils.experiments import RESULTS_DIR

logger = logging.getLogger(__name__)

# name and color of each parameter type (beta/sigma/rho follow param_color's hues; alpha gets its
# own hue rather than param_color's pale-beta variant, which would blend into beta)
TYPES = {
    'ffx': (r'$\beta$', '#fb73a2'),
    'sigma': (r'$\sigma$', '#1f77b4'),
    'corr': (r'$\rho$', '#cba818'),
    'rfx': (r'$\alpha$', '#2e8b57'),
}


# ---------------------------------------------------------------------------
# CLI


def setup() -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser(
        description='Bias and sigma ratio: MB (IMH-refined) vs NUTS on real datasets',
    )
    parser.add_argument('--data_ids',   type=str, nargs='+',
                        default=[f'{s}-{f}-real' for s in ('small', 'medium') for f in 'nbp'],
                        help='Real-data test sets, one panel each (default: small/medium x n/b/p)')
    parser.add_argument('--n_samples',  type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--seed',       type=int, default=0)
    parser.add_argument('--prefix',     type=str, default='latest')
    parser.add_argument('--outdir',     type=str, default=str(RESULTS_DIR))
    parser.add_argument('--refine',     action=argparse.BooleanOptionalAction, default=True,
                        help='IMH-refine the MB posterior (default: true); --no-refine '
                             'compares the raw MB flow posterior and appends _mb to the '
                             'output filename')
    parser.add_argument('--rfx',        action=argparse.BooleanOptionalAction, default=False,
                        help='Include random effects (default: false; they outnumber the '
                             'global parameters ~10:1 and drown out the other types)')
    parser.add_argument('--transparent', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--verbosity',  type=int, default=1)
    # fmt: on
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Plot


def plot_set(ax: Axes, data_id: str, cfg: argparse.Namespace) -> None:
    """Fills one panel with every parameter of the set's NUTS-converged datasets."""
    batch, p_mb, p_nuts, idx = load_proposals(
        data_id, cfg.prefix, cfg.n_samples, cfg.batch_size, cfg.seed, refine=cfg.refine
    )
    logger.info('%s: %d converged datasets', data_id, len(idx))
    mb, nuts = (class_draws(p, batch, rfx=cfg.rfx) for p in (p_mb, p_nuts))
    # the parameters of a type share its name and color, hence one legend entry
    names, colors = zip(*[TYPES[key] for key, x in nuts.items() for _ in range(x.shape[-1])])
    plotting.location_scale(
        ax,
        np.concatenate(list(mb.values()), axis=-1),
        np.concatenate(list(nuts.values()), axis=-1),
        names=names,
        colors=colors,
    )


# ---------------------------------------------------------------------------
# Main


def main() -> None:
    cfg = setup()
    setup_logging(cfg.verbosity)
    set_seed(cfg.seed)

    data_ids = []
    for data_id in cfg.data_ids:
        if data_id in CKPTS:
            data_ids.append(data_id)
        else:
            logger.warning('Skipping %s: no reference checkpoint known', data_id)

    # paper naming: MB = flow posterior + IMH refinement, MB^0 = raw flow posterior
    fig, axs = plotting.comparison(['MB' if cfg.refine else 'MB$^0$'], data_ids)
    for ax, data_id in zip(axs[0], data_ids):
        plot_set(ax, data_id, cfg)
    plotting.legend(fig, position='right')

    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / ('agreement_scatter.pdf' if cfg.refine else 'agreement_scatter_mb.pdf')
    fig.savefig(
        out,
        bbox_inches='tight',
        pad_inches=0.15,
        dpi=VECTOR_RASTER_DPI,
        transparent=cfg.transparent,
    )
    logger.info('Saved plot to %s', out)
    plt.close(fig)


if __name__ == '__main__':
    main()
