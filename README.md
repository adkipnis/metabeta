<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/adkipnis/metabeta/main/docs/logo/metabeta-dark.png">
    <img alt="MetaBeta" src="https://raw.githubusercontent.com/adkipnis/metabeta/main/docs/logo/metabeta.png" width="470">
  </picture>
</h1>

[![CI](https://github.com/adkipnis/metabeta/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adkipnis/metabeta/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/metabeta)](https://pypi.org/project/metabeta/)
[![HF](https://img.shields.io/badge/%F0%9F%A4%97%20HF-weights-yellow)](https://huggingface.co/adkipnis/metabeta)
[![Colab demo](https://img.shields.io/badge/Colab-demo-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/adkipnis/metabeta/blob/main/demos/01-quickstart.ipynb)
[![arXiv](https://img.shields.io/badge/arXiv-2609.24422-b31b1b)](https://arxiv.org/abs/2609.24422)

Bayesian inference for GLMMs (generalized linear mixed-effects models) in under a second:

- **Full posterior in one call** for Gaussian, Bernoulli and Poisson outcomes: fixed effects,
  random effects, and their standard deviations (SDs) and correlations.
- **Priors as input**: you can change them without retraining, fit several at once, and compare models using
  Bayes factors.
- **Asymptotically exact**: Metropolis-Hastings refines the networks' posterior samples against the exact unnormalized posterior.
- **Diagnostics included**: every fit reports diagnostics and suggests a remedy.
- **A familiar workflow**: [lme4](https://github.com/lme4/lme4/)-style tables, per-group effects, pair plots and
  posterior predictive checks.
- **Also in R**: a [drop-in replacement](#use-from-r-as-a-drop-in-replacement-for-brms) for brms.

## Installation

```bash
pip install metabeta
```

The pretrained checkpoints download from [Hugging Face](https://huggingface.co/adkipnis/metabeta) on first use.

For development:
```bash
git clone https://github.com/adkipnis/metabeta && cd metabeta && uv sync
```

## Quick start

Fit lme4's `sleepstudy`: reaction times of 18 subjects over 10 days of sleep restriction.

```python
import pandas as pd
from metabeta import MetaBeta

df = pd.read_csv('https://vincentarelbundock.github.io/Rdatasets/csv/lme4/sleepstudy.csv')
mb = MetaBeta.from_pretrained('gaussian')
result = mb.sample(df, formula='Reaction ~ Days + (Days | Subject)')
print(mb.posterior_summary(result))
```

```text
Formula:  Reaction ~ Days + (Days | Subject)
n = 180   m = 18
...
Fixed Effects:
|           |    Mean |    SD |    2.5% |   50.0% |   97.5% |   P(>0) |   Contr. |
|-----------|---------|-------|---------|---------|---------|---------|----------|
| Intercept | 251.276 | 8.046 | 235.865 | 251.166 | 267.935 |   1.000 |    0.999 |
| Days      |  10.434 | 1.653 |   7.267 |  10.485 |  13.676 |   1.000 |    0.999 |

Standard Deviations:
|           |   Mean |    SD |   2.5% |   50.0% |   97.5% |
|-----------|--------|-------|--------|---------|---------|
| Intercept | 29.938 | 8.059 | 17.744 |  29.099 |  47.685 |
| Days      |  6.368 | 1.472 |  3.936 |   6.194 |   9.584 |
| Residual  | 25.752 | 1.535 | 22.652 |  25.714 |  28.829 |
...
draws = 1000   acceptance = 0.78   min ESS = 456   PSIS k̂ = 0.240   MAP z = 0.5   R² = 0.827
```

- **Units**: ms, and ms per day for `Days` (lme4: 251.4 and 10.47).
- **Last line**: the diagnostics are explained in the [FAQ](#faq).
- **More**: `mb.rfx_summary(result)` prints each subject's random effects, and
  `mb.plot_parameters(result)` visualizes posterior draws. The [tutorials](#tutorials) cover
  `posterior_draws`, `group_draws`, `posterior_predictive` and `bayes_factor`.

## Tutorials

| Notebook | Content | |
|---|---|---|
| [01-quickstart](https://github.com/adkipnis/metabeta/blob/main/demos/01-quickstart.ipynb) | First fit: summaries, plots and diagnostics | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adkipnis/metabeta/blob/main/demos/01-quickstart.ipynb) |
| [02-families](https://github.com/adkipnis/metabeta/blob/main/demos/02-families.ipynb) | Bernoulli and Poisson outcomes | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adkipnis/metabeta/blob/main/demos/02-families.ipynb) |
| [03-priors](https://github.com/adkipnis/metabeta/blob/main/demos/03-priors.ipynb) | Custom priors and Bayes factors | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adkipnis/metabeta/blob/main/demos/03-priors.ipynb) |
| [04-r-interface](https://github.com/adkipnis/metabeta/blob/main/demos/04-r-interface.ipynb) | The R package with the interface of [brms](https://github.com/paul-buerkner/brms) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adkipnis/metabeta/blob/main/demos/04-r-interface.ipynb) |

## How it was built

<img src="https://raw.githubusercontent.com/adkipnis/metabeta/main/assets/overview.svg" width="100%" alt="Top: training datasets are simulated from priors over the fixed effects, the random-effect SDs and their correlations. Bottom: summary networks condense each group, then all groups; flows map the summary and the prior to posterior draws.">

**Simulation** (figure, top)

- **Sizes**: the numbers of predictors d, random effects q, groups m and rows per group
  n<sub>i</sub> are drawn first.
- **Priors**: the prior families and their scales are drawn next.
- **Parameters**: the fixed effects β, random-effect SDs σ and correlations R are drawn from these
  priors.
- **Predictors**: X is sampled from synthetic tables, built from random structural causal models as in TabPFN/TabICL, or subsampled from hundreds of real tabular datasets.
- **Outcomes**: y is drawn from the GLMM, given X and the parameters.

**Training** (figure, bottom)

- **Summaries**: Σ<sub>l</sub> condenses all rows per group into a vector, and Σ<sub>g</sub>
  condenses these vectors into one summary s. Both ignore the order of rows and groups.
- **Augmentation**: efficient analytical estimates and the prior join the summaries.
- **Posterior**: normalizing flows turn random noise u into posterior draws. Π<sub>g</sub> draws
  β, σ and R from s; Π<sub>l</sub> draws each group's α<sub>i</sub> from its summary and a draw
  of Π<sub>g</sub>.
- **Objective**: all networks are trained end-to-end to optimize the probability of the true
  parameters under the proposed posterior.

A GLMM fit is then a forward pass through the trained networks. Metropolis-Hastings refines its draws to grant the estimated posterior asymptotic exactness.

## FAQ

<details>
<summary><b>What can MetaBeta fit?</b></summary>

- **Models**: Gaussian, Bernoulli (0/1) and Poisson GLMMs with one grouping factor.
- **Data**: at least 5 groups and 5 rows per group. The networks were trained on up to 200 groups,
  150 rows per group and 3,000 rows; larger datasets are fitted with a warning.
- **Effects**: at most 16 fixed and 5 random effects, intercepts and interactions included.
- **Random slopes**: each must also be a fixed effect.
- **Enough groups**: at least 4 more groups than fixed effects, and than random-effect variances
  and covariances.
- **Enough rows**: at least 2 more rows per group than random effects.
- **Formulas**: lme4 syntax such as `y ~ a*b + (a | g)`.
- **Categories**: string and categorical columns are dummy-coded, with the most frequent level as
  the reference (R uses the first).
- **Uncorrelated random effects**: `(a || g)`, uncorrelated at the mean of `a` (not at `a = 0` as in lme4).
- **Not supported**: `/`, functions like `a^2`, three-way and dummy-by-dummy interactions.

</details>

<details>
<summary><b>Do I need a GPU?</b></summary>

No. A fit takes 0.2 to 1 second on a laptop CPU, and about 0.2 seconds on an H100 GPU. Colab's
free runtimes are slower: one to a few seconds on CPU or T4. To use a GPU, pass `device='cuda'` to
`MetaBeta.from_pretrained`.

</details>

<details>
<summary><b>What do the diagnostics mean?</b></summary>

They are in the summary's last line and in `result.safeguards`:

- `acceptance`: the share of the networks' draws that Metropolis-Hastings accepts.
- `min ESS`: the smallest effective sample size (ESS).
- `PSIS k̂`: how well the networks' draws match the posterior, by Pareto-smoothed importance
  sampling (PSIS); lower is better.
- `MAP z`: the distance between the posterior mean and the maximum a posteriori (MAP) estimate, in
  posterior SDs.
- `R²`, `AUC` or `Deviance`, by family: how well the posterior predicts the data (in
  `result.diagnostics`).

`sample` warns when the acceptance, the ESS or `MAP z` crosses its threshold. It also warns when a
prior lies outside the range the networks were trained on.

</details>

<details>
<summary><b>When should I fall back to NUTS?</b></summary>

When `sample` still warns after more draws (`n_samples`), or warns about the prior:

- **Random-walk moves** (`random_walk=True`): usually repair the intervals, but the warning
  stays, so check the fit against NUTS.
- **A prior outside the trained range**: fit with NUTS, or choose a prior inside the range.

`nuts` refits a result with NUTS, warm-started from its draws:

```python
# pip install "metabeta[nuts]"
refit = mb.nuts(result)
print(mb.posterior_summary(refit))
```

`02-families` compares a Poisson fit with NUTS.

</details>

<details>
<summary><b>Why is the logo a fish?</b></summary>

The fish in our logo is a [betta](https://en.wikipedia.org/wiki/Siamese_fighting_fish). A meta-betta. Pretty clever, eh?

</details>

## Use from R as a drop-in replacement for brms

The [R package](https://github.com/adkipnis/metabeta/tree/main/R-package) exposes metabeta
through the interface of [brms](https://paul-buerkner.github.io/brms/). Replace
`library(brms)` with `library(metabeta)` and calls such as `brm()`, `summary()`, `fixef()`,
`ranef()`, `posterior_predict()`, `loo()` or `hypothesis()` keep working, now in one to a few
seconds per fit:

```r
install.packages("pak")
pak::pak("adkipnis/metabeta/R-package")
library(metabeta)
fit <- brm(Reaction ~ Days + (Days | Subject), data = lme4::sleepstudy)
summary(fit)
```

- **First fit:** installs Python, the `metabeta` Python package and the network by itself, once.
- **Guide:** the [R package's README](https://github.com/adkipnis/metabeta/blob/main/R-package/README.md)
  lists the supported models, how they map onto brms and what to watch.
- **Validation:** [a notebook](https://github.com/adkipnis/metabeta/tree/main/R-package/validation/reproduce-paper)
  reruns the paper's metabeta results from R, and
  [eleven published brms analyses](https://github.com/adkipnis/metabeta/tree/main/R-package/validation/brms-projects)
  rerun with metabeta in place of brms.

## Contributing

Issues and pull requests are welcome; see
[`CONTRIBUTING.md`](https://github.com/adkipnis/metabeta/blob/main/CONTRIBUTING.md).

## Citing

```bibtex
@misc{kipnis.2026,
  title         = {Prior-Amortized In-Context {Bayesian} Inference for Generalized Linear
                   Mixed-Effects Models},
  author        = {Kipnis, Alex and Binz, Marcel and Schulz, Eric},
  year          = {2026},
  eprint        = {2609.24422},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2609.24422}
}
```

All versions share the DOI [10.5281/zenodo.23458113](https://doi.org/10.5281/zenodo.23458113).

## License

- Code: [Apache-2.0](https://github.com/adkipnis/metabeta/blob/main/LICENSE).
- Weights: [CC BY-NC-SA 4.0](https://spdx.org/licenses/CC-BY-NC-SA-4.0).
