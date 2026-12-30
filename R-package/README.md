# MetaBeta in R

This package brings MetaBeta to R, with the interface of [brms](https://paul-buerkner.github.io/brms/).
Instead of Stan, a pretrained network proposes the posterior draws.
Independence Metropolis-Hastings (IMH) chains then refine them against the exact posterior.
A sleepstudy fit takes under a second.

- **Calls:** `mb()` takes the arguments of `brms::brm()`, and `summary()`, `fixef()`, `ranef()`,
  `posterior_predict()`, `loo()`, `hypothesis()` and the rest work as in brms.
- **Fits:** the variable names of brms (`b_Days`, `sd_Subject__Intercept`,
  `r_Subject[308,Days]`, ...) and the class `brmsfit`, so posterior, bayesplot, loo and tidybayes
  accept them.
- **Arguments:** every function exported by brms 2.23 exists with identical arguments (`brm()`
  included, as another name for `mb()`).

```r
library(metabeta)
data("sleepstudy", package = "lme4")
fit <- mb(Reaction ~ Days + (Days | Subject), data = sleepstudy)
summary(fit)
```

The [demo notebook](https://github.com/adkipnis/metabeta/blob/main/demos/05-r-interface.ipynb)
continues this example with priors, a comparison with brms, predictions and Bayes factors.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adkipnis/metabeta/blob/main/demos/05-r-interface.ipynb)

## Installation

```r
install.packages("pak")
pak::pak("adkipnis/metabeta/R-package")
```

- **Requirements:** R 4.1 or later, without Stan or a C++ toolchain.
- **First fit:** [reticulate](https://rstudio.github.io/reticulate/) installs Python (3.12 or
  later) and the `metabeta` Python package into a cached environment, once.
- **Networks:** about 135 MB per family, downloaded from Hugging Face on first use.
- **Session start:** the first fit of each R session takes about 20 seconds more, while the network
  loads.
- **Offline use:** `install_metabeta()` does all of this upfront.
- **Own Python:** `Sys.setenv(RETICULATE_PYTHON = "path/to/python")` before loading the package,
  and `pip install "metabeta>=0.11.1"` in that environment.

The option `metabeta.device` picks the PyTorch build that reticulate installs:

- **CPU (default):** the CPU build, also on Linux, where PyTorch otherwise brings several GB of
  CUDA libraries.
- **NVIDIA GPU:** `options(metabeta.device = "cuda")` before the first fit of a session installs the
  build for your driver (Linux and Windows).
- **Own choice:** a value of `UV_TORCH_BACKEND` wins, e.g. `Sys.setenv(UV_TORCH_BACKEND = "cu128")`.
- **Shared environment:** all R packages of a session share one Python environment, so another
  package that needs PyTorch gets the same build.
- **Old uv:** a [uv](https://docs.astral.sh/uv/) before 0.9.20 ignores the variable and installs the
  default build.

## Many fits in one call

`brm_multiple()` takes a list of datasets, priors or formulas and returns a list of fits.
Lists of datasets and priors run in one batched call, which pays off on a GPU: on an H100, 132 priors
took 3-4 s instead of 39 s in a loop, and 500 trials 37-40 s instead of 163 s.

**Power analysis:** a list of simulated trials.

```r
simulate <- function(schools, students = 20) {
  school <- rep(seq_len(schools), each = students)
  program <- sample(rep(0:1, length.out = schools))[school]
  logit <- log(1.8) * program + rnorm(schools, 0, 0.5)[school]
  data.frame(passed = rbinom(schools * students, 1, plogis(logit)), program, school)
}
trials <- replicate(100, simulate(40), simplify = FALSE)
weak <- prior(normal(0, 1), class = b) + prior(normal(0, 1), class = sd)
fits <- brm_multiple(passed ~ program + (1 | school), data = trials, family = bernoulli(),
                     prior = weak)

# refit the trials that failed a check
bad <- flagged(fits)
fits[bad] <- brm_multiple(passed ~ program + (1 | school), data = trials[bad],
                          family = bernoulli(), prior = weak, control = list(random_walk = TRUE))

# power: how often the 95% interval lies above 0
mean(sapply(fits, function(fit) fixef(fit)["program", "Q2.5"] > 0))
```

**Prior sensitivity:** a list of priors, where `NULL` stands for the default ones.

```r
priors <- list(default = NULL, tight = prior(normal(0, 2), class = b))
fits <- brm_multiple(Reaction ~ Days + (Days | Subject), data = sleepstudy, prior = priors)
lapply(fits, fixef)
```

**Model comparison:** a list of formulas, which run one after another.

```r
fits <- brm_multiple(list(Reaction ~ 1 + (1 | Subject), Reaction ~ Days + (1 | Subject)),
                     data = sleepstudy, save_pars = save_pars(all = TRUE))
post_prob(fits[[1]], fits[[2]])
```

- **Correction:** importance sampling for a list of datasets, IMH otherwise.
  `control = list(refine = "imh")` or `"is"` sets it, in `mb()` too.
- **Skipped datasets:** `NULL` in their place, and one warning with the reasons.
- **Treatments:** best coded as 0 and 1, since the reference level of a factor is its most frequent
  level, which can differ between trials.
- **Seed:** reproduces the whole list, not one of its fits.
- **Large studies:** best split into several calls, since 50 fits with 4,000 draws hold about 80 MB
  in R and 110 MB in Python.
- **Pooling:** none, so `combine = TRUE` raises an error.

## What can be fitted

| | |
|---|---|
| Families | `gaussian()`, `bernoulli()` (or `binomial()` with one trial) and `poisson()`, each with its canonical link |
| Population-level terms | numeric and categorical predictors, products of two variables (but not of two dummy columns), and calls such as `I(x^2)`, `poly(x, 2)`, `log(x)` or `factor(x)` |
| Group-level terms | one grouping factor (or an interaction such as `g1:g2`), correlated (`\|`) or uncorrelated (`\|\|`, `gr(g, cor = FALSE)`, `(1 \| g) + (0 + x \| g)`) |
| Coefficients | up to 16 population-level ones, and up to 2, 3, 4 or 5 group-level ones for up to 4, 8, 12 or 16 population-level ones |
| Data | at least 5 groups with at least 5 observations each; more than 200 groups, 150 observations per group or 3000 observations fit with a warning |
| Priors | `normal()` or `student_t(5, ...)` on `b` and `Intercept` (one family for all); `normal(0, s)`, `student_t(5, 0, s)` or `exponential()` on `sd` and `sigma`; `lkj()` on `cor` |

Other models raise an error that points to `brms::brm()`, e.g. three-way products, several
grouping factors, `|ID|` blocks, `center = FALSE`, `0 + Intercept`, other families, smooths,
autocorrelation, distributional or non-linear formulas and flat priors.

## Where it departs from brms

The Python package fits the model. Thus, a fit departs from brms where Python treats the data,
the coding, the model or a method differently.

**Data:** one warning lists what the preprocessing changed.

- **Missing values:** imputed.
- **Numeric predictors:** winsorized at the mean ± 4 SD.
- **Skewed counts:** entered as `log1p()`.
- **Rare levels:** pooled.

**Coding:**

- **Reference level:** the most frequent level of a factor.
- **Ordered factors:** treatment coding.

**Model:**

- **Uncorrelated effects (`||`):** uncorrelated at the predictor means, not at 0.
- **Intercept prior:** applies at the predictor means with dummies at 0 (brms centers the dummies
  too).
- **Products:** the prior on a main effect applies to the slope at the mean of the other variable,
  not at 0.
- **Random slopes:** the priors on `sd(Intercept)` and the correlations apply at the predictor
  means, not at 0, and so does the marginal likelihood.
- **`get_prior()`:** names these points in its column `at`, and lists the default priors of
  Python.
- **Chains:** 4 IMH chains refine the network posterior, so `Rhat` and the effective sample sizes
  are genuine.
- **Importance sampling:** `control = list(refine = "is")` replaces the chains. The draws keep the
  layout of 4 chains, but `Rhat` does not diagnose them.
- **Network posterior:** `algorithm = "meanfield"` (or `"fullrank"`, `"pathfinder"`, `"laplace"`)
  returns it without refinement.

**Methods:**

- **New levels:** draw their effects from the population distribution
  (`sample_new_levels = "gaussian"`).
- **`re_formula`:** all group-level terms or none.
- **Saved fits:** need Python to predict, and the first prediction refits them by seed (an error if
  the draws differ, e.g. after an update). Fits of a list of datasets or priors need `update()` first.
- **`brm_multiple()`:** a list of fits, without pooling.
- **`bridge_sampler()`:** importance sampling, with a warning when the Pareto k of the weights
  exceeds 0.7 (`save_pars = save_pars(all = TRUE)` computes it during the fit).
- **Errors:** `sample_prior = "only"`, `standata()` and the Stan-only functions (`stancode()`,
  `nuts_params()`, `log_posterior()`, ...).
- **Not stored:** `lp__`, `lprior` and the variable `Intercept`.
- **Ignored:** the tuning arguments of Stan (`cores`, `backend`, `init`, entries of `control` other
  than `refine` and `random_walk`, ...).

## What to watch

**Warnings:** each fit is checked, and each warning suggests a remedy. If a warning persists, fit
the model with brms.

- **Low acceptance (below 0.1):** the network proposal fits the posterior poorly, and the warning
  gives the number of draws (`iter`) that restores calibration.
- **Low ESS (below 150):** the chains repeat few draws, so intervals can be too narrow (more draws
  or `control = list(random_walk = TRUE)` help).
- **Pareto k above 0.7:** the weights of importance sampling are unreliable, so the draws are the
  network posterior without correction (`control = list(random_walk = TRUE)` switches to IMH).
- **Far from the analytical estimates:** the data may lie outside the trained range.
- **Outside the trained range:** larger data, and priors much tighter or wider than weakly
  informative ones on the standardized scale, since the network extrapolates there.

**Setup:**

- **Small groups:** fewer than 5 observations raise an error (drop or merge them).
- **Default priors:** those of Bambi, scaled to the data and narrowed into the trained range for
  Bernoulli and Poisson, where brms puts flat priors on the coefficients. To compare both, set the
  priors explicitly, as the demo does.
- **brms beside metabeta:** both export the same functions, so load one and call the other with its
  prefix (`brms::brm()`). Like brms, metabeta masks `stats::ar()`.
- **Reproducibility:** `seed` (or `set.seed()` before the fit), for the same versions of the R and
  Python packages and the networks.
- **Options:** `metabeta.device` (`"cpu"`, or e.g. `"cuda"` for an optional GPU),
  `metabeta.verbose` and `metabeta.python_requirement`.
- **Disk space:** about 1 GB for the Python environment, plus several GB of CUDA libraries with
  `metabeta.device = "cuda"`.
- **Windows with conda:** if R and Python share one conda environment, R's LAPACK and PyTorch load
  different OpenMP runtimes. Fit a model (or run `install_metabeta()`) before other numerical
  code in a fresh session, or use a Python environment outside it.
- **License:** Apache-2.0 for the code, and CC BY-NC-SA 4.0 (no commercial use) for the
  pretrained networks it downloads.

## Development

```sh
Rscript -e 'roxygen2::roxygenise("R-package")'
Rscript -e 'testthat::test_local("R-package")'
R CMD build R-package && R CMD check --no-manual metabeta_*.tar.gz
```

`R/generated.R` comes from `Rscript tools/generate.R`, run in `R-package/` with brms installed;
edit the lists there.
