# metabeta for R: a drop-in replacement for brms

This R package exposes metabeta through the interface of
[brms](https://paul-buerkner.github.io/brms/). Replace `library(brms)` with
`library(metabeta)` and existing code keeps working. `brm()`, `summary()`,
`fixef()`, `ranef()`, `coef()`, `VarCorr()`, `posterior_predict()`,
`posterior_epred()`, `loo()`, `kfold()`, `hypothesis()`, `pp_check()`,
`conditional_effects()`, `as_draws_df()` and the rest return objects of the same
shape, with the same variable names (`b_Days`, `sd_Subject__Intercept`,
`r_Subject[308,Days]`, ...). Every function exported by brms 2.23 exists with
identical arguments.
`mb()` is `brm()` under metabeta's own name.

The difference is speed. Instead of compiling and running Stan, `brm()` calls the
pretrained amortized posterior network, then refines its proposal with independence
Metropolis-Hastings chains that target the exact posterior. A sleepstudy fit takes
about one second.

```r
library(metabeta)
data("sleepstudy", package = "lme4")

fit <- brm(Reaction ~ Days + (Days | Subject), data = sleepstudy,
           prior = prior(normal(10, 5), class = b))
summary(fit)
#>  Family: gaussian
#>   Links: mu = identity; sigma = identity
#> Formula: Reaction ~ Days + (Days | Subject)
#>    Data: sleepstudy (Number of observations: 180)
#>   Draws: 4 chains, each with iter = 1025; warmup = 25; thin = 1;
#>          total post-warmup draws = 4000
#>
#> Multilevel Hyperparameters:
#> ~Subject (Number of levels: 18)
#>                     Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
#> sd(Intercept)          29.94      7.61    17.79    48.61 1.00     2073     1949
#> sd(Days)                6.38      1.47     4.09     9.83 1.00     2098     2142
#> cor(Intercept,Days)    -0.02      0.30    -0.57     0.57 1.00     2832     3063
#>
#> Regression Coefficients:
#>           Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
#> Intercept   250.28      7.91   234.82   265.27 1.00     2291     2027
#> Days         10.26      1.58     7.07    13.28 1.00     2142     2189
#> ...
```

The [demo notebook](https://github.com/adkipnis/metabeta/blob/main/demos/04-r-interface.ipynb)
carries this example on to priors, predictions and model comparison.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adkipnis/metabeta/blob/main/demos/04-r-interface.ipynb)

## Installation

```r
install.packages("pak")
pak::pak("adkipnis/metabeta/R-package")
```

That is all; R 4.1 or later is needed, and neither Stan nor a C++ toolchain (the
package is written in R only). The first fit sets up the rest by itself:
[reticulate](https://rstudio.github.io/reticulate/) installs Python (3.12 or later) and
the `metabeta` Python package with its dependencies (PyTorch among them) into a cached
environment, and the pretrained network (about 135 MB per family) downloads from
Hugging Face. This needs an internet connection and takes a few minutes once;
afterwards a fit takes one to a few seconds (the first fit of each R session about
20 seconds more, while the network loads). To do the setup upfront, e.g. before working
offline, run `metabeta::install_metabeta()`.

To use a Python environment of your own instead, point reticulate to it before loading
the package (`Sys.setenv(RETICULATE_PYTHON = "path/to/python")`) and install the
Python package there (`pip install "metabeta>=0.10.0"`).

## What can be fitted

| | |
|---|---|
| Families | `gaussian()`, `bernoulli()` (or `binomial()` with one trial), `poisson()`, each with its canonical link |
| Population-level terms | numeric and categorical predictors, products of two variables, and calls such as `I(x^2)`, `poly(x, 2)`, `log(x)` or `factor(x)`; up to 16 coefficients; no products of two dummy (0/1) columns |
| Group-level terms | one grouping factor (or an interaction like `g1:g2`); correlated (`|`) or uncorrelated (`||`, `gr(g, cor = FALSE)`, `(1 | g) + (0 + x | g)`); up to 2/3/4/5 coefficients for up to 4/8/12/16 population-level coefficients |
| Data | at least 5 groups with at least 5 observations each; more than 200 groups, 150 observations per group or 3000 observations fit with a warning |
| Priors | `normal()` or `student_t(5, ...)` on `b`/`Intercept` (one family for all); `normal(0, s)`, `student_t(5, 0, s)` or `exponential()` on `sd` and `sigma`; `lkj()` on `cor` |

Three-way products, several grouping factors, `|ID|` blocks, `center = FALSE` and
`0 + Intercept` fail with an error that names `brms::brm()`. So does anything else
(other families, smooths, autocorrelation, distributional or non-linear formulas,
flat priors, ...). Use brms for those models.

## Where it departs from brms

metabeta's Python package fits the model, so a fit departs from brms where Python
treats data, coding, the model or a method differently.

* **Data.** One warning lists what Python's preprocessing changed:
  * missing predictor values are imputed;
  * numeric predictors are winsorized at the mean ± 4 SD;
  * skewed count predictors enter as `log1p()`;
  * rare levels are pooled.
* **Coding.**
  * The most frequent level of a factor is the reference.
  * Ordered factors get treatment coding.
* **Model.**
  * Uncorrelated effects (`||`) are uncorrelated at the predictor means, not at 0.
  * The prior on the intercept applies at the predictor means with dummies at 0,
    where brms centers the dummies too.
  * The prior on a main effect of a product applies to the slope at the other
    variable's mean, not at 0.
  * Under random slopes, the priors on `sd(Intercept)` and the correlations apply at
    the predictor means, not at 0, and so does the marginal likelihood.
  * `get_prior()` names these points in its column `at`, and lists Python's default
    priors.
  * 4 Metropolis-Hastings chains refine the network's posterior, so `Rhat` and the
    effective sample sizes are genuine. `algorithm = "meanfield"` (or `"fullrank"`,
    `"pathfinder"`, `"laplace"`) returns the network's posterior.
* **Methods.**
  * New levels of the grouping factor draw their effects from the population
    distribution (`sample_new_levels = "gaussian"`).
  * `re_formula` takes all group-level terms or none.
  * A saved fit needs Python to predict. Its first prediction refits it with its
    seed, and raises an error if the draws differ (e.g. after an update).
  * `bridge_sampler()` estimates the marginal likelihood by importance sampling,
    with a warning when the Pareto k of the weights exceeds 0.7. Fit with
    `save_pars = save_pars(all = TRUE)` to have it ready.
  * `sample_prior = "only"`, `standata()` and the Stan-only functions
    (`stancode()`, `nuts_params()`, `log_posterior()`, ...) raise an error.
  * `lp__`, `lprior` and the variable `Intercept` are not stored.
  * Stan's tuning arguments (`cores`, `backend`, `init`, entries of `control` other
    than `random_walk`, ...) are ignored.

Fits have class `c("metabetafit", "brmsfit")`, so posterior, bayesplot, loo and
tidybayes accept them.

Options: `metabeta.device` (`"cpu"` or e.g. `"cuda"`), `metabeta.verbose`, and
`metabeta.python_requirement`.

## What to pay attention to

* **Read the warnings.** metabeta checks every fit. A low Metropolis-Hastings
  acceptance rate (below 0.1) means the network's proposal fits the posterior
  poorly; the warning suggests how many draws (`iter`) restore calibration. Chains
  that repeat few draws (an effective sample size below 150) can make intervals too
  narrow; more draws or `control = list(random_walk = TRUE)` help. A posterior far
  from the analytical point estimates means the data may lie outside what the
  network was trained on. If the warnings persist, fit the model with brms. `Rhat`
  and the ESS columns of `summary()` come from real chains and are meaningful as
  usual.
* **Stay within the trained range.** Models outside the table above fail with an
  explanation, e.g. groups with fewer than 5 observations (drop or merge them).
  Data larger than the training data and priors much tighter or wider than weakly
  informative ones on the standardized scale fit with a warning, since the network
  extrapolates there.
* **Priors differ from brms' defaults.** metabeta's defaults are weakly informative
  and scaled to the data (those of Bambi, narrowed into the trained range for
  Bernoulli and Poisson models), while brms puts flat priors on the
  regression coefficients. To compare with a brms fit, set the priors explicitly in
  both; `prior_summary(fit)` lists the ones used.
* **Load metabeta instead of brms**, not both: they export the same functions.
  To compare the two, call brms with its prefix (`brms::brm()`). Like brms,
  metabeta masks `stats::ar()`.
* **Reproducibility.** Fits are reproducible with `seed` (or `set.seed()` before
  `brm()`), for the same versions of the R and Python packages and the networks.
* **Disk space and platforms.** The Python environment takes about 1 GB. On Linux,
  the default PyTorch build from PyPI includes CUDA libraries (several GB); to avoid
  them, install metabeta into your own environment with the CPU build of PyTorch
  and point `RETICULATE_PYTHON` to it. A GPU is used with
  `options(metabeta.device = "cuda")`; it is not needed.
* **Windows with conda:** if R and Python share one conda environment, R's
  MKL-linked LAPACK and PyTorch ship different OpenMP runtimes, and whichever loads
  first wins. Fit a model (or run `install_metabeta()`) before other numerical code
  in a fresh session, or use a Python environment outside R's conda environment.
* **License.** The code is licensed Apache-2.0. The pretrained networks it downloads
  are licensed CC BY-NC-SA 4.0, which excludes commercial use.

## Validation

`validation/` holds two checks of the package. Neither is part of the installed package.

* [`reproduce-paper/`](validation/reproduce-paper/): a notebook that reruns the
  metabeta results of the paper with this package: the prior sensitivity analysis and
  Bayes factors on real data with the paper's data, models and priors, and the
  simulation studies (oracle benchmark, raw flow against the IMH head, stress tests) on
  freshly simulated datasets that follow the paper's protocol. Render it with
  `rmarkdown::render("validation/reproduce-paper/reproduce-paper.Rmd")`; it needs the
  packages lme4, glmmTMB, MASS and rmarkdown, and takes about two hours with its
  default sizes.
* [`brms-projects/`](validation/brms-projects/): eleven published analyses that use
  brms (books, tutorials and papers with open code and data), run with
  `library(metabeta)` in place of `library(brms)` and compared with the numbers they
  report. `Rscript validation/brms-projects/run.R` downloads and reruns them; see its
  README for the results.

## Development

```sh
Rscript -e 'roxygen2::roxygenise("R-package")'
Rscript -e 'testthat::test_local("R-package")'
R CMD build R-package && R CMD check --no-manual metabeta_*.tar.gz
```

`R/generated.R` (family constructors and the brms functions metabeta does not support,
with brms' exact arguments) is written by `Rscript tools/generate.R`; edit the lists there.
Most tests replace the network with a mock sampler (`options(metabeta.sampler = ...)`),
which checks that the reparametrization is exact draw by draw. `test-python.R` runs
the pretrained networks when the Python package is available. `test-compat.R`
compares every exported function's arguments with brms when it is installed.
