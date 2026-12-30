#' metabeta: amortized Bayesian mixed models with a 'brms' interface
#'
#' `metabeta` provides the user interface of \pkg{brms} on top of the pretrained
#' amortized posterior estimator of the `metabeta` Python package. Replace
#' `library(brms)` with `library(metabeta)`, and calls such as `brm()`,
#' `summary()`, `fixef()`, `ranef()`, `posterior_predict()`, `loo()` or
#' `hypothesis()` keep working and return objects of the same shape.
#'
#' @section Supported models:
#' * Likelihoods: gaussian (identity link), bernoulli or binomial with one trial
#'   (logit link), and poisson (log link).
#' * Population-level effects: main effects and two-way products, with function
#'   calls such as `I(x^2)`, `poly(x, 2)` or `factor(x)`, and up to 16
#'   coefficients including the intercept.
#' * Group-level effects on one grouping factor (possibly an interaction such
#'   as `g1:g2`), either all correlated or all uncorrelated. The number q of
#'   group-level coefficients is limited by the number d of population-level
#'   coefficients: q <= 2, 3, 4, 5 for d <= 4, 8, 12, 16.
#' * Data: 5 to 200 groups with 5 to 150 observations each, at most 3000 in total.
#' * Priors: `normal()` or `student_t(5, ...)` on population-level effects (one
#'   family for all); `normal(0, ...)`, `student_t(5, 0, ...)` or
#'   `exponential()` on standard deviations and `sigma`; `lkj()` on
#'   correlations. Default priors are weakly informative instead of flat.
#'
#' Other models raise an error explaining why; fit them with \pkg{brms}.
#'
#' @section How the posterior is computed:
#' [brm()] hands `MetaBeta.sample()` of the Python package the data frame, the formula
#' with every function call evaluated into a column, and the priors in the data's
#' units. Python preprocesses the data (it imputes missing values, winsorizes
#' outliers and takes the most frequent level as reference), standardizes it and
#' returns the draws, which come back under the names of \pkg{brms}. Priors on the
#' intercept, on the main effects of a product, and beside random slopes on
#' `sd(Intercept)` and the correlations apply at the predictor means, as
#' [get_prior()] states.
#'
#' With `algorithm = "sampling"` (the default), the network's posterior is the
#' proposal of independence Metropolis-Hastings chains that target the exact
#' posterior, so `Rhat` and the effective sample sizes are genuine MCMC
#' diagnostics. A low acceptance rate is reported as a warning. Importance sampling
#' is the alternative (`control = list(refine = "is")`).
#'
#' @section Many fits:
#' [brm_multiple()] fits a list of datasets, priors or formulas. Lists of datasets
#' and priors run in one batched call, which is several times faster than a loop on
#' a GPU, and [flagged()] finds the fits to redo.
#'
#' @section Differences to brms:
#' * Stan tuning arguments (`cores`, `backend`, `init`, entries of `control`
#'   other than `refine` and `random_walk`, ...) are ignored. Functions that need
#'   Stan, and brms functions for features metabeta cannot fit, raise an error that
#'   says so.
#' * [brm_multiple()] returns a list of fits and does not pool them.
#' * The draws contain neither `lprior` nor `lp__`, and `sample_prior = "only"`
#'   raises an error.
#' * Fitted models have class `c("metabetafit", "brmsfit")`, so packages that use
#'   generic functions (\pkg{posterior}, \pkg{bayesplot}, \pkg{loo},
#'   \pkg{tidybayes}, ...) accept them. Load metabeta instead of \pkg{brms}, not
#'   alongside it.
#'
#' @section Options:
#' * `metabeta.device`: torch device of the network, `"cpu"` (default) or e.g.
#'   `"cuda"`. It also picks the PyTorch build that \pkg{reticulate} installs, so
#'   set it before the first fit of a session. A value of the environment variable
#'   `UV_TORCH_BACKEND` set by you wins.
#' * `metabeta.python_requirement`: Python requirement installed by reticulate
#'   (default `"metabeta>=0.11.1"`); set it before `library(metabeta)`.
#' * `metabeta.verbose`: show checkpoint download progress.
#' * `metabeta.random_walk`: the default of `control = list(random_walk = ...)` in
#'   [brm()] (default `FALSE`).
#'
#' @keywords internal
"_PACKAGE"

#' @importFrom stats coef fitted formula family model.frame nobs predict residuals update
#'   gaussian binomial poisson rnorm rbinom rpois dnorm dbinom dpois dt pt plogis qlogis
#' @importFrom ggplot2 .data
NULL
