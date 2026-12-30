# Predictions: posterior_predict(), posterior_epred(), posterior_linpred(), log_lik(),
# predict(), fitted() and residuals(). Python computes them from the fit's result
# (MetaBeta.predict and MetaBeta.log_lik), and R keeps the fit's draws among them.

# The fit's draws among Python's: chain-major chains of iter - warmup draws, thinned.
kept_draws <- function(x) {
  args <- x$stan_args
  n_iter <- args$iter - args$warmup
  c(outer(seq(1, n_iter, by = args$thin), n_iter * (seq_len(args$chains) - 1), "+"))
}

# Draws x rows matrix of Python's predictions of `kind` ("linear", "mean", "response") or of its
# log-likelihood ("loglik"), for the fitted data or `newdata`, on the draws `ndraws` or `draw_ids`
# select.
python_draws <- function(object, newdata, re_formula, kind, ndraws = NULL, draw_ids = NULL,
                         allow_new_levels = FALSE, sample_new_levels = "gaussian", ...) {
  model <- object$metabeta$model
  random <- keeps_group_effects(model, re_formula)
  if (!identical(sample_new_levels, "gaussian")) {
    stop2("metabeta draws the effects of new levels from the population distribution only (sample_new_levels = 'gaussian').")
  }
  data <- if (!is.null(newdata)) prediction_data(model, newdata, kind == "loglik", random, allow_new_levels)
  values <- python_predict(object, data, kind, random)[kept_draws(object), , drop = FALSE]
  values[select_draws(nrow(values), ndraws, draw_ids), , drop = FALSE]
}

# Python's columns of new data (model_data), with an error for levels of the grouping factor the
# fit did not see unless 'allow_new_levels'.
prediction_data <- function(model, newdata, response, random, allow_new_levels) {
  data <- model_data(model, newdata, response = response, group = random)
  new <- setdiff(as.character(data[[model$group_column]]), model$levels)
  if (length(new) && !allow_new_levels) {
    stop2(
      "Levels ", collapse_comma(unique(new)), " of grouping factor '", model$group, "' cannot be ",
      "found in the fitted model. Consider setting argument 'allow_new_levels' to TRUE."
    )
  }
  data
}

# Whether predictions keep the group effects: all of them under re_formula = NULL or a formula
# with all of the model's group-level terms, none under NA or a formula without any; a formula
# with only some of them raises.
keeps_group_effects <- function(model, re_formula) {
  if (is.null(re_formula)) return(TRUE)
  if (!inherits(re_formula, "formula")) {
    if (isTRUE(is.na(re_formula))) return(FALSE)
    stop2("Argument 're_formula' must be NULL, NA or a formula.")
  }
  rhs <- re_formula[[length(re_formula)]]
  labels <- attr(stats::terms(stats::as.formula(call("~", rhs))), "term.labels")
  if (!any(grepl("|", labels, fixed = TRUE))) return(FALSE)
  terms <- function(formula) {
    spec <- parse_model_formula(brmsformula(formula))
    list(c(if (spec$random_intercept) "1", vapply(spec$random_terms, paste, "", collapse = ":")), spec$group)
  }
  given <- terms(stats::as.formula(call("~", quote(y), rhs), env = environment(re_formula)))
  fitted <- terms(model$formula$formula)
  if (!setequal(given[[1]], fitted[[1]]) || given[[2]] != fitted[[2]]) {
    stop2("metabeta predicts with all group-level terms or none: use re_formula = NULL or NA.")
  }
  TRUE
}

# The observed response for the fitted data or 'newdata'.
observed_response <- function(object, newdata = NULL) {
  if (is.null(newdata)) return(get_y(object))
  model <- object$metabeta$model
  model_data(model, newdata, response = TRUE)[[model$response]]
}

# Draws of sigma; an error for families without it.
sigma_draws <- function(object) {
  if (!"sigma" %in% variables(object)) stop2("This model has no parameter 'sigma'.")
  as.matrix(object, variable = "sigma")[, 1]
}

summarise_predictions <- function(draws, summary, probs, robust) {
  if (!summary) return(draws)
  out <- summarise_matrix(draws, probs, robust)
  rownames(out) <- NULL
  out
}

#' Draws from the posterior predictive and related distributions
#'
#' As in \pkg{brms}: `posterior_predict()` draws new responses,
#' `posterior_epred()` the expected response, `posterior_linpred()` the linear
#' predictor and `log_lik()` the pointwise log-likelihood, each as a draws x
#' observations matrix. `predict()`, `fitted()` and `residuals()` summarize them
#' per observation. metabeta's Python package computes them from the fit, so a
#' fit read back by [readRDS()] refits with its seed on its first prediction. This
#' raises an error for a fit of a list of datasets or priors by [brm_multiple()],
#' whose seed only reproduces the whole list; refit it with
#' [update()][update.metabetafit].
#'
#' @param object A fitted model.
#' @param newdata Data to predict for; by default the data of the fit.
#' @param re_formula Group-level terms to include: `NULL` (all), `NA` or `~0`
#'   (none), or a formula with all of them, such as `~ (1 + x | g)`. A formula
#'   with only some of them raises an error.
#' @param re.form Alias of `re_formula`.
#' @param transform A function applied to the draws.
#' @param ndraws,draw_ids Number of random draws, or specific draws, to use.
#' @param summary Summarize the draws per observation?
#' @param robust Use median and MAD instead of mean and SD?
#' @param probs Quantiles of the summary.
#' @param scale `"response"` or `"linear"`.
#' @param dpar For `posterior_epred()`: `"mu"` or `"sigma"`.
#' @param method For `residuals()`: `"posterior_predict"` or `"posterior_epred"`.
#' @param type For `residuals()`: `"ordinary"` or `"pearson"`.
#' @param prob Probability mass of the interval.
#' @param resp,negative_rt,sort,ntrys,cores,nlpar,incl_thres,pointwise,combine,add_point_estimate
#'   Accepted for compatibility.
#' @param ... `allow_new_levels = TRUE` allows levels of the grouping factor
#'   that were not in the data. Their effects are drawn from the population
#'   distribution, as `sample_new_levels = "gaussian"` does in \pkg{brms}; other
#'   values of `sample_new_levels` raise an error.
#' @return A draws x observations matrix, or a summary with one row per observation.
#' @name predictions
NULL

#' @rdname predictions
#' @export
posterior_predict.metabetafit <- function(object, newdata = NULL, re_formula = NULL, re.form = NULL,
                                          transform = NULL, resp = NULL, negative_rt = FALSE,
                                          ndraws = NULL, draw_ids = NULL, sort = FALSE, ntrys = 5,
                                          cores = NULL, ...) {
  y <- python_draws(object, newdata, re_formula %||% re.form, "response", ndraws, draw_ids, ...)
  if (is.null(transform)) y else transform(y)
}

#' @rdname predictions
#' @export
posterior_epred.metabetafit <- function(object, newdata = NULL, re_formula = NULL, re.form = NULL,
                                        resp = NULL, dpar = NULL, nlpar = NULL, ndraws = NULL,
                                        draw_ids = NULL, sort = FALSE, ...) {
  if (identical(dpar, "sigma")) {
    draws <- select_draws(ndraws(object), ndraws, draw_ids)
    return(matrix(sigma_draws(object)[draws], length(draws), nrow(newdata %||% object$data)))
  }
  python_draws(object, newdata, re_formula %||% re.form, "mean", ndraws, draw_ids, ...)
}

#' @rdname predictions
#' @export
posterior_linpred.metabetafit <- function(object, transform = FALSE, newdata = NULL, re_formula = NULL,
                                          re.form = NULL, resp = NULL, dpar = NULL, nlpar = NULL,
                                          incl_thres = NULL, ndraws = NULL, draw_ids = NULL,
                                          sort = FALSE, ...) {
  python_draws(object, newdata, re_formula %||% re.form, if (transform) "mean" else "linear", ndraws, draw_ids, ...)
}

#' @rdname predictions
#' @export
log_lik.metabetafit <- function(object, newdata = NULL, re_formula = NULL, resp = NULL,
                                ndraws = NULL, draw_ids = NULL, pointwise = FALSE, combine = TRUE,
                                add_point_estimate = FALSE, cores = NULL, ...) {
  python_draws(object, newdata, re_formula, "loglik", ndraws, draw_ids, ...)
}

#' @rdname predictions
#' @export
predict.metabetafit <- function(object, newdata = NULL, re_formula = NULL, transform = NULL,
                                resp = NULL, negative_rt = FALSE, ndraws = NULL, draw_ids = NULL,
                                sort = FALSE, ntrys = 5, cores = NULL, summary = TRUE, robust = FALSE,
                                probs = c(0.025, 0.975), ...) {
  draws <- posterior_predict(object, newdata, re_formula, transform = transform, ndraws = ndraws, draw_ids = draw_ids, ...)
  summarise_predictions(draws, summary, probs, robust)
}

#' @rdname predictions
#' @export
fitted.metabetafit <- function(object, newdata = NULL, re_formula = NULL, scale = c("response", "linear"),
                               resp = NULL, dpar = NULL, nlpar = NULL, ndraws = NULL, draw_ids = NULL,
                               sort = FALSE, summary = TRUE, robust = FALSE, probs = c(0.025, 0.975), ...) {
  draws <- if (match.arg(scale) == "linear") {
    posterior_linpred(object, newdata = newdata, re_formula = re_formula, ndraws = ndraws, draw_ids = draw_ids, ...)
  } else {
    posterior_epred(object, newdata, re_formula, dpar = dpar, ndraws = ndraws, draw_ids = draw_ids, ...)
  }
  summarise_predictions(draws, summary, probs, robust)
}

#' @rdname predictions
#' @export
residuals.metabetafit <- function(object, newdata = NULL, re_formula = NULL, method = "posterior_predict",
                                  type = c("ordinary", "pearson"), resp = NULL, ndraws = NULL,
                                  draw_ids = NULL, sort = FALSE, summary = TRUE, robust = FALSE,
                                  probs = c(0.025, 0.975), ...) {
  method <- match.arg(method, c("posterior_predict", "posterior_epred", "predict", "fitted"))
  draws <- select_draws(ndraws(object), ndraws, draw_ids)
  mu <- posterior_epred(object, newdata, re_formula, draw_ids = draws, ...)
  prediction <- if (method %in% c("posterior_predict", "predict")) {
    posterior_predict(object, newdata, re_formula, draw_ids = draws, ...)
  } else {
    mu
  }
  residual <- -sweep(prediction, 2, observed_response(object, newdata))
  if (match.arg(type) == "pearson") {
    # the family's SD at the expected response
    sd <- switch(object$metabeta$model$likelihood, gaussian = sigma_draws(object)[draws],
      bernoulli = sqrt(mu * (1 - mu)), poisson = sqrt(mu))
    residual <- residual / sd
  }
  summarise_predictions(residual, summary, probs, robust)
}

#' @rdname predictions
#' @export
predictive_error.metabetafit <- function(object, newdata = NULL, re_formula = NULL, re.form = NULL,
                                         method = "posterior_predict", resp = NULL, ndraws = NULL,
                                         draw_ids = NULL, sort = FALSE, ...) {
  residuals(object, newdata, re_formula %||% re.form, method = method, ndraws = ndraws,
    draw_ids = draw_ids, summary = FALSE, ...)
}

#' @rdname predictions
#' @export
predictive_interval.metabetafit <- function(object, prob = 0.9, ...) {
  rstantools::predictive_interval(posterior_predict(object, ...), prob = prob)
}
