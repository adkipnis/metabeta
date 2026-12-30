# brm_multiple(): the fits of a list of datasets, priors or formulas, and flagged(). brm() builds each
# model; lists of datasets and priors then run in one MetaBeta.sample call.

#' Fit many models in one call
#'
#' Fits a list of datasets, priors or formulas and returns the list of fits.
#' Lists of datasets and of priors run in one batched call of the Python
#' package, which is several times faster than a loop of [brm()] on a GPU
#' (`options(metabeta.device = "cuda")`).
#'
#' Exactly one of `data`, `prior` and `formula` is a list, and all fits share the
#' other arguments:
#'
#' * **Datasets**, e.g. the simulated trials of a power analysis. A dataset that
#'   cannot be fitted leaves `NULL` in its place, and one warning gives the
#'   reasons.
#' * **Priors**, e.g. for a prior sensitivity analysis. `NULL` stands for the
#'   default priors.
#' * **Formulas**, e.g. for a model comparison with [post_prob()] or
#'   [loo_compare()]. They run one after another.
#'
#' @section Correction:
#' A list of datasets uses importance sampling by default
#' (`control = list(refine = "is")`, see [brm()]), as the tutorial of the Python
#' package does for a power analysis. Lists of priors and formulas use
#' Metropolis-Hastings, as [brm()] does. A check that fails gives one warning for
#' the whole call, and [flagged()] returns the positions of the fits to refit.
#'
#' @section Factors:
#' The reference level of a factor is its most frequent level, which can differ
#' between simulated datasets, and so can the names of its coefficients. Thus,
#' code a treatment as 0 and 1.
#'
#' @section Large studies:
#' Every fit holds its draws, about 1.6 MB for 4000 draws of a model with 50
#' groups. Split a very large study into several calls, and keep only the
#' summaries of each.
#'
#' @param formula,data,prior As in [brm()], with a list for one of them. A data
#'   frame, a `brmsprior` and a `brmsformula` count as one object.
#' @param family,sample_prior,algorithm As in [brm()].
#' @param seed Seed of the whole call; `NA` takes one from R's random numbers.
#'   It reproduces the list as a whole, not one of its fits.
#' @param combine Must be `FALSE`: metabeta does not pool fits.
#' @param fit,file Not supported; save the list with [saveRDS()].
#' @param autocor,data2,cov_ranef,stanvars,stan_funs Not supported; must be `NULL`.
#' @param sparse,knots,silent,recompile,file_compress,file_refit Ignored.
#' @param ... Further arguments of [brm()], such as `iter`, `warmup`, `thin`,
#'   `control` and `save_pars`.
#' @return A list of fits as [brm()] returns them, in the order and with the names
#'   of the input. A fit of a list of datasets or priors read back by [readRDS()]
#'   cannot predict, since its seed only reproduces the whole list; refit it with
#'   [update()][update.metabetafit].
#' @seealso [flagged()]
#' @examples
#' \dontrun{
#' data("sleepstudy", package = "lme4")
#' priors <- list(
#'   default = NULL,
#'   tight = prior(normal(0, 2), class = b)
#' )
#' fits <- brm_multiple(Reaction ~ Days + (Days | Subject), data = sleepstudy, prior = priors)
#' lapply(fits, fixef)
#' }
#' @export
brm_multiple <- function(formula, data, family = gaussian(), prior = NULL, data2 = NULL,
                         autocor = NULL, cov_ranef = NULL, sample_prior = c("no", "yes", "only"),
                         sparse = NULL, knots = NULL, stanvars = NULL, stan_funs = NULL, silent = 1,
                         recompile = FALSE, combine = FALSE, fit = NA,
                         algorithm = getOption("brms.algorithm", "sampling"), seed = NA,
                         file = NULL, file_compress = TRUE,
                         file_refit = getOption("brms.file_refit", "never"), ...) {
  data_name <- if (missing(data)) "NULL" else deparse1(substitute(data))
  if (missing(data)) data <- NULL
  if (inherits(data, "mids")) {
    stop2(
      "metabeta does not pool fits of multiply imputed data. Get one fit per completed dataset with ",
      "data = mice::complete(data, \"all\"), or use brms::brm_multiple()."
    )
  }
  if (!isFALSE(combine)) {
    stop2("metabeta does not pool fits (combine = TRUE), so brm_multiple() returns a list of fits. Use brms::brm_multiple() to pool them.")
  }
  if (!is.null(file)) stop2("Argument 'file' is not supported by brm_multiple(). Save the list of fits with saveRDS().")
  if (is.brmsfit(fit)) stop2("Argument 'fit' is not supported by brm_multiple(). Refit a single fit with update().")

  # what differs between the fits
  by <- c("data", "prior", "formula")[c(
    is.list(data) && !is.data.frame(data),
    is.list(prior) && !is.data.frame(prior),
    is.list(formula) && !is.brmsformula(formula)
  )]
  if (length(by) > 1) stop2("Only one of 'data', 'prior' and 'formula' can be a list. Make one call per entry of the other.")
  if (!length(by)) stop2("One of 'data', 'prior' and 'formula' must be a list. Use brm() for a single fit.")
  entries <- get(by)
  n <- length(entries)
  if (!n) return(list())
  names <- names(entries) %||% rep("", n)
  labels <- ifelse(nzchar(names), paste0("'", names, "'"), seq_len(n))
  # an error of a prior or a formula stops the call and names it
  named <- function(i, code) {
    tryCatch(code, error = function(e) {
      stop2(c(prior = "Prior ", formula = "Formula ")[[by]], labels[i], ": ", conditionMessage(e))
    })
  }

  # the models, with the other arguments as brm() takes them
  shared <- list(data2 = data2, autocor = autocor, cov_ranef = cov_ranef, stanvars = stanvars,
    stan_funs = stan_funs, sample_prior = match.arg(sample_prior), algorithm = algorithm, ...)
  if (!missing(family)) shared$family <- family
  shared$control <- correction(shared$control, default = if (by == "data") "is" else "imh")
  shared$empty <- TRUE
  if (is.na(seed)) seed <- sample.int(.Machine$integer.max, 1)
  build <- function(i) {
    f <- if (by == "formula") formula[[i]] else formula
    d <- if (by == "data") data[[i]] else data
    p <- if (by != "prior") prior
    x <- do.call(brm, c(list(quote(f), data = quote(d), prior = quote(p)), shared))
    if (by == "data") data_name <- paste0(data_name, "[[", if (nzchar(names[i])) dQuote(names[i], FALSE) else i, "]]")
    x$data.name <- attr(x$data, "data_name") <- data_name
    x$metabeta[c("seed", "batch")] <- list(seed, by != "formula")
    x
  }
  fits <- warn_once(if (by == "prior") {
    under_priors(build(1), prior, named)
  } else {
    lapply(seq_len(n), function(i) if (by == "data") tryCatch(build(i), error = identity) else named(i, build(i)))
  })

  # the draws; a dataset without them keeps the error brm() gives for it
  ok <- which(!vapply(fits, inherits, TRUE, "error"))
  if (!length(ok)) stop2(conditionMessage(fits[[1]]))
  sampled <- vector("list", n)
  sampled[ok] <- if (by == "formula") {
    lapply(ok, function(i) named(i, sample_fit(fits[[i]])))
  } else {
    sample_batch(fits[ok], by)
  }
  skipped <- which(vapply(sampled, is.null, TRUE))
  if (length(skipped)) {
    reason <- function(i) skip_reason(if (inherits(fits[[i]], "error")) fits[[i]] else tryCatch(sample_fit(fits[[i]]), error = identity))
    warning2("Skipped ", length(skipped), " of ", n, " datasets, which metabeta cannot fit (NULL in their place):",
      listed(labels[skipped], function(k) reason(skipped[k])))
  }
  ok <- setdiff(seq_len(n), skipped)
  outs <- stats::setNames(sampled[ok], labels[ok])
  columns <- lapply(fits[ok], function(x) names(x$metabeta$model$data))
  # the priors share one dataset, whose changes are those of a single fit
  if (by == "prior") report_data_changes(outs[1], columns[1]) else report_data_changes(outs, columns)
  report_safeguards(outs, n_samples(fits[[ok[1]]]))
  rm(outs)
  out <- vector("list", n)
  for (i in ok) {
    out[[i]] <- add_draws(fits[[i]], sampled[[i]])
    sampled[i] <- list(NULL)  # the fit holds the draws now
  }
  stats::setNames(out, names(entries))
}

#' Fits that a refit can improve
#'
#' The positions of the fits in a list by [brm_multiple()] that failed a check
#' which a refit can pass: the Pareto k of importance sampling, the acceptance
#' rate or the effective sample size of the Metropolis-Hastings chains, or the
#' distance to the analytical estimates. Refit them with
#' `control = list(random_walk = TRUE)`.
#'
#' The checks of the chains describe them before the random-walk moves, so a refit
#' can stay flagged although the moves improved its draws. Priors or data outside
#' the range the networks were trained on do not count, since a refit warns again,
#' and neither do datasets without a fit (`NULL`).
#'
#' @param fits A list of fits, or one fit.
#' @return An integer vector of positions in `fits`.
#' @examples
#' \dontrun{
#' fits <- brm_multiple(y ~ x + (1 | g), data = trials)
#' bad <- flagged(fits)
#' fits[bad] <- brm_multiple(y ~ x + (1 | g), data = trials[bad], control = list(random_walk = TRUE))
#' }
#' @export
flagged <- function(fits) {
  if (is.brmsfit(fits)) fits <- list(fits)
  # as MetaBeta.flagged of the Python package
  checks <- c("psis_fallback", "accept_flag", "ess_flag", "map_z_flag")
  unname(which(vapply(fits, function(x) any(unlist(x$metabeta$safeguards[checks])), TRUE)))
}

# The unfitted model `x` under each prior of a list, with one call of Python for their tables.
# `named(i, code)` names the prior an error comes from.
under_priors <- function(x, priors, named) {
  model <- x$metabeta$model
  translated <- lapply(seq_along(priors), function(i) named(i, python_priors(priors[[i]], model)))
  tables <- tryCatch(
    python_prior_tables(model$data, model$python_formula, translated, model$likelihood),
    error = explain_python_error
  )
  Map(function(prior, priors, table) {
    x$metabeta$model$priors <- priors
    x$metabeta["user_prior"] <- list(prior)
    x$prior <- brms_prior_table(table, x$metabeta$model, prior)
    x
  }, unname(priors), translated, tables)
}

# Run `code`, giving each distinct warning once.
warn_once <- function(code) {
  seen <- character(0)
  withCallingHandlers(code, warning = function(w) {
    if (conditionMessage(w) %in% seen) invokeRestart("muffleWarning")
    seen <<- c(seen, conditionMessage(w))
  })
}

# brm()'s error on a dataset in one line, without its explanation of the limits and its advice.
skip_reason <- function(e) {
  msg <- sub("\n\\(d: .*$", "", conditionMessage(e))
  gsub("\\s*\n\\s*", " ", sub(" Use brms::brm\\(\\) for this model\\.$", "", msg))
}
