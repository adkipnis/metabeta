# Prior draws and densities, and access to the draws of a fit (as_draws_*(), as.matrix(),
# posterior_summary(), rhat(), ...).

# Prior draws -------------------------------------------------------------------------

# Draws from a parsed prior; standard deviations are truncated at zero.
rprior <- function(n, p, truncate = FALSE) {
  x <- switch(p$dist,
    normal = rnorm(n, p$args$mu, p$args$sigma),
    student_t = p$args$mu + p$args$sigma * stats::rt(n, p$args$nu),
    exponential = stats::rexp(n, p$args$lambda)
  )
  if (truncate) abs(x) else x
}

# Prior draws stored as variables "prior_*" (sample_prior = "yes"), from the fit's prior
# table in the data's units, each on the parameter its prior applies to. As in brms there
# is one variable per prior statement: e.g. prior_b for a class-wide prior, prior_b_x for a
# prior on coefficient x.
prior_variables <- function(model, table, S) {
  g <- model$group
  out <- list()
  intercept <- table$prior[table$class == "Intercept"]
  if (length(intercept)) out$prior_Intercept <- rprior(S, parse_prior(intercept))
  for (i in which(table$class %in% c("b", "sd") & nzchar(table$coef))) {
    vectorized <- table$source[i] == "(vectorized)"
    name <- if (table$class[i] == "b") {
      if (vectorized) "prior_b" else paste0("prior_b_", table$coef[i])
    } else {
      if (vectorized) paste0("prior_sd_", g) else paste0("prior_sd_", g, "__", table$coef[i])
    }
    if (is.null(out[[name]])) out[[name]] <- rprior(S, parse_prior(table$prior[i]), truncate = table$class[i] == "sd")
  }
  cor <- table$prior[table$class == "cor" & table$group == g]
  if (length(cor)) {
    # the marginal of one correlation under LKJ(eta) is a scaled Beta(a, a)
    a <- parse_prior(cor)$args$eta - 1 + sum(table$class == "sd" & nzchar(table$coef)) / 2
    out[[paste0("prior_cor_", g)]] <- 2 * stats::rbeta(S, a, a) - 1
  }
  sigma <- table$prior[table$class == "sigma"]
  if (length(sigma)) out$prior_sigma <- rprior(S, parse_prior(sigma), truncate = TRUE)
  out
}

# Access to the draws -----------------------------------------------------------------

# The draws of a fit, optionally of some variables. 'pars' is brms' deprecated way of
# selecting variables by regular expression.
get_draws <- function(x, variable = NULL, pars = NULL, regex = FALSE) {
  if (is.null(x$fit)) stop2("The model does not contain posterior draws.")
  if (is.null(variable) && length(pars) && !all(is.na(pars))) {
    variable <- pars
    regex <- TRUE
  }
  if (is.null(variable)) return(x$fit)
  posterior::subset_draws(x$fit, variable = variable, regex = regex)
}

#' @export
variables.metabetafit <- function(x, ...) posterior::variables(get_draws(x))

#' @export
ndraws.metabetafit <- function(x) if (is.null(x$fit)) 0L else posterior::ndraws(x$fit)

#' @export
nchains.metabetafit <- function(x) if (is.null(x$fit)) 0L else posterior::nchains(x$fit)

#' @export
niterations.metabetafit <- function(x) if (is.null(x$fit)) 0L else posterior::niterations(x$fit)

#' @export
nvariables.metabetafit <- function(x, ...) if (is.null(x$fit)) 0L else posterior::nvariables(x$fit)

#' @export
nsamples.metabetafit <- function(object, subset = NULL, incl_warmup = FALSE, ...) ndraws(object)

#' Transform metabeta fits to draws objects
#'
#' Methods for the \pkg{posterior} generics, with the variable names of
#' \pkg{brms} (`b_Intercept`, `sd_Subject__Days`, `r_Subject[308,Days]`, ...).
#'
#' @param x A fitted model.
#' @param variable Names of variables to extract.
#' @param regex Treat `variable` as regular expressions?
#' @param inc_warmup Ignored: metabeta stores no warmup draws.
#' @param ... Ignored.
#' @return A \pkg{posterior} draws object of the format the method names.
#' @name draws-brms
NULL

#' @rdname draws-brms
#' @export
as_draws.metabetafit <- function(x, variable = NULL, regex = FALSE, inc_warmup = FALSE, ...) {
  posterior::as_draws_array(get_draws(x, variable, regex = regex))
}

#' @rdname draws-brms
#' @export
as_draws_array.metabetafit <- function(x, variable = NULL, regex = FALSE, inc_warmup = FALSE, ...) {
  posterior::as_draws_array(get_draws(x, variable, regex = regex))
}

#' @rdname draws-brms
#' @export
as_draws_df.metabetafit <- function(x, variable = NULL, regex = FALSE, inc_warmup = FALSE, ...) {
  posterior::as_draws_df(get_draws(x, variable, regex = regex))
}

#' @rdname draws-brms
#' @export
as_draws_matrix.metabetafit <- function(x, variable = NULL, regex = FALSE, inc_warmup = FALSE, ...) {
  posterior::as_draws_matrix(get_draws(x, variable, regex = regex))
}

#' @rdname draws-brms
#' @export
as_draws_list.metabetafit <- function(x, variable = NULL, regex = FALSE, inc_warmup = FALSE, ...) {
  posterior::as_draws_list(get_draws(x, variable, regex = regex))
}

#' @rdname draws-brms
#' @export
as_draws_rvars.metabetafit <- function(x, variable = NULL, regex = FALSE, inc_warmup = FALSE, ...) {
  posterior::as_draws_rvars(get_draws(x, variable, regex = regex))
}

#' @export
as.matrix.metabetafit <- function(x, pars = NA, variable = NULL, draw = NULL, subset = NULL, ...) {
  draws <- posterior::as_draws_matrix(get_draws(x, variable, pars))
  out <- matrix(draws, nrow = nrow(draws), dimnames = list(NULL, colnames(draws)))
  draw <- draw %||% subset
  if (is.null(draw)) out else out[draw, , drop = FALSE]
}

#' @export
as.data.frame.metabetafit <- function(x, row.names = NULL, optional = TRUE, pars = NA,
                                      variable = NULL, draw = NULL, subset = NULL, ...) {
  as.data.frame(as.matrix.metabetafit(x, pars, variable, draw, subset), optional = optional)
}

#' @export
as.array.metabetafit <- function(x, pars = NA, variable = NULL, draw = NULL, subset = NULL, ...) {
  out <- unclass(posterior::as_draws_array(get_draws(x, variable, pars)))
  draw <- draw %||% subset
  if (!is.null(draw)) out <- out[draw, , , drop = FALSE]
  dimnames(out) <- list(iteration = NULL, chain = paste0("chain:", seq_len(dim(out)[2])), variable = dimnames(out)[[3]])
  out
}

#' Extract posterior draws (deprecated)
#'
#' As in \pkg{brms}; use [as_draws_df()] instead.
#'
#' @param x A fitted model.
#' @param pars Regular expressions of variable names.
#' @param fixed Match `pars` exactly?
#' @param add_chain Add columns `chain` and `iter`?
#' @param subset,as.matrix,as.array,... See \pkg{brms}.
#' @return A data frame of draws.
#' @export
posterior_samples <- function(x, pars = NA, ...) UseMethod("posterior_samples")

#' @rdname posterior_samples
#' @export
posterior_samples.metabetafit <- function(x, pars = NA, fixed = FALSE, add_chain = FALSE,
                                          subset = NULL, as.matrix = FALSE, as.array = FALSE, ...) {
  draws <- if (fixed) get_draws(x, variable = pars) else get_draws(x, pars = pars)
  if (as.array) return(unclass(posterior::as_draws_array(draws)))
  out <- matrix(posterior::as_draws_matrix(draws), ncol = posterior::nvariables(draws), dimnames = list(NULL, posterior::variables(draws)))
  if (!is.null(subset)) out <- out[subset, , drop = FALSE]
  if (as.matrix) return(out)
  out <- as.data.frame(out, optional = TRUE)
  if (add_chain) {
    out$chain <- factor(rep(seq_len(nchains(x)), each = niterations(x)))
    out$iter <- rep(seq_len(niterations(x)), nchains(x))
  }
  out
}

#' Summarize posterior draws
#'
#' Columns `Estimate`, `Est.Error` and quantiles, as in \pkg{brms}. Works for
#' fitted models, matrices (draws in rows), 3D arrays (draws in the first
#' dimension) and draws objects.
#'
#' @param x A fitted model or draws.
#' @param probs Quantiles to compute.
#' @param robust Use median and MAD instead of mean and SD?
#' @param pars,variable Variables to summarize.
#' @param ... Further arguments passed to methods.
#' @return A matrix, or a 3D array for 3D input.
#' @export
posterior_summary <- function(x, ...) UseMethod("posterior_summary")

#' @rdname posterior_summary
#' @export
posterior_summary.default <- function(x, probs = c(0.025, 0.975), robust = FALSE, ...) {
  if (posterior::is_draws(x)) x <- matrix(posterior::as_draws_matrix(x), ncol = posterior::nvariables(x), dimnames = list(NULL, posterior::variables(x)))
  if (length(dim(x)) != 3) return(summarise_matrix(x, probs, robust))
  # array [draws, rows, columns] -> array [rows, statistics, columns]
  out <- vapply(seq_len(dim(x)[3]), function(k) summarise_matrix(x[, , k], probs, robust), matrix(0, dim(x)[2], 2 + length(probs)))
  dimnames(out) <- list(dimnames(x)[[2]], c("Estimate", "Est.Error", paste0("Q", probs * 100)), dimnames(x)[[3]])
  out
}

#' @rdname posterior_summary
#' @export
posterior_summary.metabetafit <- function(x, pars = NA, variable = NULL, probs = c(0.025, 0.975),
                                          robust = FALSE, ...) {
  summarise_matrix(as.matrix.metabetafit(x, pars, variable), probs, robust)
}

#' @export
posterior_interval.metabetafit <- function(object, pars = NA, variable = NULL, prob = 0.95, ...) {
  rstantools::posterior_interval(as.matrix.metabetafit(object, pars, variable), prob = prob)
}

#' @export
rhat.metabetafit <- function(x, pars = NULL, ...) rhat_values(get_draws(x, pars = pars))

#' @export
neff_ratio.metabetafit <- function(object, pars = NULL, ...) neff_ratios(get_draws(object, pars = pars))

rhat_values <- function(draws) {
  stats::setNames(posterior::summarise_draws(draws, rhat = posterior::rhat)$rhat, posterior::variables(draws))
}

neff_ratios <- function(draws) {
  ess <- posterior::summarise_draws(draws, ess = posterior::ess_bulk)$ess
  stats::setNames(ess / posterior::ndraws(draws), posterior::variables(draws))
}

#' Extract prior draws
#'
#' Prior draws stored with `sample_prior = "yes"`, named without the `prior_`
#' prefix, as in \pkg{brms}.
#'
#' @param x A fitted model.
#' @param variable,pars Parameters whose prior draws to extract; matched to the
#'   prior draws by the longest prefix.
#' @param ... Ignored.
#' @return A data frame of draws.
#' @export
prior_draws <- function(x, ...) UseMethod("prior_draws")

#' @rdname prior_draws
#' @export
prior_draws.metabetafit <- function(x, variable = NULL, pars = NULL, ...) {
  names <- grep("^prior_", variables(x), value = TRUE)
  if (!length(names)) return(data.frame())
  draws <- as.data.frame(as.matrix.metabetafit(x, variable = names))
  names(draws) <- sub("^prior_", "", names)
  variable <- variable %||% pars
  if (is.null(variable)) return(draws)
  out <- list()
  for (v in variable) {
    matches <- names(draws)[startsWith(v, names(draws))]
    # the prior of the intercept applies at the predictor means, so not to b_Intercept
    if (!length(matches) || v == "b_Intercept") next
    out[[v]] <- sample(draws[[matches[which.max(nchar(matches))]]])
  }
  data.frame(out, check.names = FALSE)
}

#' @rdname prior_draws
#' @export
prior_samples <- function(x, ...) prior_draws(x, ...)
