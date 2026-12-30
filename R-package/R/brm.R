# brm(): fit a model, and turn the network's draws into draws with brms' names and meaning.

#' Fit Bayesian generalized linear multilevel models with metabeta
#'
#' Fits a generalized linear mixed model with the pretrained amortized posterior
#' estimator `metabeta`, with the interface of `brms::brm()`. Arguments that only
#' tune Stan (`cores`, `backend`, `init`, ...) are ignored; arguments requesting
#' features metabeta cannot provide raise an error. `mb()` is the same function
#' under metabeta's own name.
#'
#' With `algorithm = "sampling"` (the default), 4 Metropolis-Hastings chains
#' that use the network's posterior as proposal run `iter - warmup` iterations
#' each after a short burn-in, and every `thin`-th draw is kept. The
#' variational algorithms (`"meanfield"`, `"fullrank"`, `"pathfinder"`) and
#' `"laplace"` return the network's posterior without this correction.
#'
#' `control = list(refine = "is")` corrects the draws by importance sampling
#' instead: it weights them by the exact posterior and resamples them to equal
#' weights. The result keeps the layout of 4 chains, but `Rhat` does not diagnose
#' it. The Pareto k of the weights does, and above 0.7 metabeta returns the
#' network's posterior without correction and warns. [brm_multiple()] uses it by
#' default for a list of datasets.
#'
#' Where the network's proposal fits the posterior poorly, the chains repeat few
#' draws and a warning says so. `control = list(random_walk = TRUE)` then
#' continues those chains with random-walk Metropolis-Hastings moves on the same
#' target.
#'
#' @param formula A model formula, `brmsformula` or string; see [brmsformula()].
#' @param data A data frame containing all model variables.
#' @param family `gaussian()`, `bernoulli()`, `binomial()` (one trial) or
#'   `poisson()`, as a family object, function or string.
#' @param prior Priors created by [prior()] or [set_prior()]; `NULL` uses the
#'   defaults listed by [get_prior()].
#' @param sample_prior `"yes"` to store prior draws as variables `prior_*` as
#'   well, `"only"` to draw from the prior only.
#' @param drop_unused_levels Ignored: metabeta always drops unused factor levels.
#' @param fit A previous fit whose formula, data, family and priors are reused.
#' @param chains,iter,warmup,thin The model yields
#'   `chains * ceiling((iter - warmup) / thin)` draws. With
#'   `algorithm = "sampling"`, `chains` is always 4; any other value is ignored
#'   with a warning.
#' @param algorithm `"sampling"`, or `"meanfield"`, `"fullrank"`,
#'   `"pathfinder"`, `"laplace"` for the network's posterior without correction.
#' @param seed Seed; `NA` takes one from R's random numbers, so `set.seed()`
#'   makes fits reproducible.
#' @param file File to save the fit to, or to read it from if it exists. A fit
#'   read back refits with its seed on its first prediction.
#' @param file_compress Compression passed to [saveRDS()].
#' @param file_refit `"never"`, `"always"` or `"on_change"` (refit when data,
#'   formula, family or priors changed).
#' @param empty If `TRUE`, return the model without fitting it.
#' @param control A list. `refine` is the correction of the network's posterior:
#'   `"imh"` (Metropolis-Hastings, the default) or `"is"` (importance sampling).
#'   `random_walk = TRUE` continues the Metropolis-Hastings chains with
#'   random-walk moves where their effective sample size is low (see Details), so
#'   it implies `"imh"`; the default is the option `metabeta.random_walk`
#'   (`FALSE`). Other entries, which tune Stan, are ignored.
#' @param save_pars With `save_pars(all = TRUE)` (as brms requires for
#'   [bridge_sampler()]), the marginal likelihood is computed during the fit, so
#'   that [bridge_sampler()] returns at once instead of repeating the fit.
#' @param save_all_pars Deprecated alias of `save_pars = save_pars(all = TRUE)`.
#' @param autocor,data2,cov_ranef,stanvars,stan_funs Not supported; must be `NULL`.
#' @param sparse,knots,save_ranef,save_mevars,init,inits,cores,threads,opencl,normalize,backend,future,silent,save_model,stan_model_args,rename
#'   Ignored.
#' @param ... Ignored.
#' @return An object of class `c("metabetafit", "brmsfit")`.
#' @seealso [brm_multiple()] for many datasets, priors or formulas in one call.
#' @examples
#' \dontrun{
#' data("sleepstudy", package = "lme4")
#' fit <- brm(Reaction ~ Days + (Days | Subject), data = sleepstudy)
#' summary(fit)
#' }
#' @export
brm <- function(formula, data, family = gaussian(), prior = NULL, autocor = NULL,
                data2 = NULL, cov_ranef = NULL, sample_prior = "no", sparse = NULL,
                knots = NULL, drop_unused_levels = TRUE, stanvars = NULL,
                stan_funs = NULL, fit = NA, save_pars = getOption("brms.save_pars", NULL),
                save_ranef = NULL, save_mevars = NULL, save_all_pars = NULL, init = NULL,
                inits = NULL, chains = 4, iter = getOption("brms.iter", 2000),
                warmup = floor(iter / 2), thin = 1, cores = getOption("mc.cores", 1),
                threads = getOption("brms.threads", NULL),
                opencl = getOption("brms.opencl", NULL),
                normalize = getOption("brms.normalize", TRUE), control = NULL,
                algorithm = getOption("brms.algorithm", "sampling"),
                backend = getOption("brms.backend", "rstan"),
                future = getOption("future", FALSE), silent = 1, seed = NA,
                save_model = NULL, stan_model_args = list(), file = NULL,
                file_compress = TRUE, file_refit = getOption("brms.file_refit", "never"),
                empty = FALSE, rename = TRUE, ...) {
  data_name <- if (missing(data)) "NULL" else deparse1(substitute(data))
  family_given <- !missing(family)

  # a fit saved earlier
  file_refit <- match.arg(file_refit, c("never", "always", "on_change"))
  if (!is.null(file) && !grepl("\\.rds$", file)) file <- paste0(file, ".rds")
  cached <- if (!is.null(file) && file_refit != "always" && file.exists(file)) readRDS(file)
  if (!is.null(cached) && file_refit == "never") return(cached)

  # arguments
  for (arg in c("autocor", "data2", "cov_ranef", "stanvars", "stan_funs")) {
    if (length(get(arg))) stop2("Argument '", arg, "' is not supported by metabeta. Use brms::brm() instead.")
  }
  if (is.logical(sample_prior)) sample_prior <- if (sample_prior) "yes" else "no"
  sample_prior <- match.arg(sample_prior, c("no", "yes", "only"))
  algorithm <- match.arg(algorithm, c("sampling", "meanfield", "fullrank", "pathfinder", "laplace"))
  if (chains < 1 || thin < 1 || warmup < 0 || iter <= warmup) {
    stop2("Arguments 'chains' and 'thin' must be positive and 'iter' larger than 'warmup'.")
  }
  if (sample_prior == "only") {
    stop2("metabeta cannot draw from the prior alone (sample_prior = 'only'). Use brms::brm() for prior predictive checks.")
  }
  if (algorithm == "sampling" && chains != IMH_CHAINS) {
    warning2("metabeta returns its draws in the layout of ", IMH_CHAINS, " chains, so 'chains = ", chains, "' is ignored.")
    chains <- IMH_CHAINS
  }
  if (is.brmsfit(fit)) {
    formula <- fit$formula
    data <- fit$data
    family <- fit$family
    prior <- fit$metabeta$user_prior
    data_name <- fit$data.name
    family_given <- TRUE
  }

  # the model
  model <- translate_model(formula, data, family, family_given)
  model$priors <- python_priors(prior, model)
  if (!is.null(cached) && !needs_refit(cached, model, prior)) return(cached)

  out <- new_metabetafit(model, prior, data_name, algorithm, file)
  out$prior <- prior_table(model, prior)
  out$metabeta$sample_prior <- sample_prior
  out$metabeta[c("refine", "random_walk")] <- correction(control, default = "imh")
  out$metabeta$compute_evidence <- isTRUE(save_pars$all) || isTRUE(save_all_pars)
  out$stan_args <- list(chains = chains, iter = iter, warmup = warmup, thin = thin)
  if (empty) return(out)
  out$metabeta$seed <- if (is.na(seed)) sample.int(.Machine$integer.max, 1) else seed
  sampled <- sample_fit(out)
  report_data_changes(list(sampled), list(names(model$data)))
  report_safeguards(list(sampled), n_samples(out))
  out <- add_draws(out, sampled)
  if (!is.null(file)) saveRDS(out, file = file, compress = file_compress)
  out
}

#' @rdname brm
#' @export
mb <- brm

# How the network's posterior is corrected: refine, "imh" (Metropolis-Hastings) or "is" (importance
# sampling), and whether random-walk moves continue the chains, which implies "imh".
correction <- function(control, default) {
  random_walk <- isTRUE(control$random_walk %||% getOption("metabeta.random_walk", FALSE))
  refine <- control$refine %||% if (random_walk) "imh" else default
  if (!isTRUE(refine %in% c("imh", "is"))) {
    stop2("Entry 'refine' of 'control' must be 'imh' (Metropolis-Hastings) or 'is' (importance sampling).")
  }
  if (random_walk && refine == "is") {
    stop2("random_walk = TRUE continues Metropolis-Hastings chains, so it needs refine = 'imh' in 'control'.")
  }
  list(refine = refine, random_walk = random_walk)
}

needs_refit <- function(cached, model, prior) {
  !identical(deparse1(cached$formula$formula), deparse1(model$formula$formula)) ||
    !identical(cached$family$family, model$family$family) ||
    !identical(cached$metabeta$user_prior, prior) ||
    !isTRUE(all.equal(cached$data, model$frame, check.attributes = FALSE))
}

# A fitted model without draws, with the elements of a brmsfit object.
new_metabetafit <- function(model, user_prior, data_name, algorithm, file) {
  data <- model$frame
  attr(data, "data_name") <- data_name
  structure(
    list(
      formula = model$formula, data = data, prior = empty_prior(), data2 = list(),
      model = "", algorithm = algorithm, backend = "metabeta", stan_args = list(),
      fit = NULL, criteria = list(), file = file, family = model$family, ranef = NULL,
      data.name = data_name,
      version = list(brms = package_version("2.23.0"), metabeta = utils::packageVersion("metabeta")),
      metabeta = list(model = model, user_prior = user_prior)
    ),
    class = c("metabetafit", "brmsfit")
  )
}

# Store the draws Python sampled for the model (python_sample()'s output), under brms' names, in
# x$fit.
add_draws <- function(x, out) {
  mb <- x$metabeta
  model <- mb$model
  args <- x$stan_args
  n_iter <- args$iter - args$warmup
  variables <- brms_variables(model, out)
  if (mb$sample_prior == "yes") variables <- c(variables, prior_variables(model, x$prior, n_samples(x)))

  # the group-level effects, described as in brms
  prefix <- paste0("sd_", model$group, "__")
  re <- substring(names(variables)[startsWith(names(variables), prefix)], nchar(prefix) + 1)
  x$ranef <- data.frame(
    id = 1, group = model$group, gn = 1L, coef = re, cn = seq_along(re), resp = "", dpar = "",
    nlpar = "", cor = model$correlated && length(re) > 1, type = "", by = "", cov = "", dist = "gaussian"
  )
  attr(x$ranef, "levels") <- stats::setNames(list(model$levels), model$group)

  # The draws are chain-major: chain c holds draws (c - 1) * n_iter + 1:n_iter.
  M <- do.call(cbind, variables)
  draws_array <- array(M, dim = c(n_iter, args$chains, ncol(M)), dimnames = list(NULL, NULL, colnames(M)))
  x$fit <- posterior::as_draws_array(draws_array[seq(1, n_iter, by = args$thin), , , drop = FALSE])

  burnin <- if (out$method == "imh") out$burnin else 0
  x$metabeta[c("method", "safeguards", "iter", "warmup", "thin")] <- list(out$method, out$safeguards, n_iter + burnin, burnin, args$thin)
  x$metabeta$evidence <- out$evidence
  # Python's result, for predictions; copies of the fit share it, and saveRDS() keeps a null pointer
  x$metabeta$python <- list2env(out[c("result", "row")])
  x$stan_args$seed <- mb$seed
  x
}

# The number of draws Python returns, before thinning.
n_samples <- function(x) x$stan_args$chains * (x$stan_args$iter - x$stan_args$warmup)

# MetaBeta.sample on the fit's model; the same seed gives the same draws. By default, the evidence
# is computed if the fit was to save all parameters.
sample_fit <- function(x, evidence = needs_evidence(x)) {
  model <- x$metabeta$model
  sample_with(python_sample, x, model$data, model$priors, evidence)
}

needs_evidence <- function(x) isTRUE(x$metabeta$compute_evidence) && n_samples(x) >= 64

# One MetaBeta.sample call for fits that differ in their data or their priors (`by`) only.
sample_batch <- function(fits, by) {
  models <- lapply(fits, function(x) x$metabeta$model)
  first <- models[[1]]
  shared <- c("python_formula", if (by == "data") "priors")
  if (!all(vapply(models, function(m) identical(m[shared], first[shared]), TRUE))) {
    stop2("The formula or the priors stand for other columns in some of the datasets, so one call cannot fit them all. Fit them one by one with brm().")
  }
  data <- if (by == "data") lapply(models, `[[`, "data") else first$data
  priors <- if (by == "prior") lapply(models, `[[`, "priors") else first$priors
  sample_with(python_sample_many, fits[[1]], data, priors, needs_evidence(fits[[1]]))
}

# python_sample() or python_sample_many() under the settings of the fit `x`.
sample_with <- function(python, x, data, priors, evidence) {
  mb <- x$metabeta
  # a fit saved by version 0.10 has no 'refine'
  refine <- if (x$algorithm == "sampling") mb$refine %||% "imh" else FALSE
  tryCatch(
    python(data, mb$model$python_formula, priors, mb$model$likelihood, n_samples(x),
      refine = refine, random_walk = identical(refine, "imh") && isTRUE(mb$random_walk),
      evidence = evidence, seed = mb$seed),
    error = explain_python_error
  )
}

# The fit's Python result. A fit read back by readRDS() holds a null pointer, so its first
# prediction reruns the fit's MetaBeta.sample call and keeps the result if its draws are the stored
# ones; the fit's copies share it.
python_result <- function(x) {
  holder <- x$metabeta$python
  if (is.null(holder)) stop2("Predictions need the draws of one fit by brm(); this fit has none or combines several fits.")
  if (!inherits(holder$result, "python.builtin.object") || !reticulate::py_is_null_xptr(holder$result)) {
    return(holder$result)
  }
  if (isTRUE(x$metabeta$batch)) {
    stop2(
      "This saved fit comes from a list of fits by brm_multiple(), whose seed reproduces the whole ",
      "list only, so it cannot predict. Refit it with update()."
    )
  }
  out <- sample_fit(x, evidence = FALSE)
  refit <- do.call(cbind, brms_variables(x$metabeta$model, out))[kept_draws(x), , drop = FALSE]
  if (!isTRUE(all.equal(unname(refit), unname(as.matrix(x, variable = colnames(refit)))))) {
    stop2(
      "This saved fit's refit gives other draws than the stored ones (e.g. after an update of ",
      "metabeta), so it cannot predict. Refit it with update()."
    )
  }
  holder$row <- out$row
  holder$result <- out$result
}

# From Python's draws to brms' --------------------------------------------------------

# Named list of draws in brms' variable order: b_*, sd_*, cor_*, sigma, r_*. A group's
# effect r is Python's group coefficient minus the fixed effect.
brms_variables <- function(model, out) {
  g <- model$group
  draws <- out$draws
  names <- names(draws)
  random <- startsWith(names, "\u03c3_") & names != "\u03c3_Residual"
  correlation <- startsWith(names, "Corr(")
  coef <- function(k) brms_coef(k, model$categorical)
  out_vars <- list()
  for (k in names[!random & !correlation & names != "\u03c3_Residual"]) out_vars[[paste0("b_", coef(k))]] <- draws[[k]]
  terms <- substring(names[random], 3)
  for (k in terms) out_vars[[paste0("sd_", g, "__", coef(k))]] <- draws[[paste0("\u03c3_", k)]]
  # brms has no correlations of uncorrelated effects; Python's are those at the predictors' zero
  for (k in names[correlation & model$correlated]) {
    pair <- strsplit(sub("^Corr\\((.*)\\)$", "\\1", k), ", ", fixed = TRUE)[[1]]
    out_vars[[paste0("cor_", g, "__", coef(pair[1]), "__", coef(pair[2]))]] <- draws[[k]]
  }
  out_vars$sigma <- draws[["\u03c3_Residual"]]
  groups <- out$groups
  levels <- gsub("[ \t\r\n]", ".", model$levels)  # as in brms
  for (k in terms) {
    for (l in seq_along(levels)) {
      column <- groups$group == model$levels[l] & groups$term == k
      out_vars[[paste0("r_", g, "[", levels[l], ",", coef(k), "]")]] <- groups$values[, column] - draws[[k]]
    }
  }
  out_vars
}

# brms' name of a Python coefficient: Python's dummy '<column>_<level>' is brms'
# '<column><level>', in a product too ('f_b c:x' -> 'fbc:x').
brms_coef <- function(name, categorical) {
  parts <- strsplit(name, ":", fixed = TRUE)[[1]]
  for (i in seq_along(parts)) {
    column <- categorical[startsWith(parts[i], paste0(categorical, "_"))]
    if (length(column)) {
      column <- column[which.max(nchar(column))]
      parts[i] <- paste0(column, substring(parts[i], nchar(column) + 2))
    }
  }
  rename_coef(paste(parts, collapse = ":"))
}
