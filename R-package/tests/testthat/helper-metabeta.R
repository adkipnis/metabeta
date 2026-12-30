# Shared fixtures. The mock stands in for the Python calls of python.R, so that the R side
# (translation, priors, names, warnings, methods) is tested without Python. It returns what
# Python returns, under Python's names (tests/models/test_r_bridge.py pins them), and records
# what R handed over.

mock_env <- new.env()

# The parts of a formula string as Python's parser reads it: the fixed terms, the random terms
# ("1" as "Intercept"), the grouping column and whether the random effects are correlated.
python_parts <- function(formula) {
  rhs <- sub("^[^~]*~", "", formula)
  bar <- regmatches(rhs, regexec("\\(([^|]+)(\\|\\|?)([^)]+)\\)", rhs))[[1]]
  terms <- function(x) setdiff(trimws(strsplit(x, "+", fixed = TRUE)[[1]]), "")
  fixed <- terms(sub("\\([^)]*\\)", "", rhs))
  random <- terms(bar[2])
  list(
    fixed = setdiff(fixed, c("0", "1", "-1")),
    intercept = !any(c("0", "-1") %in% fixed),
    random = c(if (!any(c("0", "-1") %in% random)) "Intercept", setdiff(random, c("0", "1", "-1"))),
    group = trimws(bar[4]),
    correlated = bar[3] == "|"
  )
}

# Python's coefficient names: a categorical column gives one dummy '<col>_<level>' per level but
# the most frequent, in sorted order, and a product 'a:b' the products of their columns.
python_columns <- function(term, data) {
  columns <- list(character(0))
  for (factor in strsplit(term, ":", fixed = TRUE)[[1]]) {
    x <- data[[factor]]
    own <- factor
    if (is.character(x) || is.factor(x)) {
      x <- as.character(x)
      counts <- table(x)
      own <- paste0(factor, "_", sort(setdiff(names(counts), names(counts)[which.max(counts)])))
    }
    columns <- unlist(lapply(columns, function(prefix) paste0(prefix, if (length(prefix) && nzchar(prefix)) ":", own)))
  }
  columns
}

python_fixed_names <- function(parts, data) {
  c(if (parts$intercept) "Intercept", unlist(lapply(parts$fixed, python_columns, data = data)))
}

mock_sample <- function(data, formula, priors, family, n_samples, refine, random_walk, evidence, seed) {
  set.seed(seed)
  S <- n_samples
  parts <- python_parts(formula)
  m <- length(unique(data[[parts$group]]))
  if (m < 5) stop("ValueError: dataset 0 is outside the checkpoint's limits: ", m, " groups (supported: 5 to 200)\nRun `reticulate::py_last_error()`")
  ffx <- python_fixed_names(parts, data)
  rfx <- parts$random
  draws <- list()
  for (name in ffx) draws[[name]] <- rnorm(S, 0, 0.5)
  for (name in rfx) draws[[paste0("σ_", name)]] <- abs(rnorm(S, 0.5, 0.1))
  if (family == "gaussian") draws[["σ_Residual"]] <- abs(rnorm(S, 0.5, 0.1))
  if (parts$correlated && length(rfx) > 1) {
    for (p in utils::combn(length(rfx), 2, simplify = FALSE)) {
      draws[[sprintf("Corr(%s, %s)", rfx[p[1]], rfx[p[2]])]] <- stats::runif(S, -0.5, 0.5)
    }
  }
  draws <- as.data.frame(draws, check.names = FALSE)
  levels <- sort(unique(as.character(data[[parts$group]])))
  group <- rep(levels, each = length(rfx))
  term <- rep(rfx, length(levels))
  values <- vapply(seq_along(group), function(k) draws[[term[k]]] + rnorm(S, 0, 0.5), numeric(S))
  out <- list(
    draws = draws,
    groups = list(values = matrix(values, S), group = group, term = term),
    method = if (isFALSE(refine) || S < 64) "flow" else refine,
    burnin = 25L,
    safeguards = c(
      if (refine == "is") list(psis_k = 0.3, psis_fallback = FALSE),
      if (refine == "imh") list(accept_rate = 0.5, accept_flag = FALSE, suggested_n_samples = 1000,
        ess_min = 500, ess_flag = FALSE, random_walk_ran = random_walk),
      list(map_z = 1, map_z_flag = FALSE, prior_flag = FALSE, prior_outside = "", size_flag = FALSE,
        size_outside = "")
    ),
    evidence = if (evidence) list(log_evidence = -100 - length(ffx) - length(rfx), psis_k = 0.3, pool_psis_k = 0.2),
    report = list(),
    result = list(n_samples = S, n = nrow(data)),
    row = 1L
  )
  mock_env$call <- list(data = data, formula = formula, priors = priors, family = family,
    n_samples = n_samples, refine = refine, random_walk = random_walk, evidence = evidence, seed = seed)
  mock_env$calls <- c(mock_env$calls, list(mock_env$call))
  mock_env$out <- out
  out
}

# One call for a list of data frames or of priors: the draws of each entry, NULL for a dataset with
# too few groups, and an error if all have. An entry's draws depend on its place, as a seed
# reproduces a batch as a whole.
mock_sample_many <- function(data, formula, priors, family, n_samples, refine, random_walk, evidence, seed) {
  mock_env$many <- list(data = data, formula = formula, priors = priors, family = family,
    n_samples = n_samples, refine = refine, random_walk = random_walk, evidence = evidence, seed = seed)
  one_dataset <- is.data.frame(data)
  outs <- lapply(seq_along(if (one_dataset) priors else data), function(i) {
    tryCatch({
      out <- getOption("metabeta.sampler")$sample(if (one_dataset) data else data[[i]], formula,
        if (one_dataset) priors[[i]] else priors, family, n_samples, refine, random_walk, evidence, seed + i)
      if (one_dataset) out$row <- i
      out
    }, error = identity)
  })
  failed <- vapply(outs, inherits, TRUE, "error")
  if (all(failed)) stop(outs[[1]])
  outs[failed] <- list(NULL)
  mock_env$outs <- outs
  outs
}

# Python's prior table (prior_table): N(100, 25) on the intercept, N(0, 2.5) on the slopes,
# HN(2.5) on the SDs, HT5(10) on sigma and LKJ(1), at the means of the slopes beside them.
mock_prior_table <- function(data, formula, priors, family) {
  parts <- python_parts(formula)
  ffx <- python_fixed_names(parts, data)
  rfx <- parts$random
  slopes <- Filter(function(v) is.numeric(data[[v]]), parts$fixed)  # dummies stay at 0
  at <- if (length(slopes)) paste("mean", paste(slopes, collapse = ", ")) else ""
  row <- function(parameter, family, location, scale, df = NaN, eta = NaN, at = "") {
    data.frame(prior = 0, parameter = parameter, family = family, location = location,
      scale = scale, df = df, eta = eta, at = at)
  }
  rows <- list()
  for (name in ffx) {
    rows[[name]] <- if (name == "Intercept") row(name, "normal", 100, 25, at = at) else row(name, "normal", 0, 2.5)
  }
  for (name in rfx) {
    rows[[paste0("σ_", name)]] <- row(paste0("σ_", name), "halfnormal", 0, 2.5, at = if (name == "Intercept" && length(rfx) > 1) at else "")
  }
  if (family == "gaussian") rows$sigma <- row("σ_Residual", "halfstudent", 0, 10, df = 5)
  if (parts$correlated && length(rfx) > 1) {
    for (p in utils::combn(length(rfx), 2, simplify = FALSE)) {
      name <- sprintf("Corr(%s, %s)", rfx[p[1]], rfx[p[2]])
      rows[[name]] <- row(name, "lkj", NaN, NaN, eta = 1, at = at)
    }
  }
  mock_env$prior_call <- list(data = data, formula = formula, priors = priors, family = family)
  out <- do.call(rbind, rows)
  rownames(out) <- NULL
  out
}

# MetaBeta.predict and MetaBeta.log_lik: one value per draw and row (data = NULL: the fitted
# rows), named by the rows' 0-based positions; log-likelihoods are negative.
mock_predict <- function(result, data, kind, random, seed, row) {
  set.seed(seed)
  n <- if (is.null(data)) result$n else nrow(data)
  out <- matrix(rnorm(result$n_samples * n), result$n_samples, n, dimnames = list(NULL, seq_len(n) - 1))
  mock_env$predict_call <- list(result = result, data = data, kind = kind, random = random, seed = seed, row = row)
  mock_env$predict_calls <- c(mock_env$predict_calls, list(mock_env$predict_call))
  mock_env$predicted <- out
  out
}

mock_log_lik <- function(result, data, random, seed, row) {
  out <- -1 - abs(mock_predict(result, data, "loglik", random, seed, row))
  mock_env$predicted <- out
  out
}

mock_python <- list(sample = mock_sample, sample_many = mock_sample_many, prior_table = mock_prior_table,
  predict = mock_predict, log_lik = mock_log_lik)

# what readRDS() makes of Python's result
null_pointer <- function() {
  null <- structure(new.env(), class = "python.builtin.object")
  assign("pyobj", methods::new("externalptr"), null)
  null
}

with_sampler <- function(sampler, code) {
  old <- options(metabeta.sampler = sampler)
  on.exit(options(old))
  force(code)
}

with_mock <- function(code) with_sampler(mock_python, code)

# a mock that fails the test if Python is asked to sample
no_network <- list(sample = function(...) stop("the network must not be called"), prior_table = mock_prior_table)

# grouped data with continuous, binary and factor predictors and every response type
sim_data <- function(m = 12, n_i = 8, seed = 1) {
  set.seed(seed)
  n <- m * n_i
  g <- factor(rep(sprintf("s%02d", seq_len(m)), each = n_i))
  x <- rnorm(n, 50, 10)
  z <- rbinom(n, 1, 0.4)
  f <- factor(sample(c("a", "b c", "d-e"), n, replace = TRUE))
  u0 <- rnorm(m, 0, 2)[as.integer(g)]
  u1 <- rnorm(m, 0, 0.1)[as.integer(g)]
  eta <- 1 + 0.05 * (x - 50) + 0.5 * z + u0 / 4 + u1 * (x - 50) / 10
  data.frame(
    y = 100 + 10 * eta + rnorm(n, 0, 3),
    yb = rbinom(n, 1, plogis(eta - 1)),
    yc = rpois(n, exp(eta / 2)),
    x = x, z = z, f = f, g = g
  )
}

python_available <- local({
  # Only when the Python tests may run (not on CRAN-like checks, where probing would make
  # reticulate install Python packages). The import happens before any other test touches
  # LAPACK: with R and torch in one conda environment on Windows, whichever loads its
  # OpenMP runtime first wins.
  available <- identical(Sys.getenv("NOT_CRAN"), "true") && tryCatch(
    !is.null(import_api()),
    error = function(e) FALSE
  )
  function() is.null(getOption("metabeta.sampler")) && isTRUE(available)
})

# the mock's draws under safeguards of the test's choice; `at` limits them to the calls whose data
# have these numbers of rows
mock_with <- function(..., at = NULL) {
  changed <- list(...)
  sampler <- mock_python
  sampler$sample <- function(data, ...) {
    out <- mock_sample(data, ...)
    if (is.null(at) || nrow(data) %in% at) out$safeguards[names(changed)] <- changed
    out
  }
  sampler
}

skip_if_no_python <- function() {
  testthat::skip_on_cran()
  if (!isTRUE(tryCatch(python_available(), error = function(e) FALSE))) {
    testthat::skip("metabeta Python package (>= 0.11.1) is not available")
  }
}
