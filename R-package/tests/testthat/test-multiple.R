# brm_multiple(), with Python mocked: what R hands MetaBeta.sample for a list of datasets, priors or
# formulas, and the list of fits it returns.

# simulated trials whose numbers of groups, and so of rows, differ
trials_of <- function(m, ...) lapply(m, function(k) sim_data(m = k, seed = k)[c("y", "yb", "x", "z", "g", ...)])

multiple_mock <- function(formula, data = sim_data(), ...) {
  with_mock(brm_multiple(formula, data = data, iter = 40, warmup = 20, seed = 3, ...))
}

test_that("a list of datasets is one call of MetaBeta.sample, whose results become fits in its order", {
  trials <- trials_of(c(a = 6, b = 12, c = 8))
  fits <- multiple_mock(y ~ x + (1 | g), data = trials)
  call <- mock_env$many
  expect_identical(call$data, unname(lapply(trials, `[`, c("y", "x", "g"))))
  expect_identical(call$formula, "y ~ x + (1 | g)")
  expect_null(call$priors)
  expect_equal(call$n_samples, 80)
  expect_identical(call$seed, 3)

  expect_type(fits, "list")
  expect_identical(class(fits), "list")
  expect_identical(names(fits), c("a", "b", "c"))
  for (i in 1:3) {
    expect_s3_class(fits[[i]], "metabetafit")
    expect_identical(nobs(fits[[i]]), nrow(trials[[i]]))
    expect_equal(as.matrix(fits[[i]], variable = "b_x")[, 1], mock_env$outs[[i]]$draws$x)
    expect_equal(fits[[i]]$data, trials[[i]][c("y", "x", "g")], ignore_attr = "data_name")
  }
  expect_match(capture.output(suppressWarnings(print(fits$b)))[4], 'Data: data[["b"]] (Number of observations: 96)', fixed = TRUE)
  expect_null(names(multiple_mock(y ~ x + (1 | g), data = unname(trials))))
})

test_that("a list of datasets uses importance sampling unless 'control' or its option say otherwise", {
  correction_of <- function(...) {
    multiple_mock(y ~ x + (1 | g), data = trials_of(c(6, 8)), ...)
    mock_env$many[c("refine", "random_walk")]
  }
  expect_identical(correction_of(), list(refine = "is", random_walk = FALSE))
  expect_identical(correction_of(control = list(refine = "imh")), list(refine = "imh", random_walk = FALSE))
  expect_identical(correction_of(control = list(random_walk = TRUE)), list(refine = "imh", random_walk = TRUE))
  expect_identical(correction_of(algorithm = "laplace"), list(refine = FALSE, random_walk = FALSE))
  old <- options(metabeta.random_walk = TRUE)
  on.exit(options(old))
  expect_identical(correction_of(), list(refine = "imh", random_walk = TRUE))
})

test_that("a dataset that cannot be fitted leaves NULL, and one warning names the reasons", {
  trials <- trials_of(c(6, 3, 8, 9))  # 3 groups are too few for Python
  names(trials) <- c("a", "b", "", "d")
  trials[[3]]$x <- NULL  # fails in R's translation
  warnings <- testthat::capture_warnings(fits <- multiple_mock(y ~ x + (1 | g), data = trials))
  expect_length(warnings, 1)
  expect_match(warnings, "Skipped 2 of 4 datasets", fixed = TRUE)
  expect_match(warnings, "\n  'b': The data lie outside the range metabeta's networks were trained on: 3 groups (supported: 5 to 200)\n", fixed = TRUE)
  expect_match(warnings, "\n  3: The following variables can neither be found in 'data' nor in 'data2': 'x'", fixed = TRUE)
  expect_identical(vapply(fits, is.null, TRUE), c(a = FALSE, b = TRUE, TRUE, d = FALSE))
  expect_identical(names(fits), names(trials))
  expect_identical(nobs(fits$d), nrow(trials$d))

  # five reasons at most, and the first error if nothing can be fitted
  many <- trials_of(c(rep(3, 7), 6))
  expect_warning(multiple_mock(y ~ x + (1 | g), data = many), "Skipped 7 of 8 datasets.*\n  5: [^\n]*\n  ... and 2 more$")
  expect_error(multiple_mock(y ~ x + (1 | g), data = trials_of(c(3, 4))), "outside the range.*3 groups")
  expect_error(multiple_mock(y ~ nope + (1 | g), data = trials_of(c(6, 8))), "'nope'")
})

test_that("a list of priors is one call on one dataset, and NULL stands for the defaults", {
  data <- sim_data()
  tight <- prior(normal(0, 0.1), class = b)
  # Python would read a list with these names as one prior
  fits <- multiple_mock(y ~ x + (1 | g), data = data, prior = list(fixed = tight, sigma_eps = NULL))
  call <- mock_env$many
  expect_identical(call$data, data[c("y", "x", "g")])
  expect_identical(call$priors, list(list(fixed = list(family = "normal", x = list(nu = 0, tau = 0.1))), NULL))
  expect_identical(call$refine, "imh")
  expect_identical(names(fits), c("fixed", "sigma_eps"))
  expect_equal(as.matrix(fits$sigma_eps, variable = "b_x")[, 1], mock_env$outs[[2]]$draws$x)
  expect_identical(fits$fixed$prior$source[fits$fixed$prior$class == "b"], c("user", "(vectorized)"))
  expect_identical(unique(fits$sigma_eps$prior$source), "default")
  expect_identical(fits$fixed$data.name, "data")

  # predictions read the fit's row of the shared result
  with_mock(posterior_epred(fits$sigma_eps))
  expect_identical(mock_env$predict_call$row, 2L)
  with_mock(log_lik(fits$fixed))
  expect_identical(mock_env$predict_call$row, 1L)

  expect_error(
    multiple_mock(y ~ x + (1 | g), prior = list(wide = NULL, bad = prior(cauchy(0, 1), class = b))),
    "Prior 'bad': .*not supported by metabeta"
  )
})

test_that("a list of formulas runs one call each, and post_prob() compares the fits", {
  mock_env$calls <- NULL
  mock_env$many <- NULL
  fits <- multiple_mock(list(y ~ 1 + (1 | g), bf(y ~ x + (1 | g)), "y ~ x + z + (1 | g)"), save_pars = save_pars(all = TRUE))
  expect_null(mock_env$many)
  expect_identical(
    vapply(mock_env$calls, `[[`, "", "formula"),
    c("y ~ 1 + (1 | g)", "y ~ x + (1 | g)", "y ~ x + z + (1 | g)")
  )
  expect_identical(unique(lapply(mock_env$calls, `[`, c("seed", "refine", "evidence"))), list(list(seed = 3, refine = "imh", evidence = TRUE)))
  # the mock's log evidence falls by 1 per coefficient
  expect_equal(unname(post_prob(fits[[1]], fits[[2]], fits[[3]])), exp(0:-2) / sum(exp(0:-2)))
  expect_error(multiple_mock(list(y ~ x + (1 | g), y ~ x * z * f + (1 | g))), "Formula 2: .*three variables")
  expect_error(multiple_mock(list(ok = y ~ x + (1 | g), m2 = y ~ x + (1 | z))), "Formula 'm2': .*outside the range")
})

test_that("an empty list gives an empty list", {
  expect_identical(multiple_mock(y ~ x + (1 | g), data = list()), list())
  expect_identical(multiple_mock(y ~ x + (1 | g), prior = list()), list())
})

test_that("the seed of a call comes from R's random numbers unless given", {
  trials <- trials_of(c(6, 8))
  run <- function() with_mock(brm_multiple(y ~ x + (1 | g), data = trials, iter = 40, warmup = 20))
  set.seed(4)
  a <- run()
  set.seed(4)
  expect_identical(lapply(run(), as.matrix), lapply(a, as.matrix))
  expect_false(identical(lapply(run(), as.matrix), lapply(a, as.matrix)))
})

test_that("arguments brm_multiple() does not take raise naming the alternative", {
  f <- y ~ x + (1 | g)
  trials <- trials_of(c(6, 8))
  p <- prior(normal(0, 1), class = b)
  mids <- structure(list(data = trials[[1]], m = 5), class = "mids")
  expect_error(multiple_mock(f, data = trials, prior = list(p, NULL)), "Only one of.*one call per entry")
  expect_error(multiple_mock(list(f, f), data = trials), "Only one of")
  expect_error(multiple_mock(f, prior = p), "must be a list.*brm\\(\\)")
  expect_error(multiple_mock(bf(f)), "must be a list")
  expect_error(multiple_mock(f, data = trials, combine = TRUE), "combine = TRUE.*brms::brm_multiple\\(\\)")
  expect_error(multiple_mock(f, data = trials, file = "fits"), "saveRDS\\(\\)")
  expect_error(multiple_mock(f, data = mids), "mice::complete\\(.*\"all\"\\).*brms::brm_multiple\\(\\)")
  fit <- with_mock(brm(f, data = sim_data(), iter = 40, warmup = 20, seed = 1))
  expect_error(multiple_mock(f, data = trials, fit = fit), "'fit'.*update\\(\\)")
  expect_error(multiple_mock(f, data = trials, stanvars = 1), "'stanvars' is not supported")
})

test_that("each check gives one warning for the whole call, with the first five fits by name or place", {
  f <- y ~ x + (1 | g)
  warnings_of <- function(sampler, ...) {
    testthat::capture_warnings(with_sampler(sampler, brm_multiple(f, ..., iter = 40, warmup = 20, seed = 3)))
  }
  low <- mock_with(accept_rate = 0.04, accept_flag = TRUE, suggested_n_samples = 5000, at = c(48, 72))
  w <- warnings_of(low, data = trials_of(c(a = 6, b = 7, c = 9)), control = list(refine = "imh"))
  expect_length(w, 1)
  expect_match(w, "acceptance rate is low for 2 of 3 fits: ", fixed = TRUE)
  expect_match(w, "at least 5000 post-warmup draws", fixed = TRUE)
  expect_match(w, "\n  'a': 0.04\n  'c': 0.04$")

  w <- warnings_of(mock_with(psis_k = 0.9, psis_fallback = TRUE, map_z = 8, map_z_flag = TRUE), data = trials_of(rep(6, 7)))
  expect_length(w, 2)
  expect_match(w[1], "Pareto k of the importance weights is high for 7 of 7 fits", fixed = TRUE)
  expect_match(w[1], "\n  1: 0.90\n.*\n  5: 0.90\n  ... and 2 more$")
  expect_match(w[2], "analytical point estimates for 7 of 7 fits", fixed = TRUE)

  # several priors are fits of their own, and one fit reads as brm()'s
  outside <- mock_with(prior_flag = TRUE, prior_outside = "tau_rfx 2.5 outside [0.021, 1.91]")
  w <- warnings_of(outside, data = sim_data(), prior = list(wide = NULL, other = NULL))
  expect_length(w, 1)
  expect_match(w, "\n  'wide': scale of sd 2.5 outside [0.021, 1.91]\n", fixed = TRUE)
  expect_match(warnings_of(outside, data = trials_of(6)), "trained on (on the standardized scale): scale of sd 2.5", fixed = TRUE)

  # formulas run one after another, but warn once too
  slow <- mock_with(ess_min = 40, ess_flag = TRUE)
  w <- testthat::capture_warnings(with_sampler(slow, brm_multiple(list(y ~ 1 + (1 | g), f), data = sim_data(), iter = 40, warmup = 20)))
  expect_length(w, 1)
  expect_match(w, "repeat few draws for 2 of 2 fits", fixed = TRUE)
})

test_that("the report on changed data is one warning, and a list of priors reports its dataset once", {
  audited <- mock_python
  audited$sample <- function(data, ...) {
    out <- mock_sample(data, ...)
    if (nrow(data) != 56) out$report <- list(winsorized_columns = list(x = 1L))
    out
  }
  report <- function(...) testthat::capture_warnings(with_sampler(audited, brm_multiple(y ~ x + (1 | g), ..., iter = 40, warmup = 20, seed = 3)))
  w <- report(data = trials_of(c(a = 6, b = 7, c = 9)))
  expect_length(w, 1)
  expect_match(w, "changed the data for 2 of 3 fits, which brms fits as given:\n  'a': winsorized 'x' at the mean \u00b1 4 SD\n  'c': winsorized", fixed = TRUE)
  w <- report(data = sim_data(), prior = list(NULL, prior(normal(0, 1), class = b)))
  expect_identical(w, "metabeta's preprocessing changed the data, which brms fits as given: winsorized 'x' at the mean \u00b1 4 SD.")
})

test_that("a warning of brm() on the arguments appears once per call", {
  trials <- trials_of(c(6, 8, 9))
  w <- testthat::capture_warnings(multiple_mock(yb ~ x + (1 | g), data = trials, family = binomial(), chains = 2))
  expect_length(w, 2)
  expect_match(w[1], "layout of 4 chains")
  expect_match(w[2], "number of trials")
})

test_that("flagged() gives the positions of the fits that a refit can improve", {
  f <- y ~ x + (1 | g)
  trials <- trials_of(c(a = 6, b = 3, c = 7, d = 9))
  fit_all <- function(..., refine = "is") {
    suppressWarnings(with_sampler(mock_with(...), brm_multiple(f, data = trials, iter = 40, warmup = 20, seed = 3, control = list(refine = refine))))
  }
  fits <- fit_all(psis_k = 0.9, psis_fallback = TRUE, at = c(56, 72))
  expect_identical(flagged(fits), 3:4)  # the skipped dataset is left out
  expect_identical(flagged(fit_all(map_z_flag = TRUE, at = 48)), 1L)
  expect_identical(flagged(fit_all(accept_flag = TRUE, at = 48, refine = "imh")), 1L)
  expect_identical(flagged(fit_all(ess_flag = TRUE, at = 48, refine = "imh")), 1L)
  # a refit fails these again
  expect_identical(flagged(fit_all(prior_flag = TRUE, size_flag = TRUE)), integer(0))
  expect_identical(flagged(list()), integer(0))
  expect_identical(flagged(fits$c), 1L)

  bad <- flagged(fits)
  fits[bad] <- with_mock(brm_multiple(f, data = trials[bad], iter = 40, warmup = 20, seed = 4, control = list(random_walk = TRUE)))
  expect_length(mock_env$many$data, 2)
  expect_identical(vapply(fits[bad], function(x) x$metabeta$method, ""), c(c = "imh", d = "imh"))
  bad <- flagged(fits)
  expect_identical(bad, integer(0))
  again <- fits
  again[bad] <- with_mock(brm_multiple(f, data = trials[bad], iter = 40, warmup = 20, control = list(random_walk = TRUE)))
  expect_identical(again, fits)
})

test_that("a saved fit of a batch says why it cannot predict, but still gives its marginal likelihood", {
  saved <- mock_python
  saved$sample <- function(...) {
    out <- mock_sample(...)
    out$result <- null_pointer()
    out
  }
  reread <- function(x) {
    file <- tempfile(fileext = ".rds")
    on.exit(unlink(file))
    suppressWarnings(saveRDS(x, file))  # the formula holds the test's environment
    readRDS(file)
  }
  run <- function(...) reread(with_sampler(saved, brm_multiple(..., iter = 80, warmup = 40, seed = 3)))
  f <- y ~ x + (1 | g)
  batches <- list(run(f, data = trials_of(c(6, 8))), run(f, data = sim_data(), prior = list(NULL, NULL)))
  for (fits in batches) {
    with_mock({
      expect_error(posterior_predict(fits[[2]]), "seed.*whole.*update\\(\\)")
      expect_error(log_lik(fits[[2]]), "seed.*whole.*update\\(\\)")
      # the marginal likelihood does not depend on the batch, so the model is fitted alone
      expect_equal(bridge_sampler(fits[[2]])$logml, -103)
      expect_true(mock_env$call$evidence)
      expect_identical(dim(posterior_predict(update(fits[[2]], seed = 1))), c(160L, nobs(fits[[2]])))
    })
  }
  # formulas run one by one, so their seed reproduces each fit
  fits <- run(list(y ~ 1 + (1 | g), f), data = sim_data())
  expect_identical(dim(with_mock(posterior_predict(fits[[2]]))), c(160L, 96L))
})

test_that("save_pars(all = TRUE) computes the marginal likelihoods within the batch", {
  fits <- multiple_mock(y ~ x + (1 | g), data = trials_of(c(6, 8)), save_pars = save_pars(all = TRUE))
  expect_true(mock_env$many$evidence)
  expect_equal(with_sampler(no_network, bridge_sampler(fits[[2]]))$logml, -103)
})

test_that("datasets that give a prior another column raise instead of sharing the first one's", {
  trials <- trials_of(c(6, 8), "f")
  levels(trials[[2]]$f)[levels(trials[[2]]$f) == "b c"] <- "bc"  # brms calls both levels fbc
  expect_error(
    multiple_mock(y ~ f + (1 | g), data = trials, prior = prior(normal(0, 1), class = b, coef = fbc)),
    "one by one with brm\\(\\)"
  )
})
