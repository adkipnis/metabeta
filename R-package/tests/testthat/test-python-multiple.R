# brm_multiple() end to end with the pretrained networks.

test_that("brm_multiple() gives the draws of MetaBeta.sample on a list of datasets of different sizes", {
  skip_if_no_python()
  trials <- lapply(c(a = 8, b = 30, c = 3, d = 15), function(m) sim_data(m = m, n_i = 6 + m %% 7, seed = m))
  weak <- prior(normal(0, 1), class = b)
  warnings <- testthat::capture_warnings(
    fits <- brm_multiple(yb ~ z + (1 | g), data = trials, family = bernoulli(), prior = weak, iter = 300, warmup = 200, seed = 11)
  )
  expect_match(grep("Skipped", warnings, value = TRUE), "Skipped 1 of 4 datasets.*\n  'c': The data lie outside the range[^\n]*3 groups")
  expect_identical(vapply(fits, is.null, TRUE), c(a = FALSE, b = FALSE, c = TRUE, d = FALSE))

  api <- network("bernoulli")
  results <- api$sample(
    unname(lapply(trials, `[`, c("yb", "z", "g"))), formula = "yb ~ z + (1 | g)",
    priors = list(fixed = list(family = "normal", z = list(nu = 0, tau = 1))), prior_scale = "original",
    likelihood_family = 1L, n_samples = 400L, refine = "is", seed = 11L
  )
  for (i in c(1, 2, 4)) {
    expect_identical(fits[[i]]$metabeta$method, "is")
    expect_equal(
      unname(as.matrix(fits[[i]], variable = c("b_Intercept", "b_z", "sd_g__Intercept"))),
      unname(as.matrix(api$posterior_draws(results[[i]]))), tolerance = 1e-12
    )
    expect_equal(posterior_epred(fits[[i]]), unname(as.matrix(api$predict(results[[i]], kind = "mean"))), tolerance = 1e-12)
    expect_equal(fits[[i]]$metabeta$safeguards$psis_k, as.vector(results[[i]]$safeguards$psis_k), tolerance = 1e-6)
  }
})

test_that("brm_multiple() gives the draws of MetaBeta.sample under several priors in the data's units", {
  skip_if_no_python()
  data <- sim_data(m = 20, n_i = 10, seed = 5)
  priors <- list(
    tight = prior(normal(0, 0.02), class = b) + prior(normal(0, 1), class = sd, coef = Intercept, group = g),
    default = NULL,
    shifted = prior(student_t(5, 3, 0.5), class = b) + prior(exponential(0.1), class = sigma)
  )
  fits <- suppressWarnings(brm_multiple(y ~ x + (1 + x | g), data = data, prior = priors, iter = 300, warmup = 200, seed = 7,
    save_pars = save_pars(all = TRUE)))
  expect_identical(names(fits), names(priors))
  api <- network("gaussian")
  result <- api$sample(
    data[c("y", "x", "g")], formula = "y ~ x + (1 + x | g)", prior_scale = "original",
    priors = list(
      list(fixed = list(family = "normal", x = list(nu = 0, tau = 0.02)), random_sd = list(family = "halfnormal", Intercept = list(tau = 1))),
      reticulate::dict(),
      list(fixed = list(family = "student", x = list(nu = 3, tau = 0.5)), sigma_eps = list(family = "exponential", tau = 10))
    ),
    likelihood_family = 0L, n_samples = 400L, seed = 7L, evidence = TRUE
  )
  names <- c("b_Intercept", "b_x", "sd_g__Intercept", "sd_g__x", "sigma", "cor_g__Intercept__x")
  for (row in 1:3) {
    expect_equal(
      unname(as.matrix(fits[[row]], variable = names)),
      unname(as.matrix(api$posterior_draws(result, prior_id = row - 1L))), tolerance = 1e-12
    )
    expect_equal(fits[[row]]$metabeta$safeguards$accept_rate, as.vector(result$safeguards$accept_rate)[row])
    expect_equal(suppressWarnings(bridge_sampler(fits[[row]]))$logml, as.vector(result$evidence$log_evidence)[row])
    expect_equal(log_lik(fits[[row]]), unname(as.matrix(api$log_lik(result, prior_id = row - 1L))), tolerance = 1e-12)
  }
  # the slope of 0.5 per unit of x shrinks under the tight prior only
  slopes <- vapply(fits, function(x) fixef(x)["x", "Estimate"], 0)
  expect_lt(slopes[["tight"]], slopes[["default"]] - 0.1)

  # a saved fit cannot predict, but its marginal likelihood comes from a fit of its own
  file <- tempfile(fileext = ".rds")
  saveRDS(fits$default, file)
  saved <- readRDS(file)
  expect_error(posterior_predict(saved), "whole list only")
  saved$metabeta$evidence <- NULL
  expect_equal(suppressWarnings(bridge_sampler(saved))$logml, suppressWarnings(bridge_sampler(fits$default))$logml, tolerance = 1e-3)
})

test_that("saved fits of a list of formulas predict as before", {
  skip_if_no_python()
  data <- sim_data(m = 20, n_i = 10, seed = 5)
  fits <- suppressWarnings(brm_multiple(list(y ~ 1 + (1 | g), y ~ x + (1 | g)), data = data, iter = 300, warmup = 200, seed = 7))
  alone <- suppressWarnings(brm(y ~ x + (1 | g), data = data, iter = 300, warmup = 200, seed = 7))
  expect_identical(as.matrix(fits[[2]]), as.matrix(alone))
  file <- tempfile(fileext = ".rds")
  saveRDS(fits[[2]], file)
  expect_equal(posterior_epred(readRDS(file)), posterior_epred(alone), tolerance = 1e-12)
})
