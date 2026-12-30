# Predictions and the criteria built on them, with Python mocked: what R hands MetaBeta.predict and
# MetaBeta.log_lik, and what the user sees.

# 4 chain-major chains of 20 draws, every second kept
fit_thinned <- function(formula = y ~ x + (1 | g), data = sim_data(), ...) {
  with_mock(brm(formula, data = data, iter = 40, warmup = 20, thin = 2, seed = 3, ...))
}
KEPT <- c(outer(seq(1, 20, by = 2), 20 * 0:3, "+"))

test_that("posterior_epred() on the fitted data returns Python's expected responses of the kept draws", {
  fit <- fit_thinned()
  ep <- with_mock(posterior_epred(fit))
  call <- mock_env$predict_call
  expect_null(call$data)
  expect_identical(call$kind, "mean")
  expect_true(call$random)
  expect_identical(ep, unname(mock_env$predicted[KEPT, ]))
})

test_that("each prediction asks Python for its kind, and log_lik() for the log-likelihood", {
  fit <- fit_thinned()
  kinds <- c(posterior_linpred = "linear", posterior_predict = "response", log_lik = "loglik")
  for (f in names(kinds)) {
    out <- with_mock(get(f)(fit))
    expect_identical(mock_env$predict_call$kind, kinds[[f]])
    expect_identical(out, unname(mock_env$predicted[KEPT, ]))
  }
  with_mock(posterior_linpred(fit, transform = TRUE))
  expect_identical(mock_env$predict_call$kind, "mean")
  expect_identical(dim(with_mock(posterior_epred(fit, ndraws = 7))), c(7L, 96L))
  sigma <- with_mock(posterior_epred(fit, dpar = "sigma"))
  expect_identical(dim(sigma), c(40L, 96L))
  expect_equal(sigma[, 5], unname(as.matrix(fit, variable = "sigma")[, 1]))
})

test_that("predict(), fitted() and residuals() summarize Python's predictions per row", {
  fit <- fit_thinned()
  p <- with_mock(predict(fit))
  expect_identical(mock_env$predict_call$kind, "response")
  expect_identical(colnames(p), c("Estimate", "Est.Error", "Q2.5", "Q97.5"))
  expect_equal(p[, "Estimate"], colMeans(mock_env$predicted[KEPT, ]), ignore_attr = TRUE)
  with_mock(fitted(fit, scale = "linear"))
  expect_identical(mock_env$predict_call$kind, "linear")
  r <- with_mock(residuals(fit, method = "posterior_epred"))
  expect_identical(mock_env$predict_call$kind, "mean")
  expect_equal(r[, "Estimate"], sim_data()$y - colMeans(mock_env$predicted[KEPT, ]), ignore_attr = TRUE)
})

test_that("new data reach Python as the fit's columns, with calls evaluated as in the fit", {
  data <- sim_data()
  data$h <- rep(c("u", "v"), length.out = nrow(data))
  fit <- fit_thinned(log(y) ~ poly(x, 2) + log(x) + I(x^2) + scale(z) + (1 | g:h), data = data)
  nd <- data[c(9, 5), ]
  with_mock(posterior_epred(fit, newdata = nd))
  sent <- mock_env$predict_call$data
  expect_identical(names(sent), c("logy", "polyx21", "polyx22", "logx", "IxE2", "scalez", "g_h"))
  expect_identical(rownames(sent), c("1", "2"))
  # poly() and scale() keep the fit's basis and center
  expect_equal(sent$polyx22, unname(poly(data$x, 2)[c(9, 5), 2]))
  expect_equal(sent$scalez, unname(scale(data$z)[c(9, 5), 1]))
  expect_equal(sent$logy, log(nd$y))
  expect_identical(sent$g_h, paste(nd$g, nd$h, sep = "_"))

  # without the response, posterior_predict() sends none, and log_lik() needs it
  with_mock(posterior_predict(fit, newdata = nd[c("x", "z", "g", "h")]))
  expect_false("logy" %in% names(mock_env$predict_call$data))
  expect_error(with_mock(log_lik(fit, newdata = nd[c("x", "z", "g", "h")])), "'y'")
  expect_error(with_mock(posterior_epred(fit, newdata = nd[c("x", "g", "h")])), "'z'")
})

test_that("re_formula keeps all group effects or none, and new levels need allow_new_levels", {
  fit <- fit_thinned(y ~ x + (1 + x | g))
  nd <- data.frame(x = c(40, 60), g = c("s01", "new"))
  expect_error(with_mock(posterior_epred(fit, newdata = nd)), "Levels 'new' of grouping factor 'g' cannot be found")
  with_mock(posterior_epred(fit, newdata = nd, allow_new_levels = TRUE, sample_new_levels = "gaussian"))
  expect_true(mock_env$predict_call$random)
  expect_identical(mock_env$predict_call$data$g, c("s01", "new"))
  expect_error(
    with_mock(posterior_epred(fit, newdata = nd, allow_new_levels = TRUE, sample_new_levels = "uncertainty")),
    "sample_new_levels = 'gaussian'"
  )

  # without group effects, new data need no grouping factor
  for (re in list(NA, ~0)) {
    with_mock(posterior_epred(fit, newdata = nd["x"], re_formula = re))
    expect_false(mock_env$predict_call$random)
    expect_identical(mock_env$predict_call$data$g, c("s01", "s01"))
  }
  with_mock(posterior_linpred(fit, re_formula = ~ (1 + x | g)))
  expect_true(mock_env$predict_call$random)
  expect_error(with_mock(posterior_epred(fit, re_formula = ~ (1 | g))), "all group-level terms or none")
})

test_that("kfold() refits without each fold and scores it with Python's log-likelihood", {
  fit <- fit_thinned()
  mock_env$calls <- NULL
  mock_env$predict_calls <- NULL
  folds <- rep(1:3, length.out = nobs(fit))
  kf <- with_mock(kfold(fit, folds = folds))
  expect_s3_class(kf, "kfold")
  expect_identical(vapply(mock_env$calls, function(call) nrow(call$data), 1L), rep(64L, 3))
  scored <- Filter(function(call) !is.null(call$data), mock_env$predict_calls)
  expect_identical(vapply(scored, function(call) call$kind, ""), rep("loglik", 3))
  expect_identical(vapply(scored, function(call) nrow(call$data), 1L), rep(32L, 3))
  expect_true(all(vapply(scored, function(call) call$random, TRUE)))
  expect_identical(dim(kf$pointwise), c(96L, 3L))
})

test_that("a fit saved by version 0.10 predicts after its refit", with_mock({
  fit <- brm(y ~ x + (1 | g), data = sim_data(), iter = 40, warmup = 20, seed = 1)
  # it holds neither the correction nor its row of Python's result
  fit$metabeta$refine <- NULL
  fit$metabeta$python <- list2env(list(result = null_pointer()))
  expect_identical(dim(posterior_predict(fit)), c(80L, 96L))
  expect_identical(mock_env$call$refine, "imh")
  expect_identical(mock_env$predict_call$row, 1L)
}))
