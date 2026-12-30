# End-to-end tests with the pretrained networks (downloaded from Hugging Face on first use).

# MetaBeta.sample on what brm() hands it, written by hand: the result, its draws and each group's
# coefficients.
python_fit <- function(family, data, formula, priors, n_samples, seed, ...) {
  api <- network(family)
  result <- api$sample(
    data, formula = formula, priors = priors, prior_scale = "original",
    likelihood_family = LIKELIHOOD_CODES[[family]], n_samples = as.integer(n_samples),
    seed = as.integer(seed), ...
  )
  groups <- reticulate::py_call(reticulate::py_get_attr(api, "group_draws"), result)
  list(
    result = result,
    draws = api$posterior_draws(result),
    groups = reticulate::py_to_r(groups$to_numpy()),
    group = unlist(reticulate::py_to_r(groups$columns$get_level_values("group")$tolist())),
    term = unlist(reticulate::py_to_r(groups$columns$get_level_values("term")$tolist()))
  )
}

# r_<g>[level,term]: Python's group coefficient minus the fixed effect
python_r <- function(py, level, term) py$groups[, py$group == level & py$term == term] - py$draws[[term]]

test_that("brm() and MetaBeta.sample give equal draws and predictions of a Gaussian model with a product", {
  skip_if_no_python()
  data <- sim_data(m = 20, n_i = 10, seed = 5)
  pr <- prior(normal(0, 2), class = b, coef = x) + prior(exponential(0.2), class = sd) +
    prior(normal(0, 10), class = sigma)
  # the chains are short, so the ESS warns
  fit <- suppressWarnings(brm(y ~ x * z + (1 + x | g), data = data, prior = pr, iter = 300, warmup = 200, seed = 11))
  py <- python_fit("gaussian", data[c("y", "x", "z", "g")], "y ~ x + z + x:z + (1 + x | g)",
    list(
      fixed = list(family = "normal", x = list(nu = 0, tau = 2)),
      random_sd = list(family = "exponential", Intercept = list(tau = 5), x = list(tau = 5)),
      sigma_eps = list(family = "halfnormal", tau = 10)
    ),
    n_samples = 400, seed = 11
  )
  draws <- as.matrix(fit)
  python_names <- c("Intercept", "x", "z", "x:z", "\u03c3_Intercept", "\u03c3_x", "Corr(Intercept, x)", "\u03c3_Residual")
  expect_equal(
    unname(draws[, c("b_Intercept", "b_x", "b_z", "b_x:z", "sd_g__Intercept", "sd_g__x", "cor_g__Intercept__x", "sigma")]),
    unname(as.matrix(py$draws[python_names])), tolerance = 1e-12
  )
  expect_equal(unname(draws[, "r_g[s07,x]"]), python_r(py, "s07", "x"), tolerance = 1e-12)
  expect_equal(unname(draws[, "r_g[s20,Intercept]"]), python_r(py, "s20", "Intercept"), tolerance = 1e-12)
  api <- network("gaussian")
  expect_equal(posterior_epred(fit), unname(as.matrix(api$predict(py$result, kind = "mean"))), tolerance = 1e-12)
  expect_equal(log_lik(fit), unname(as.matrix(api$log_lik(py$result))), tolerance = 1e-12)
})

test_that("brm() and MetaBeta.sample give equal draws of a Bernoulli model with a factor", {
  skip_if_no_python()
  data <- sim_data(m = 30, n_i = 10, seed = 4)
  data$f <- factor(rep(c("a", "a", "b c", "d-e"), length.out = nrow(data)))
  pr <- prior(student_t(5, 0, 1), class = b) + prior(student_t(5, 0, 0.1), class = b, coef = x)
  fit <- suppressWarnings(brm(yb ~ x + f + (1 | g), data = data, family = bernoulli(), prior = pr, iter = 300, warmup = 200, seed = 3))
  py <- python_fit("bernoulli", data[c("yb", "x", "f", "g")], "yb ~ x + f + (1 | g)",
    list(fixed = list(family = "student", x = list(nu = 0, tau = 0.1), f = list(nu = 0, tau = 1))),
    n_samples = 400, seed = 3
  )
  draws <- as.matrix(fit)
  expect_identical(colnames(py$draws), c("Intercept", "x", "f_b c", "f_d-e", "\u03c3_Intercept"))
  expect_equal(
    unname(draws[, c("b_Intercept", "b_x", "b_fbc", "b_fdMe", "sd_g__Intercept")]),
    unname(as.matrix(py$draws)), tolerance = 1e-12
  )
  expect_equal(unname(draws[, "r_g[s13,Intercept]"]), python_r(py, "s13", "Intercept"), tolerance = 1e-12)

  # new data with a new level of the grouping factor
  nd <- data.frame(x = c(40, 60, 50), f = c("a", "d-e", "b c"), g = c("s01", "new", "new"))
  yrep <- posterior_predict(fit, newdata = nd, allow_new_levels = TRUE)
  expect_identical(dim(yrep), c(400L, 3L))
  expect_true(all(yrep %in% c(0, 1)))
  expect_equal(
    posterior_linpred(fit, newdata = nd[c("x", "f")], re_formula = NA)[, 2],
    unname(draws[, "b_Intercept"] + 60 * draws[, "b_x"] + draws[, "b_fdMe"]), tolerance = 1e-5
  )
})

test_that("reticulate installs PyTorch's CPU build on Linux", {
  skip_if_no_python()
  skip_on_os(c("mac", "windows"))
  # an own Python, or a build set by the user, is none of the package's choice
  skip_if(nzchar(Sys.getenv("RETICULATE_PYTHON")) || Sys.getenv("UV_TORCH_BACKEND") != "cpu")
  expect_match(reticulate::import("torch")$`__version__`, "\\+cpu$")
})

test_that("refine = 'is' gives the draws of MetaBeta.sample(refine='is') and its Pareto k", {
  skip_if_no_python()
  data <- sim_data(m = 20, n_i = 10, seed = 5)
  fit <- suppressWarnings(brm(yb ~ x + (1 | g), data = data, family = bernoulli(), iter = 300, warmup = 200, seed = 11,
    control = list(refine = "is")))
  py <- python_fit("bernoulli", data[c("yb", "x", "g")], "yb ~ x + (1 | g)", NULL, 400, 11, refine = "is")
  expect_equal(
    unname(as.matrix(fit, variable = c("b_Intercept", "b_x", "sd_g__Intercept"))),
    unname(as.matrix(py$draws)), tolerance = 1e-12
  )
  expect_equal(summary(fit)$pareto_k, as.vector(py$result$safeguards$psis_k), tolerance = 1e-6)
})

test_that("loo(), waic() and kfold() run on Python's log-likelihood", {
  skip_if_no_python()
  data <- sim_data(m = 20, n_i = 15, seed = 5)  # each fold's fit keeps at least 5 rows per group
  fit <- suppressWarnings(brm(y ~ x + (1 | g), data = data, iter = 300, warmup = 200, seed = 2))
  expect_s3_class(suppressWarnings(loo(fit)), "psis_loo")
  expect_s3_class(suppressWarnings(waic(fit)), "waic")
  kf <- suppressWarnings(kfold(fit, K = 3))
  expect_s3_class(kf, "kfold")
  expect_true(all(is.finite(kf$pointwise[, "elpd_kfold"])))
})

test_that("bayes_factor() of two fits equals Python's bayes_factor", {
  skip_if_no_python()
  data <- sim_data(m = 20, n_i = 10, seed = 5)
  all_pars <- save_pars(all = TRUE)
  a <- suppressWarnings(brm(y ~ x + (1 | g), data = data, iter = 300, warmup = 200, seed = 6, save_pars = all_pars))
  b <- suppressWarnings(brm(y ~ x + z + (1 | g), data = data, iter = 300, warmup = 200, seed = 7, save_pars = all_pars))
  py_a <- python_fit("gaussian", data[c("y", "x", "g")], "y ~ x + (1 | g)", NULL, 400, 6, evidence = TRUE)
  py_b <- python_fit("gaussian", data[c("y", "x", "z", "g")], "y ~ x + z + (1 | g)", NULL, 400, 7, evidence = TRUE)
  bf <- network("gaussian")$bayes_factor(py_a$result, py_b$result)
  expect_equal(bayes_factor(a, b, log = TRUE)$bf, bf[["log BF"]], tolerance = 1e-10)
})

test_that("get_prior() lists MetaBeta.prior_table's rows in brms' terms", {
  skip_if_no_python()
  data <- sim_data(m = 20, n_i = 10, seed = 5)
  gp <- get_prior(y ~ x * z + (1 + x | g), data = data)
  table <- network("gaussian")$prior_table(
    data[c("y", "x", "z", "g")], formula = "y ~ x + z + x:z + (1 + x | g)", likelihood_family = 0L
  )
  rows <- gp[nzchar(gp$prior) & !(gp$class == "cor" & !nzchar(gp$group)), ]
  expect_identical(nrow(rows), nrow(table) - 0L)
  x <- table[table$parameter == "x", ]
  expect_identical(gp$prior[gp$class == "b" & gp$coef == "x"], sprintf("normal(0, %s)", signif(x$scale, 4)))
  expect_identical(gp$at[gp$class == "Intercept"], table$at[table$parameter == "Intercept"])
})

test_that("one warning names the columns Python imputed, winsorized and pooled", {
  skip_if_no_python()
  data <- sim_data(m = 20, n_i = 10, seed = 5)
  data$x[3] <- NA
  data$x[5] <- 1000
  data$h <- c(paste0("c", 1:11), rep("c0", nrow(data) - 11))
  warnings <- testthat::capture_warnings(brm(y ~ x + h + (1 | g), data = data, iter = 300, warmup = 200, seed = 1))
  report <- grep("preprocessing changed the data", warnings, value = TRUE)
  expect_length(report, 1)
  expect_match(report, "imputed missing values in 'x'; winsorized 'x' at the mean \u00b1 4 SD; pooled rare levels of 'h'", fixed = TRUE)
})

test_that("sleepstudy matches lme4 and yields valid MCMC diagnostics", {
  skip_if_no_python()
  skip_if_not_installed("lme4")
  data("sleepstudy", package = "lme4")
  fit <- brm(Reaction ~ Days + (Days | Subject), data = sleepstudy, seed = 1)
  expect_identical(fit$metabeta$method, "imh")
  ml <- lme4::fixef(lme4::lmer(Reaction ~ Days + (Days | Subject), data = sleepstudy))
  fe <- fixef(fit)
  expect_lt(abs(fe["Intercept", "Estimate"] - ml[["(Intercept)"]]), fe["Intercept", "Est.Error"])
  expect_lt(abs(fe["Days", "Estimate"] - ml[["Days"]]), fe["Days", "Est.Error"])
  s <- summary(fit)
  expect_true(all(s$fixed$Rhat < 1.05))
  expect_gt(fit$metabeta$safeguards$accept_rate, 0.2)
})

test_that("fits are reproducible under seed and set.seed()", {
  skip_if_no_python()
  data("sleepstudy", package = "lme4")
  a <- brm(Reaction ~ Days + (1 | Subject), data = sleepstudy, seed = 7, iter = 600)
  b <- brm(Reaction ~ Days + (1 | Subject), data = sleepstudy, seed = 7, iter = 600)
  expect_identical(as.matrix(a), as.matrix(b))
  set.seed(3)
  c1 <- brm(Reaction ~ Days + (1 | Subject), data = sleepstudy, iter = 600)
  set.seed(3)
  c2 <- brm(Reaction ~ Days + (1 | Subject), data = sleepstudy, iter = 600)
  expect_identical(as.matrix(c1), as.matrix(c2))
})

test_that("bernoulli and poisson models agree with glmer", {
  skip_if_no_python()
  skip_if_not_installed("lme4")
  data <- sim_data(m = 30, n_i = 15, seed = 4)
  for (case in list(list(f = yb ~ x + z + (1 | g), fam = "binomial", fam_b = bernoulli()),
                    list(f = yc ~ x + z + (1 | g), fam = "poisson", fam_b = poisson()))) {
    fit <- brm(case$f, data = data, family = case$fam_b, seed = 2)
    ml <- lme4::fixef(suppressWarnings(lme4::glmer(case$f, data = data, family = case$fam)))
    fe <- fixef(fit)
    for (k in c("x", "z")) {
      expect_lt(abs(fe[k, "Estimate"] - ml[[k]]), 2 * fe[k, "Est.Error"])
    }
    expect_true(all(summary(fit)$fixed$Rhat < 1.05))
  }
})

test_that("uncorrelated and intercept-free group-level terms run end to end", {
  skip_if_no_python()
  data <- sim_data(m = 20, n_i = 10, seed = 5)
  data$xc <- data$x - mean(data$x)
  fit <- brm(y ~ xc + (1 + xc || g), data = data, seed = 1, iter = 1000)
  expect_false("cor_g__Intercept__xc" %in% variables(fit))
  expect_true(all(is.finite(fixef(fit))))
})

test_that("data outside the trained range fail with an explanation", {
  skip_if_no_python()
  data <- sim_data(m = 3, n_i = 8)
  expect_error(brm(y ~ x + (1 | g), data = data, seed = 1), "outside the range")
})

test_that("too many group-level coefficients for the design report the binding limit", {
  skip_if_no_python()
  data <- sim_data(m = 20, n_i = 10)
  data$w <- rnorm(nrow(data))
  expect_error(
    brm(y ~ x + z + w + (1 + x + z | g), data = data, seed = 1),
    "q=3 > max_q=2"
  )
})

test_that("the marginal likelihood is reproducible and penalizes a conflicting prior", {
  skip_if_no_python()
  data("sleepstudy", package = "lme4")
  f <- Reaction ~ Days + (Days | Subject)
  fit <- brm(f, data = sleepstudy, seed = 1, save_pars = save_pars(all = TRUE))
  refit <- brm(f, data = sleepstudy, seed = 1)
  expect_identical(nchains(refit), 4L)
  expect_identical(as.matrix(fit), as.matrix(refit))
  expect_equal(bridge_sampler(refit)$logml, bridge_sampler(fit)$logml)
  # Days changes reaction times by about 10 ms per day; a prior at 0 with SD 0.5 contradicts it
  tight <- suppressWarnings(brm(f, data = sleepstudy, prior = prior(normal(0, 0.5), class = b),
    seed = 1, save_pars = save_pars(all = TRUE)))
  expect_lt(suppressWarnings(bayes_factor(tight, fit, log = TRUE))$bf, -3)
})

test_that("random-walk moves repair chains that repeat few draws", {
  skip_if_no_python()
  data("sleepstudy", package = "lme4")
  data <- transform(sleepstudy, y = as.vector(scale(Reaction)), days = as.vector(scale(Days)))
  tight <- c(prior(normal(0, 0.05), class = b), prior(normal(0, 2.5), class = sd))
  plain <- suppressWarnings(brm(y ~ days + (days | Subject), data = data, prior = tight, seed = 1))
  expect_true(plain$metabeta$safeguards$ess_flag)
  moved <- suppressWarnings(brm(y ~ days + (days | Subject), data = data, prior = tight, seed = 1,
    control = list(random_walk = TRUE)))
  expect_true(moved$metabeta$safeguards$random_walk_ran)
  expect_true(all(summary(moved)$fixed$Rhat < 1.05))
})

test_that("a fit read back by readRDS() refits by its seed and predicts as the original did", {
  skip_if_no_python()
  data <- sim_data(m = 20, n_i = 10, seed = 5)
  fit <- suppressWarnings(brm(y ~ x + (1 | g), data = data, iter = 300, warmup = 200, thin = 2, seed = 4))
  file <- tempfile(fileext = ".rds")
  saveRDS(fit, file)
  nd <- data.frame(x = c(40, 60), g = c("s03", "new"))
  set.seed(1)
  before <- posterior_predict(fit, newdata = nd, allow_new_levels = TRUE)
  set.seed(1)
  after <- posterior_predict(readRDS(file), newdata = nd, allow_new_levels = TRUE)
  expect_equal(after, before, tolerance = 1e-12)

  altered <- fit
  altered$fit <- posterior::mutate_variables(altered$fit, b_x = b_x + 1)
  saveRDS(altered, file)
  expect_error(posterior_epred(readRDS(file)), "other draws than the stored ones")
  expect_error(posterior_epred(combine_models(fit, fit)), "combines several fits")
})
