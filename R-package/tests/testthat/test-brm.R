# brm() on the DataFrame path, with Python mocked: what R hands MetaBeta.sample, and the draws it
# reads back under brms' names.

fit_mock <- function(formula, data = sim_data(), ...) {
  with_mock(brm(formula, data = data, iter = 40, warmup = 20, seed = 3, ...))
}

test_that("brm() hands Python the data frame, the formula and the number of draws", {
  data <- sim_data()
  fit <- with_mock(brm(y ~ x + (1 | g), data = data, iter = 40, warmup = 20, thin = 2, seed = 3))
  call <- mock_env$call
  expect_identical(call$formula, "y ~ x + (1 | g)")
  expect_identical(call$data, data[c("y", "x", "g")])
  expect_identical(call$family, "gaussian")
  expect_equal(call$n_samples, 80)
  expect_identical(call$seed, 3)
  expect_identical(call$refine, "imh")
  expect_null(call$priors)

  # 4 chain-major chains of 20 draws, every second kept
  expect_identical(nchains(fit), 4L)
  expect_identical(niterations(fit), 10L)
  kept <- c(outer(seq(1, 20, by = 2), 20 * 0:3, "+"))
  draws <- mock_env$out$draws
  expect_identical(variables(fit)[1:4], c("b_Intercept", "b_x", "sd_g__Intercept", "sigma"))
  expect_equal(as.matrix(fit, variable = "b_x")[, 1], draws$x[kept])
  expect_equal(as.matrix(fit, variable = "sd_g__Intercept")[, 1], draws[["σ_Intercept"]][kept])
  expect_equal(as.matrix(fit, variable = "sigma")[, 1], draws[["σ_Residual"]][kept])

  # a group's effect is Python's group coefficient minus the fixed effect
  groups <- mock_env$out$groups
  s01 <- groups$values[, groups$group == "s01" & groups$term == "Intercept"]
  expect_equal(as.matrix(fit, variable = "r_g[s01,Intercept]")[, 1], (s01 - draws$Intercept)[kept])
})

test_that("Python's dummies, products and correlations get brms' names", {
  data <- sim_data()
  data$f <- factor(rep(c("a", "a", "b c", "d-e"), length.out = nrow(data)))  # 'a' most frequent
  fit <- fit_mock(y ~ x * z + f + (1 + x | g), data = data)
  draws <- mock_env$out$draws
  expect_identical(
    head(variables(fit), 10),
    c("b_Intercept", "b_x", "b_z", "b_fbc", "b_fdMe", "b_x:z", "sd_g__Intercept", "sd_g__x",
      "cor_g__Intercept__x", "sigma")
  )
  expect_equal(as.matrix(fit, variable = "b_fdMe")[, 1], draws[["f_d-e"]])
  expect_equal(as.matrix(fit, variable = "cor_g__Intercept__x")[, 1], draws[["Corr(Intercept, x)"]])
  expect_true(all(c("r_g[s01,Intercept]", "r_g[s12,x]") %in% variables(fit)))
})

test_that("brms spellings of an uncorrelated model, a one-trial binomial and bf() reach Python rewritten", {
  formula_of <- function(...) {
    fit_mock(...)
    mock_env$call$formula
  }
  expect_identical(formula_of(y ~ x + (x | gr(g, cor = FALSE))), "y ~ x + (1 + x || g)")
  expect_identical(formula_of(y ~ x + (1 | g) + (0 + x | g)), "y ~ x + (1 + x || g)")
  expect_identical(formula_of(y ~ x + (1 + x || g)), "y ~ x + (1 + x || g)")
  expect_identical(formula_of(bf(y ~ x + (1 | g))), "y ~ x + (1 | g)")
  expect_identical(formula_of(yb | trials(1) ~ x + (1 | g), family = binomial()), "yb ~ x + (1 | g)")
  expect_identical(mock_env$call$family, "bernoulli")
  expect_error(fit_mock(y ~ x + (1 + x | g) + (0 + z | g)), "either all correlations")
})

test_that("function calls and grouping interactions reach Python as plain columns under brms' names", {
  data <- sim_data()
  data$k <- rep(c(1, 1, 2, 3), length.out = nrow(data))  # level 1 most frequent
  data$h <- rep(c("u", "v"), length.out = nrow(data))
  fit <- fit_mock(log(y) ~ I(x^2) + poly(x, 2) + log(x) + factor(k) + (1 + log(x) | g:h), data = data)
  call <- mock_env$call
  expect_identical(
    call$formula,
    "logy ~ IxE2 + polyx21 + polyx22 + logx + factork + (1 + logx | g_h)"
  )
  expect_identical(names(call$data), c("logy", "IxE2", "polyx21", "polyx22", "logx", "factork", "g_h"))
  expect_equal(call$data$logy, log(data$y))
  expect_equal(call$data$IxE2, data$x^2)
  expect_equal(call$data$polyx22, unname(poly(data$x, 2)[, 2]))
  expect_identical(call$data$factork, factor(data$k))
  expect_identical(call$data$g_h[1:2], c("s01_u", "s01_v"))
  expect_identical(
    head(variables(fit), 10),
    c("b_Intercept", "b_IxE2", "b_polyx21", "b_polyx22", "b_logx", "b_factork2", "b_factork3",
      "sd_g:h__Intercept", "sd_g:h__logx", "cor_g:h__Intercept__logx")
  )
  expect_true(all(c("r_g:h[s01_u,Intercept]", "r_g:h[s12_v,logx]") %in% variables(fit)))
})

test_that("models metabeta cannot fit raise naming brms::brm(), and so do Python's errors", {
  data <- sim_data()
  cannot <- list(
    "three variables" = y ~ x * z * f + (1 | g),
    "one grouping factor" = y ~ x + (1 | g) + (1 | f),
    "IDs" = y ~ x + (1 + x | p | g),
    "center = FALSE" = bf(y ~ x + (1 | g), center = FALSE),
    "0 \\+ Intercept" = y ~ 0 + Intercept + x + (1 | g)
  )
  for (reason in names(cannot)) {
    expect_error(with_sampler(no_network, brm(cannot[[reason]], data = data)), paste0(reason, ".*brms::brm\\(\\)"))
  }
  python_error <- list(prior_table = mock_prior_table, sample = function(...) {
    stop("ValueError: the interaction x:z needs the main effect z: write x*z\nRun `reticulate::py_last_error()` for details.")
  })
  expect_error(
    with_sampler(python_error, brm(y ~ x + (1 | g), data = data)),
    "^the interaction x:z needs the main effect z: write x\\*z\\. Use brms::brm\\(\\) for this model\\.$"
  )
})

test_that("brms priors reach Python as its prior dictionary, without defaults", {
  data <- sim_data()
  data$f <- factor(rep(c("a", "a", "b c", "d-e"), length.out = nrow(data)))
  priors_of <- function(prior) {
    fit_mock(y ~ x * z + f + (1 + x | g), data = data, prior = prior)
    mock_env$call$priors
  }
  expect_null(priors_of(NULL))
  expect_identical(priors_of(prior(normal(0, 20), class = sigma)), list(sigma_eps = list(family = "halfnormal", tau = 20)))

  # a class covers its coefficients, which Python reads in order, so a coefficient's own prior
  # replaces the class's or comes after it; a prior on a dummy names Python's column
  pr <- prior(student_t(5, 0, 2), class = b) +
    prior(student_t(5, 1, 3), class = b, coef = "x:z") +
    prior(student_t(5, 0, 4), class = b, coef = fbc) +
    prior(student_t(5, 300, 50), class = Intercept) +
    prior(exponential(0.2), class = sd) +
    prior(exponential(0.5), class = sd, group = g, coef = x) +
    prior(student_t(5, 0, 20), class = sigma) +
    prior(lkj(2), class = cor)
  expect_identical(priors_of(pr), list(
    fixed = list(
      family = "student", x = list(nu = 0, tau = 2), z = list(nu = 0, tau = 2),
      f = list(nu = 0, tau = 2), `x:z` = list(nu = 1, tau = 3), Intercept = list(nu = 300, tau = 50),
      `f_b c` = list(nu = 0, tau = 4)
    ),
    random_sd = list(family = "exponential", Intercept = list(tau = 5), x = list(tau = 2)),
    sigma_eps = list(family = "halfstudent", tau = 20),
    corr_rfx = list(eta = 2)
  ))
})

test_that("priors metabeta cannot take raise in brms' terms", {
  data <- sim_data()
  check <- function(p) fit_mock(y ~ x + (1 + x | g), data = data, prior = p)
  expect_error(check(prior(cauchy(0, 2), class = b)), "not supported by metabeta")
  expect_error(check(prior(student_t(3, 0, 2), class = b)), "5 degrees of freedom")
  expect_error(check(set_prior("", class = "b")), "Flat priors")
  expect_error(check(prior(normal(1, 2), class = sd)), "centered at zero")
  expect_error(check(prior(normal(0, 1), class = b, lb = 0)), "Bounded priors")
  expect_error(check(prior(normal(0, 1), class = b, coef = nope)), "b_nope ~ normal\\(0, 1\\)")
  expect_error(check(prior(normal(0, 1), class = sd, group = h)), "sd_h ~ normal\\(0, 1\\)")
  expect_error(check(prior(student_t(5, 0, 2), class = Intercept) + prior(normal(0, 1), class = b)), "same family")
  expect_error(fit_mock(y ~ x + (1 + x || g), data = data, prior = prior(lkj(2), class = cor)), "cor ~ lkj\\(2\\)")
})

test_that("get_prior(), validate_prior() and prior_summary() list Python's prior table in brms' terms", {
  data <- sim_data()
  data$f <- factor(rep(c("a", "a", "b c", "d-e"), length.out = nrow(data)))
  gp <- with_mock(get_prior(y ~ x + f + (1 + x | g), data = data))
  expect_identical(mock_env$prior_call$formula, "y ~ x + f + (1 + x | g)")
  expect_null(mock_env$prior_call$priors)
  expect_s3_class(gp, "brmsprior")
  expect_identical(gp$class, c("b", "b", "b", "b", "cor", "cor", "Intercept", "sd", "sd", "sd", "sd", "sigma"))
  expect_identical(gp$coef, c("", "x", "fbc", "fdMe", "", "", "", "", "", "Intercept", "x", ""))
  expect_identical(gp$group, c("", "", "", "", "", "g", "", "", "g", "g", "g", ""))
  expect_identical(
    gp$prior,
    c("", "normal(0, 2.5)", "normal(0, 2.5)", "normal(0, 2.5)", "lkj(1)", "lkj(1)", "normal(100, 25)",
      "", "", "normal(0, 2.5)", "normal(0, 2.5)", "student_t(5, 0, 10)")
  )
  expect_identical(gp$lb[gp$class %in% c("sd", "sigma")], rep("0", 5))
  # where Python's prior applies at other values than brms'
  expect_identical(gp$at[gp$class %in% c("Intercept", "cor")], rep("mean x", 3))
  expect_identical(gp$at[gp$coef == "Intercept"], "mean x")
  expect_identical(unique(gp$source), "default")
  expect_identical(with_mock(default_prior(y ~ x + f + (1 + x | g), data = data)), gp)

  user <- prior(normal(0, 5), class = b) + prior(normal(0, 1), class = sd, coef = x, group = g)
  vp <- with_mock(validate_prior(user, y ~ x + f + (1 + x | g), data = data))
  expect_identical(mock_env$prior_call$priors, list(
    fixed = list(family = "normal", x = list(nu = 0, tau = 5), f = list(nu = 0, tau = 5)),
    random_sd = list(family = "halfnormal", x = list(tau = 1))
  ))
  expect_identical(vp$source[vp$class == "b"], c("user", "(vectorized)", "(vectorized)", "(vectorized)"))
  expect_identical(vp$source[vp$class == "sd"], c("default", "default", "default", "user"))
  fit <- fit_mock(y ~ x + f + (1 + x | g), data = data, prior = user)
  expect_identical(prior_summary(fit), vp)
  expect_identical(prior_summary(fit, all = FALSE), vp[nzchar(vp$prior), ])
})

test_that("one warning lists the columns Python's preprocessing changed", {
  data <- sim_data()
  data$Dose <- data$x
  audited <- mock_python
  audited$sample <- function(...) {
    out <- mock_sample(...)
    # Python's audit names the columns in lower case
    out$report <- list(
      dropped_heavy_missing = list(), dropped_near_constant = list(), dropped_correlated = list(),
      imputed_columns = list(dose = 1L), winsorized_columns = list(dose = 1L),
      count_transformed_columns = list(), lumped_categories = list(f = list("b c")),
      dropped_rare_category_rows = 0L, dropped_nonfinite_y_rows = 0L, dropped_missing_group_rows = 2L
    )
    out
  }
  expect_warning(
    with_sampler(audited, brm(y ~ Dose + f + (1 | g), data = data, iter = 40, warmup = 20, seed = 1)),
    paste0(
      "metabeta's preprocessing changed the data, which brms fits as given: imputed missing ",
      "values in 'Dose'; winsorized 'Dose' at the mean ± 4 SD; pooled rare levels of 'f'; ",
      "dropped 2 rows without a group."
    ),
    fixed = TRUE
  )
  expect_no_warning(fit_mock(y ~ Dose + f + (1 | g), data = data))
})

test_that("sampling runs 4 chains and ignores other values of 'chains' with a warning", {
  expect_warning(fit <- fit_mock(y ~ x + (1 | g), chains = 2), "layout of 4 chains")
  expect_identical(nchains(fit), 4L)
  expect_equal(mock_env$call$n_samples, 80)
})

test_that("control = list(refine = 'is') corrects the draws by importance sampling", {
  fit <- fit_mock(y ~ x + (1 | g), control = list(refine = "is"))
  expect_identical(mock_env$call$refine, "is")
  expect_false(mock_env$call$random_walk)
  # the layout of 4 chains, without a burn-in
  expect_identical(nchains(fit), 4L)
  expect_equal(as.matrix(fit, variable = "b_x")[, 1], mock_env$out$draws$x)
  text <- paste(capture.output(print(fit)), collapse = "\n")
  expect_match(text, "iter = 20; warmup = 0;", fixed = TRUE)
  expect_match(text, "importance sampling")
  expect_match(text, "Pareto k of the weights: 0.30", fixed = TRUE)
  expect_match(text, "Rhat does not diagnose")
  expect_no_match(text, "acceptance rate")
})

test_that("random_walk = TRUE implies Metropolis-Hastings and contradicts an explicit 'is'", {
  fit_mock(y ~ x + (1 | g), control = list(random_walk = TRUE))
  expect_identical(mock_env$call[c("refine", "random_walk")], list(refine = "imh", random_walk = TRUE))
  expect_error(fit_mock(y ~ x + (1 | g), control = list(refine = "is", random_walk = TRUE)), "refine = 'imh'")
  expect_error(fit_mock(y ~ x + (1 | g), control = list(refine = "nuts")), "'imh'.*'is'")

  # the option counts as the argument, which overrides it
  old <- options(metabeta.random_walk = TRUE)
  on.exit(options(old))
  expect_error(fit_mock(y ~ x + (1 | g), control = list(refine = "is")), "refine = 'imh'")
  fit_mock(y ~ x + (1 | g), control = list(refine = "is", random_walk = FALSE))
  expect_identical(mock_env$call$refine, "is")
})

test_that("an algorithm that returns the network posterior ignores refine", {
  fit <- fit_mock(y ~ x + (1 | g), algorithm = "meanfield", control = list(refine = "is"))
  expect_false(mock_env$call$refine)
  expect_match(paste(capture.output(suppressWarnings(print(fit))), collapse = " "), "without Metropolis-Hastings refinement")
})

test_that("a failed Pareto k check warns, and the summary names the network posterior", {
  failed <- mock_with(psis_k = 0.93, psis_fallback = TRUE)
  expect_warning(
    fit <- with_sampler(failed, brm(y ~ x + (1 | g), data = sim_data(), iter = 40, warmup = 20, seed = 1,
      control = list(refine = "is"))),
    "Pareto k.*0\\.93.*control = list\\(random_walk = TRUE\\)"
  )
  expect_match(
    paste(capture.output(suppressWarnings(print(fit))), collapse = " "),
    "Pareto k of the importance weights was 0\\.93 > 0\\.7, so the draws are the uncorrected network posterior"
  )
})

test_that("update() keeps the correction, and random_walk = TRUE switches it", {
  fit <- fit_mock(y ~ x + (1 | g), control = list(refine = "is"))
  with_mock(update(fit, seed = 5))
  expect_identical(mock_env$call$refine, "is")
  with_mock(update(fit, seed = 5, control = list(random_walk = TRUE)))
  expect_identical(mock_env$call[c("refine", "random_walk")], list(refine = "imh", random_walk = TRUE))
})

test_that("priors and data outside the trained range warn once in brms' terms", {
  flagged <- mock_python
  flagged$sample <- function(...) {
    out <- mock_sample(...)
    out$safeguards[c("prior_flag", "prior_outside", "size_flag", "size_outside")] <- list(
      TRUE, "tau_rfx 2.5 outside [0.021, 1.91]", TRUE, "m=250 > max_m=200"
    )
    out
  }
  warnings <- testthat::capture_warnings(with_sampler(flagged, brm(y ~ x + (1 | g), data = sim_data(), iter = 100, warmup = 50, seed = 1)))
  expect_length(warnings, 2)
  expect_match(warnings[1], "scale of sd 2.5 outside [0.021, 1.91]", fixed = TRUE)
  expect_match(warnings[2], "larger than metabeta's networks were trained on: m=250 > max_m=200", fixed = TRUE)
})

test_that("sample_prior = 'yes' adds draws from Python's prior table, and 'only' raises", {
  fit <- with_mock(brm(y ~ x + (1 + x | g), data = sim_data(), sample_prior = "yes", iter = 1000, warmup = 0, seed = 1))
  vars <- variables(fit)
  expect_true(all(c("prior_Intercept", "prior_b_x", "prior_sd_g__Intercept", "prior_sd_g__x",
    "prior_sigma", "prior_cor_g") %in% vars))
  expect_false("lprior" %in% vars)
  # the mock's table: N(100, 25) on the intercept, HT5(10) on sigma
  intercept <- as.matrix(fit, variable = "prior_Intercept")[, 1]
  expect_equal(c(mean(intercept), sd(intercept)), c(100, 25), tolerance = 0.05)
  expect_true(all(as.matrix(fit, variable = "prior_sigma") >= 0))
  expect_error(fit_mock(y ~ x + (1 | g), sample_prior = "only"), "sample_prior = 'only'.*brms::brm\\(\\)")
})

test_that("the marginal likelihood is Python's evidence, already in the data's units", {
  all_pars <- save_pars(all = TRUE)
  fit <- with_mock(brm(y ~ x + (1 | g), data = sim_data(), iter = 100, warmup = 50, seed = 1, save_pars = all_pars))
  # the mock's log evidence is -100 - d - q
  expect_equal(with_sampler(no_network, bridge_sampler(fit))$logml, -103)
  plain <- with_mock(brm(y ~ x + (1 | g), data = sim_data(), iter = 100, warmup = 50, seed = 1))
  expect_equal(with_mock(bridge_sampler(plain))$logml, -103)
  expect_true(mock_env$call$evidence)
  expect_identical(mock_env$call$seed, 1)
})

test_that("summaries of the draws work without a design", {
  data <- sim_data()
  data$f <- factor(rep(c("a", "a", "b c", "d-e"), length.out = nrow(data)))
  fit <- fit_mock(y ~ x + f + (1 + x | g), data = data)
  expect_identical(rownames(fixef(fit)), c("Intercept", "x", "fbc", "fdMe"))
  expect_identical(dim(ranef(fit)$g), c(12L, 4L, 2L))
  expect_identical(dimnames(coef(fit, summary = FALSE)$g)[[3]], c("Intercept", "x", "fbc", "fdMe"))
  expect_identical(dim(VarCorr(fit)$g$cor), c(2L, 4L, 2L))
  expect_identical(ngrps(fit), list(g = 12L))
  expect_identical(fit$ranef$coef, c("Intercept", "x"))
  expect_identical(nobs(fit), 96L)
  expect_equal(fit$data, data[c("y", "x", "f", "g")], ignore_attr = "data_name")
  expect_output(suppressWarnings(print(fit)), "Regression Coefficients:")
  expect_s3_class(hypothesis(fit, "x > 0"), "brmshypothesis")
})

test_that("mb() is brm() under metabeta's own name", {
  expect_identical(mb, brm)
})
