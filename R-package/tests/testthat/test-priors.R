test_that("prior() and friends build brmsprior objects like brms", {
  p <- prior(normal(0, 10), class = b, coef = x) + prior(lkj(2), class = cor)
  expect_s3_class(p, "brmsprior")
  expect_identical(
    names(p),
    c("prior", "class", "coef", "group", "resp", "dpar", "nlpar", "lb", "ub", "tag", "source")
  )
  expect_identical(p$prior, c("normal(0, 10)", "lkj(2)"))
  expect_identical(p$coef, c("x", ""))
  expect_identical(p$source, c("user", "user"))
  expect_identical(prior_(~ normal(0, 1), class = ~sd)$class, "sd")
  expect_identical(set_prior(c("normal(0, 1)", "normal(0, 2)"), coef = c("a", "b"))$coef, c("a", "b"))
  # brms' own c.brmsprior takes over once a test has loaded brms
  expect_error(metabeta:::c.brmsprior(prior(normal(0, 1)), prior(normal(0, 2))), "Duplicated")
  expect_output(print(prior(normal(0, 10), class = b)), "b ~ normal(0, 10)", fixed = TRUE)
})
