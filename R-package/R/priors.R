# Priors: brmsprior objects, metabeta's default priors, the combination of defaults and
# user priors, and the translation of the result to the network's scale.

PRIOR_COLUMNS <- c("prior", "class", "coef", "group", "resp", "dpar", "nlpar", "lb", "ub", "tag", "source")

new_brmsprior <- function(df) {
  df <- as.data.frame(df, stringsAsFactors = FALSE)
  for (col in setdiff(PRIOR_COLUMNS, names(df))) {
    df[[col]] <- rep(if (col %in% c("lb", "ub")) NA_character_ else "", nrow(df))
  }
  df[] <- lapply(df, as.character)
  df <- df[c(PRIOR_COLUMNS, intersect("at", names(df)))]
  rownames(df) <- NULL
  class(df) <- c("brmsprior", "data.frame")
  df
}

as_plain_df <- function(x) {
  class(x) <- "data.frame"
  x
}

#' Prior definitions for metabeta models
#'
#' Define priors for parameters or classes of parameters, as in \pkg{brms}.
#' `prior()` takes unquoted arguments, `prior_()` one-sided formulas, and
#' `set_prior()` / `prior_string()` character strings.
#'
#' Classes: `b` (population-level effects), `Intercept` (the intercept at the
#' predictor means, as in \pkg{brms}), `sd` (group-level standard deviations),
#' `cor` or `L` (their correlations) and `sigma` (residual standard deviation).
#' The network was trained on these distributions only: `normal(mu, sigma)` or
#' `student_t(5, mu, sigma)` for `b` and `Intercept` (one family for all);
#' `normal(0, sigma)`, `student_t(5, 0, sigma)` or `exponential(rate)` for `sd`
#' (one family for all) and `sigma`, truncated at zero; and `lkj(eta)` for
#' `cor`. Other distributions and flat priors raise an error in [brm()].
#'
#' @param prior A character string defining a distribution (for `prior()` an
#'   unquoted expression, for `prior_()` a one-sided formula).
#' @param class,coef,group Parameter class, coefficient and grouping factor.
#' @param resp,dpar,nlpar,tag,check Accepted for compatibility.
#' @param lb,ub Bounds; only the implicit lower bound 0 of `sd` and `sigma` is
#'   supported.
#' @param ... Arguments passed to `set_prior()`.
#' @return An object of class `brmsprior`.
#' @examples
#' prior(normal(0, 10), class = b) +
#'   prior(normal(0, 20), class = sd, group = Subject)
#' set_prior("lkj(2)", class = "cor")
#' @export
set_prior <- function(prior, class = "b", coef = "", group = "", resp = "", dpar = "",
                      nlpar = "", lb = NA, ub = NA, tag = "", check = TRUE) {
  columns <- list(
    prior = prior, class = class, coef = coef, group = group, resp = resp, dpar = dpar,
    nlpar = nlpar, lb = lb, ub = ub, tag = tag, source = "user"
  )
  n <- max(lengths(columns))
  new_brmsprior(lapply(columns, function(x) rep_len(as.character(x), n)))
}

#' @rdname set_prior
#' @export
prior <- function(prior, ...) {
  args <- as.list(match.call())[-1]
  args <- lapply(args, function(x) if (is.character(x)) x else deparse1(x))
  args$check <- NULL
  do.call(set_prior, args)
}

#' @rdname set_prior
#' @export
prior_ <- function(prior, ...) {
  args <- lapply(list(prior = prior, ...), function(x) {
    if (inherits(x, "formula")) deparse1(x[[length(x)]]) else x
  })
  do.call(set_prior, args)
}

#' @rdname set_prior
#' @export
prior_string <- function(prior, ...) set_prior(prior, ...)

#' @rdname set_prior
#' @export
empty_prior <- function() new_brmsprior(data.frame(prior = character(0)))

#' Checks if argument is a `brmsprior` object
#' @param x An R object.
#' @return `TRUE` or `FALSE`.
#' @export
is.brmsprior <- function(x) inherits(x, "brmsprior")

#' @export
c.brmsprior <- function(x, ..., replace = FALSE) {
  priors <- Filter(Negate(is.null), list(x, ...))
  if (!all(vapply(priors, is.brmsprior, TRUE))) stop2("All objects must be of class 'brmsprior'.")
  out <- do.call(rbind, lapply(priors, function(p) as_plain_df(p)[PRIOR_COLUMNS]))
  key <- paste(out$class, out$coef, out$group, out$resp, out$dpar, out$nlpar)
  if (!replace && anyDuplicated(key)) stop2("Duplicated prior specifications are not allowed.")
  new_brmsprior(out[!duplicated(key, fromLast = TRUE), ])
}

#' @export
"+.brmsprior" <- function(e1, e2) c(e1, e2)

#' @export
print.brmsprior <- function(x, show_df = NULL, ...) {
  if (is.null(show_df)) show_df <- nrow(x) > 1
  if (show_df) {
    print(as_plain_df(x), row.names = FALSE)
  } else {
    bounds <- ifelse(x$lb %in% "0", "<lower=0> ", "")
    cat(paste0(bounds, prior_label(x), " ~ ", ifelse(nzchar(x$prior), x$prior, "(flat)")), sep = "\n")
  }
  invisible(x)
}

# Parameter labels of prior rows as in brms, e.g. "b_Days" or "sd_Subject__Intercept".
prior_label <- function(x) {
  label <- ifelse(nzchar(x$group), paste0(x$class, "_", x$group), x$class)
  ifelse(nzchar(x$coef), paste0(label, ifelse(nzchar(x$group), "__", "_"), x$coef), label)
}

# Priors for Python ------------------------------------------------------------------

# Parse a prior string such as "student_t(5, 0, 2.5)" into list(dist, args).
parse_prior <- function(string) {
  if (!nzchar(string)) return(list(dist = "flat", args = list(), string = string))
  e <- str2lang(string)
  dist <- deparse1(e[[1]])
  args <- tryCatch(lapply(as.list(e)[-1], eval, envir = baseenv()), error = function(err) {
    stop2("The arguments of prior '", string, "' must be numbers.")
  })
  known <- list(normal = c("mu", "sigma"), student_t = c("nu", "mu", "sigma"), exponential = "lambda", lkj = "eta")
  if (dist %in% names(known)) {
    if (length(args) != length(known[[dist]])) stop2("Prior '", string, "' has the wrong number of arguments.")
    names(args) <- known[[dist]]
  }
  list(dist = dist, args = args, string = string)
}

# The distribution of a prior, checked against those the network was trained on.
# Location priors (b, Intercept): normal or student_t(5). Scale priors (sd, sigma):
# half-normal, half-student_t(5) or exponential. Returns Python's family name, location and
# scale.
prior_family <- function(string, parameter, kind = c("location", "scale")) {
  kind <- match.arg(kind)
  p <- parse_prior(string)
  allowed <- if (kind == "location") "normal() and student_t(5, ...)" else "normal(0, ...), student_t(5, 0, ...) and exponential()"
  if (p$dist == "flat") stop2("Flat priors are not supported by metabeta (parameter '", parameter, "'). Specify a proper prior, e.g. normal(0, 10).")
  if (!p$dist %in% c("normal", "student_t", if (kind == "scale") "exponential")) {
    stop2("The prior '", string, "' of parameter '", parameter, "' is not supported by metabeta, which was trained on ", allowed, " priors.")
  }
  if (p$dist == "student_t" && p$args$nu != 5) {
    stop2("metabeta supports student_t priors with 5 degrees of freedom only (parameter '", parameter, "' has '", string, "').")
  }
  if (kind == "scale" && p$dist != "exponential" && p$args$mu != 0) {
    stop2("Priors of standard deviations must be centered at zero (parameter '", parameter, "' has '", string, "').")
  }
  half <- if (kind == "scale") "half" else ""
  switch(p$dist,
    normal = list(family = paste0(half, "normal"), location = p$args$mu, scale = p$args$sigma),
    student_t = list(family = paste0(half, "student"), location = p$args$mu, scale = p$args$sigma),
    exponential = list(family = "exponential", location = 0, scale = 1 / p$args$lambda)
  )
}

# The user's brms priors as Python's prior dictionary (fixed, random_sd, sigma_eps, corr_rfx)
# in the data's units, so every default is Python's. As in brms, a prior on a class or a
# group covers the coefficients without a prior of their own: Python reads the entries in
# order, so a coefficient's own prior replaces the class's or comes after it.
python_priors <- function(prior, model) {
  if (is.null(prior)) return(NULL)
  if (!is.brmsprior(prior)) stop2("Argument 'prior' must be created by prior() or set_prior().")
  prior$class[prior$class == "L"] <- "cor"
  prior$prior <- sub("^lkj_corr_cholesky\\(", "lkj(", prior$prior)
  prior <- prior[order(nzchar(prior$coef), nzchar(prior$group)), ]
  fixed <- list()
  random_sd <- list()
  out <- list()
  for (i in seq_len(nrow(prior))) {
    p <- prior[i, ]
    if (!is.na(p$ub) || (!is.na(p$lb) && !(p$class %in% c("sd", "sigma") && p$lb == "0"))) {
      stop2("Bounded priors are not supported by metabeta (class '", p$class, "').")
    }
    keys <- prior_keys(p, model)
    if (!length(keys) || nzchar(p$resp) || nzchar(p$dpar) || nzchar(p$nlpar)) {
      stop2(
        "The following priors do not correspond to any model parameter: \n",
        prior_label(p), " ~ ", p$prior, "\nFunction 'default_prior' might be helpful to you."
      )
    }
    if (p$class %in% c("b", "Intercept")) {
      f <- prior_family(p$prior, prior_label(p), "location")
      fixed$family <- c(fixed$family, f$family)
      for (k in keys) fixed[[k]] <- list(nu = f$location, tau = f$scale)
    } else if (p$class == "sd") {
      f <- prior_family(p$prior, prior_label(p), "scale")
      random_sd$family <- c(random_sd$family, f$family)
      for (k in keys) random_sd[[k]] <- list(tau = f$scale)
    } else if (p$class == "sigma") {
      f <- prior_family(p$prior, "sigma", "scale")
      out$sigma_eps <- list(family = f$family, tau = f$scale)
    } else {
      eta <- parse_prior(p$prior)
      if (eta$dist != "lkj") stop2("The prior of the correlations must be lkj(eta) (got '", p$prior, "').")
      out$corr_rfx <- list(eta = eta$args$eta)
    }
  }
  if (length(unique(fixed$family)) > 1) {
    stop2("metabeta requires all population-level priors (classes 'b' and 'Intercept') to come from the same family.")
  }
  if (length(unique(random_sd$family)) > 1) {
    stop2("metabeta requires the priors of all group-level standard deviations (class 'sd') to come from the same family.")
  }
  if (length(fixed)) fixed$family <- fixed$family[1]
  if (length(random_sd)) random_sd$family <- random_sd$family[1]
  c(if (length(fixed)) list(fixed = fixed), if (length(random_sd)) list(random_sd = random_sd), out)
}

# Python's names of the parameters a prior row covers: Python's terms for a class or a group
# (a categorical column stands for its dummies), its coefficient's name otherwise.
prior_keys <- function(p, model) {
  group_ok <- !nzchar(p$group) || p$group == model$group
  switch(p$class,
    b = if (!nzchar(p$group)) {
      if (nzchar(p$coef)) python_coef(p$coef, model$fixed_terms, model) else model$fixed_terms
    },
    Intercept = if (!nzchar(p$group) && !nzchar(p$coef) && model$intercept) "Intercept",
    sd = if (group_ok) {
      if (nzchar(p$coef)) python_coef(p$coef, model$random_terms, model) else model$random_terms
    },
    sigma = if (!nzchar(p$group) && !nzchar(p$coef) && model$likelihood == "gaussian") "sigma",
    cor = if (group_ok && !nzchar(p$coef) && model$correlated && length(model$random_terms) > 1) "cor"
  )
}

# Python's name of the coefficient brms calls `coef` among the coefficients of `terms`.
python_coef <- function(coef, terms, model) {
  candidates <- unlist(lapply(terms, function(term) {
    out <- ""
    for (part in strsplit(term, ":", fixed = TRUE)[[1]]) {
      own <- if (part %in% model$categorical) paste0(part, "_", unique(as.character(model$data[[part]]))) else part
      out <- as.vector(outer(out, own, function(a, b) ifelse(nzchar(a), paste0(a, ":", b), b)))
    }
    out
  }))
  candidates[vapply(candidates, brms_coef, "", categorical = model$categorical) == coef]
}

# User interface ---------------------------------------------------------------------

#' Default priors of metabeta models
#'
#' The priors metabeta uses by default, in the format of \pkg{brms} and in the
#' data's units: Python's weakly informative priors scaled to the data (flat
#' priors are not supported). Column `at` names the predictors at whose means a
#' prior applies where \pkg{brms} would apply it at 0: the intercept, a main
#' effect of a product, and beside random slopes the random intercept's SD and
#' the correlations.
#'
#' @param object,formula A model formula (or `brmsformula`), or a fitted model.
#' @param data A data frame containing all model variables.
#' @param family A description of the response distribution.
#' @param autocor,data2,knots,sparse Accepted for compatibility.
#' @param drop_unused_levels Should unused factor levels be dropped?
#' @param ... Further arguments passed to methods.
#' @return An object of class `brmsprior`.
#' @export
default_prior <- function(object, ...) UseMethod("default_prior")

#' @rdname default_prior
#' @export
default_prior.default <- function(object, data, family = gaussian(), autocor = NULL,
                                  data2 = NULL, knots = NULL, drop_unused_levels = TRUE,
                                  sparse = NULL, ...) {
  prior_table(translate_model(object, data, family))
}

#' @rdname default_prior
#' @export
default_prior.metabetafit <- function(object, ...) prior_table(object$metabeta$model)

#' @rdname default_prior
#' @export
get_prior <- function(formula, ...) default_prior(formula, ...)

#' Validate prior specifications
#'
#' The full prior of a model: the defaults combined with the user's priors.
#'
#' @inheritParams default_prior
#' @param prior Priors specified by the user, e.g. created by [prior()].
#' @param formula A model formula or `brmsformula`.
#' @param sample_prior,data2,knots Accepted for compatibility.
#' @return An object of class `brmsprior`.
#' @export
validate_prior <- function(prior, formula, data, family = gaussian(), sample_prior = "no",
                           data2 = NULL, knots = NULL, drop_unused_levels = TRUE, ...) {
  model <- translate_model(formula, data, family)
  model$priors <- python_priors(prior, model)
  prior_table(model, prior)
}

#' @export
prior_summary.metabetafit <- function(object, all = TRUE, ...) {
  if (all) object$prior else object$prior[nzchar(object$prior$prior), ]
}

# The prior of every parameter, from Python's prior table (MetaBeta.prior_table).
prior_table <- function(model, user_prior = NULL) {
  table <- tryCatch(
    python_prior_table(model$data, model$python_formula, model$priors, model$likelihood),
    error = explain_python_error
  )
  brms_prior_table(table, model, user_prior)
}

# Python's prior table as brms lists it: one row per class, group and coefficient, the user's
# statements marked as in brms. Column `at` states where Python's prior applies at the predictors'
# means, not at 0.
brms_prior_table <- function(table, model, user_prior) {
  g <- model$group
  n <- function(x) signif(x, 4)
  row <- function(prior, class, coef = "", group = "", lb = "", at = "") {
    c(prior = prior, class = class, coef = coef, group = group, lb = lb, ub = "", source = "default", at = at)
  }
  rows <- list(row("", "sd", lb = "0"), row("", "sd", group = g, lb = "0"))
  for (i in seq_len(nrow(table))) {
    r <- table[i, ]
    p <- r$parameter
    prior <- switch(r$family,
      normal = sprintf("normal(%s, %s)", n(r$location), n(r$scale)),
      student = sprintf("student_t(%s, %s, %s)", r$df, n(r$location), n(r$scale)),
      halfnormal = sprintf("normal(0, %s)", n(r$scale)),
      halfstudent = sprintf("student_t(%s, 0, %s)", r$df, n(r$scale)),
      exponential = sprintf("exponential(%s)", n(1 / r$scale)),
      lkj = sprintf("lkj(%s)", n(r$eta))
    )
    rows <- c(rows, if (p == "Intercept") {
      list(row(prior, "Intercept", at = r$at))
    } else if (p == "\u03c3_Residual") {
      list(row(prior, "sigma", lb = "0"))
    } else if (startsWith(p, "\u03c3_")) {
      list(row(prior, "sd", brms_coef(substring(p, 3), model$categorical), g, lb = "0", at = r$at))
    } else if (startsWith(p, "Corr(")) {
      # one LKJ prior on all correlations
      if (!any(vapply(rows, function(x) x[["class"]] == "cor", TRUE))) list(row(prior, "cor", at = r$at), row(prior, "cor", group = g, at = r$at))
    } else {
      list(row(prior, "b", brms_coef(p, model$categorical), at = r$at))
    })
  }
  if (any(vapply(rows, function(x) x[["class"]] == "b", TRUE))) rows <- c(list(row("", "b")), rows)
  out <- as.data.frame(do.call(rbind, rows))
  out <- out[order(tolower(out$class), nzchar(out$group), nzchar(out$coef), seq_len(nrow(out))), ]
  new_brmsprior(mark_user_priors(out, user_prior))
}

# Mark the rows the user's priors set as brms does: "user" on the row a statement names,
# "(vectorized)" on the rows a class or group statement covers.
mark_user_priors <- function(table, prior) {
  if (is.null(prior)) return(table)
  prior$class[prior$class == "L"] <- "cor"
  prior <- prior[order(nzchar(prior$coef), nzchar(prior$group)), ]
  for (i in seq_len(nrow(prior))) {
    p <- prior[i, ]
    named <- table$class == p$class & table$coef == p$coef & table$group == p$group
    table$prior[named] <- p$prior
    table$source[named] <- "user"
    if (!nzchar(p$coef)) {
      covered <- table$class == p$class & (nzchar(table$coef) | nzchar(table$group)) & table$source != "user"
      if (nzchar(p$group)) covered <- covered & table$group == p$group
      table$source[covered] <- "(vectorized)"
    }
  }
  table
}
