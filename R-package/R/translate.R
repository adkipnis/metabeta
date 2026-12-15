# The translation of a brms model into the arguments of Python's MetaBeta.sample: the data frame
# with the columns the model uses, Python's formula and the names that take Python's
# coefficients back to brms'. Python owns everything else: missing values, coding,
# standardization, products and priors' units.
#
# Python's formulas name columns only, so every variable written as a call (I(x^2),
# poly(x, 2), log(x), factor(x), in the response too) is evaluated into columns named as brms
# names its coefficients (IxE2, polyx21, logx, factorx), and a grouping interaction g1:g2
# into a column g1_g2 whose labels are brms' level names.

# Parse formula and family and translate the model. Returns a list with the brms formula and
# family, the likelihood, the model's variables as given (frame), Python's data frame and
# formula and its prior dictionary (priors, set by the caller), the calls that rebuild Python's
# columns on new data (calls), the response's and the grouping factor's columns, the categorical
# columns (whose dummies Python names '<column>_<level>'), and the grouping factor's brms name
# and levels.
translate_model <- function(formula, data, family, family_given = TRUE) {
  bform <- brmsformula(formula)
  # as in brms, a family set in bf() is used unless brm() was given one explicitly
  if (is.null(bform$family) || family_given) bform$family <- validate_family(family)
  likelihood <- family_likelihood(bform$family)
  spec <- parse_model_formula(bform)
  if (missing(data) || is.null(data)) stop2("Argument 'data' is missing.")
  data <- as.data.frame(data)
  missing_vars <- setdiff(all.vars(bform$formula), names(data))
  if (length(missing_vars)) {
    stop2("The following variables can neither be found in 'data' nor in 'data2':\n", collapse_comma(missing_vars))
  }

  columns <- new_columns(data, environment(bform$formula))
  resp <- columns$add(spec$resp)
  fixed <- lapply(spec$fixed_terms, columns$term)
  random <- lapply(spec$random_terms, columns$term)
  group <- columns$group(spec$group_vars)
  frame <- droplevels(as.data.frame(columns$values, optional = TRUE))
  frame[[resp]] <- model_response(frame[[resp]], bform$family$family, spec, data)

  categorical <- vapply(frame, function(x) is.factor(x) || is.character(x) || is.logical(x), TRUE)
  list(
    formula = bform, family = bform$family, likelihood = likelihood,
    frame = data[all.vars(bform$formula)], data = frame,
    python_formula = python_formula(resp, unlist(fixed), spec$intercept, unlist(random),
      spec$random_intercept, spec$correlated, group),
    calls = columns$calls, response = resp, group_column = group,
    y = frame[[resp]], categorical = names(frame)[categorical], intercept = spec$intercept,
    fixed_terms = unlist(fixed), random_terms = c(if (spec$random_intercept) "Intercept", unlist(random)),
    group = spec$group, group_vars = spec$group_vars, levels = levels(as.factor(frame[[group]])),
    correlated = spec$correlated
  )
}

# The columns handed to Python, collected in the order the formula uses them, with the call that
# rebuilds each on new data (as predict.lm does, poly() and scale() keep the fit's coefficients).
# add() returns the column names of one variable as written, term() those of a term (a product of
# variables) and group() the grouping column.
new_columns <- function(data, env) {
  self <- environment()
  values <- list()
  calls <- list()
  put <- function(name, value, call) {
    if (!is.null(values[[name]]) && !identical(values[[name]], value)) {
      stop2("The column '", name, "' that metabeta would create for the formula is already in 'data'. Rename it.")
    }
    self$values[[name]] <- value
    self$calls[[name]] <- call
    name
  }
  add <- function(expr) {
    if (expr %in% names(data)) return(put(expr, data[[expr]], as.name(expr)))
    value <- eval(str2lang(expr), data, env)
    call <- stats::makepredictcall(value, str2lang(expr))
    if (is.matrix(value) && ncol(value) > 1) {
      names <- rename_coef(paste0(expr, colnames(value) %||% seq_len(ncol(value))))
      return(vapply(seq_along(names), function(k) {
        put(names[k], unname(value[, k]), as.call(list(as.name("["), call, quote(expr = ), k)))
      }, ""))
    }
    put(rename_coef(expr), if (is.matrix(value)) as.vector(value) else value, call)
  }
  term <- function(factors) {
    out <- ""
    for (f in factors) out <- as.vector(outer(out, add(f), function(a, b) ifelse(nzchar(a), paste0(a, ":", b), b)))
    out
  }
  group <- function(vars) {
    if (length(vars) == 1) return(add(vars))
    labels <- do.call(paste, c(lapply(vars, function(v) as.character(data[[v]])), sep = "_"))
    put(paste(vars, collapse = "_"), labels, as.call(c(as.name("paste"), lapply(vars, as.name), sep = "_")))
  }
  self
}

# Python's columns of the model on new data, from the calls that built them in the fit; the
# response if 'response' or if 'newdata' holds its variables. Without 'group', predictions leave
# the group effects out, so the grouping column holds the first fitted level.
model_data <- function(model, newdata, response = FALSE, group = TRUE) {
  newdata <- as.data.frame(newdata)
  calls <- model$calls
  if (!response && !all(all.vars(calls[[model$response]]) %in% names(newdata))) calls[[model$response]] <- NULL
  if (!group) calls[[model$group_column]] <- NULL
  missing_vars <- setdiff(unlist(lapply(calls, all.vars)), names(newdata))
  if (length(missing_vars)) {
    stop2("The following variables can neither be found in 'data' nor in 'data2':\n", collapse_comma(missing_vars))
  }
  env <- environment(model$formula$formula)
  columns <- lapply(calls, function(call) {
    value <- eval(call, newdata, env)
    if (is.matrix(value)) as.vector(value) else unname(value)
  })
  if (!group) columns[[model$group_column]] <- rep(model$levels[1], nrow(newdata))
  out <- as.data.frame(columns, optional = TRUE)
  if (!is.null(out[[model$response]])) {
    out[[model$response]] <- model_response(out[[model$response]], model$family$family, parse_model_formula(model$formula), newdata)
  }
  out
}

# Python's formula: the response, the population-level terms and one group-level term.
python_formula <- function(resp, fixed, intercept, random, random_intercept, correlated, group) {
  fixed <- c(if (!intercept) "0", fixed)
  if (!length(fixed)) fixed <- "1"
  random <- c(if (random_intercept) "1" else "0", random)
  bar <- if (correlated) " | " else " || "
  paste0(resp, " ~ ", paste(fixed, collapse = " + "), " + (", paste(random, collapse = " + "), bar, group, ")")
}

# The response, checked against the family (as in brms): a two-level factor or a logical
# becomes 0/1, and a binomial model needs one trial.
model_response <- function(y, family, spec, data) {
  if (family %in% c("bernoulli", "binomial")) {
    if (is.factor(y) && nlevels(y) <= 2) y <- as.numeric(y) - 1  # second level = 1
    if (is.logical(y)) y <- as.numeric(y)
    if (!all(y %in% c(0, 1, NA))) stop2("Family '", family, "' requires responses to contain only two different values.")
  }
  if (family == "binomial") {
    trials <- if (is.null(spec$trials)) max(y, na.rm = TRUE) else eval(spec$trials, data)
    if (is.null(spec$trials)) warning2("Using the maximum response value as the number of trials.")
    if (any(trials != 1)) stop2("metabeta supports binomial models with one trial only. Use brms::brm() for more trials.")
  }
  if (!is.numeric(y)) stop2("Family '", family, "' requires numeric responses.")
  if (family == "poisson") {
    if (any(y != round(y), na.rm = TRUE)) stop2("Family 'poisson' requires integer responses.")
    if (any(y < 0, na.rm = TRUE)) stop2("Family 'poisson' requires response greater than or equal to 0.")
  }
  y
}
