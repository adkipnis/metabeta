# The translation of a brms model into the arguments of Python's Api.sample: the data frame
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
# formula and its prior dictionary (priors, set by the caller), the response, the categorical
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
    y = frame[[resp]], categorical = names(frame)[categorical], intercept = spec$intercept,
    fixed_terms = unlist(fixed), random_terms = c(if (spec$random_intercept) "Intercept", unlist(random)),
    group = spec$group, levels = levels(as.factor(frame[[group]])), correlated = spec$correlated
  )
}

# The columns handed to Python, collected in the order the formula uses them. add() returns
# the column names of one variable as written, term() those of a term (a product of variables)
# and group() the grouping column.
new_columns <- function(data, env) {
  self <- environment()
  values <- list()
  put <- function(name, value) {
    if (!is.null(values[[name]]) && !identical(values[[name]], value)) {
      stop2("The column '", name, "' that metabeta would create for the formula is already in 'data'. Rename it.")
    }
    self$values[[name]] <- value
    name
  }
  add <- function(expr) {
    if (expr %in% names(data)) return(put(expr, data[[expr]]))
    value <- eval(str2lang(expr), data, env)
    if (is.matrix(value) && ncol(value) > 1) {
      names <- rename_coef(paste0(expr, colnames(value) %||% seq_len(ncol(value))))
      return(vapply(seq_along(names), function(k) put(names[k], unname(value[, k])), ""))
    }
    put(rename_coef(expr), if (is.matrix(value)) as.vector(value) else value)
  }
  term <- function(factors) {
    out <- ""
    for (f in factors) out <- as.vector(outer(out, add(f), function(a, b) ifelse(nzchar(a), paste0(a, ":", b), b)))
    out
  }
  group <- function(vars) {
    if (length(vars) == 1) return(add(vars))
    labels <- do.call(paste, c(lapply(vars, function(v) as.character(data[[v]])), sep = "_"))
    put(paste(vars, collapse = "_"), labels)
  }
  self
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
