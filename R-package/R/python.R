# Bridge to the metabeta Python package.
#
# R translates the brms model and hands `MetaBeta.sample()` the data frame, Python's formula and
# the priors in the data's units; Python owns the rest. A fitted model holds R arrays of Python's
# draws and, for the session, Python's result, from which its predictions come; a fit read back by
# readRDS() rebuilds the result by refitting with its seed.

.metabeta <- new.env(parent = emptyenv())

# The oldest Python package that fits several priors in the data's units correctly (#115).
PYTHON_VERSION <- "0.11.1"

.onLoad <- function(libname, pkgname) {
  # Declare the Python dependency, so that reticulate installs Python and metabeta by
  # itself the first time they are needed. This has no effect when the user chose an
  # interpreter (RETICULATE_PYTHON, use_python(), ...).
  requirement <- getOption("metabeta.python_requirement", paste0("metabeta>=", PYTHON_VERSION))
  try(reticulate::py_require(requirement, python_version = ">=3.12"), silent = TRUE)
}

#' Set up metabeta's Python environment and networks
#'
#' Not required: [brm()] does all of this the first time it is needed. Call
#' `install_metabeta()` to do it upfront, e.g. before working offline. It
#' installs Python and the `metabeta` Python package (through \pkg{reticulate},
#' into a cached environment), downloads the pretrained networks (about 135 MB
#' per family) and checks that they load.
#'
#' @param families The families whose networks to download.
#' @return `TRUE`, invisibly.
#' @examples
#' \dontrun{
#' install_metabeta()
#' }
#' @export
install_metabeta <- function(families = c("gaussian", "bernoulli", "poisson")) {
  for (family in match.arg(families, several.ok = TRUE)) network(family)
  message("metabeta is ready (Python ", reticulate::py_config()$version, ").")
  invisible(TRUE)
}

# Run `code` with Python warnings switched off (R reports problems itself).
without_python_warnings <- function(code) {
  warnings <- reticulate::import("warnings")
  context <- warnings$catch_warnings()
  context$`__enter__`()
  on.exit(context$`__exit__`(NULL, NULL, NULL))
  warnings$simplefilter("ignore")
  code
}

# The pretrained network for a likelihood, loaded once per session.
network <- function(likelihood) {
  if (is.null(.metabeta[[likelihood]])) {
    message(
      "Loading metabeta's ", likelihood, " network. The first time, this installs Python ",
      "packages and downloads the network (about 135 MB), which takes a few minutes."
    )
    api <- import_api()
    .metabeta[[likelihood]] <- without_python_warnings(api$MetaBeta$from_pretrained(
      likelihood,
      device = getOption("metabeta.device", "cpu"),
      warmup = FALSE,
      verbose = isTRUE(getOption("metabeta.verbose", FALSE))
    ))
  }
  .metabeta[[likelihood]]
}

# Ask uv, with which reticulate installs Python, for the PyTorch build of metabeta.device: PyPI's
# build for Linux brings CUDA (at least 2.8 GB) and the one for Windows does not. A value set by
# the user wins. Python packages that come later in the session need the same build, so the
# variable stays.
set_torch_build <- function(platform = Sys.info()[["sysname"]]) {
  device <- getOption("metabeta.device", "cpu")
  build <- if (startsWith(device, "cuda") && platform %in% c("Linux", "Windows")) {
    "auto"
  } else if (device == "cpu" && platform == "Linux") {
    "cpu"
  }
  if (!is.null(build) && !nzchar(Sys.getenv("UV_TORCH_BACKEND"))) Sys.setenv(UV_TORCH_BACKEND = build)
}

import_api <- function() {
  # reticulate installs the environment on the first import
  if (!reticulate::py_available()) set_torch_build()
  imported <- tryCatch(import_installed("metabeta.models.api"), error = function(e) {
    if (grepl("No module named 'metabeta'|PackageNotFoundError", conditionMessage(e))) {
      stop2(
        "The 'metabeta' Python package is not available to reticulate. Install it into the ",
        "Python environment reticulate uses (see reticulate::py_config()): pip install metabeta"
      )
    }
    if (grepl("WinError 127|DLL load failed", conditionMessage(e))) {
      stop2(
        "torch could not be loaded because this R session already holds a different version ",
        "of a library torch needs. This happens on Windows when R and Python share a conda ",
        "environment. Restart R and call brm() before other numerical code (e.g. solve()), ",
        "or use a Python environment outside of R's conda environment.\n\n", conditionMessage(e)
      )
    }
    stop(e)
  })
  api <- imported$module
  version <- imported$version
  if (utils::compareVersion(version, PYTHON_VERSION) < 0) {
    stop2(
      "The 'metabeta' Python package in ", reticulate::py_config()$python, " is version ",
      version, "; the R interface needs version ", PYTHON_VERSION, " or later: pip install -U metabeta"
    )
  }
  api
}

# A module of the installed metabeta package, with the package's version. Python looks
# for modules in the working directory first, where a folder named 'metabeta' (e.g. a
# clone of its repository) would hide the installed package, so the import leaves the
# working directory out. Later imports of its submodules follow the package's location.
import_installed <- function(module) {
  helper <- reticulate::py_run_string(local = TRUE, convert = FALSE, "
def import_installed(name):
    import importlib, importlib.metadata, importlib.util, os, sys
    here = os.path.normcase(os.path.abspath(os.getcwd()))
    saved = list(sys.path)
    sys.path[:] = [p for p in saved if os.path.normcase(os.path.abspath(p or '.')) != here]
    try:
        # On Linux, R's BLAS sits in the global symbol scope, so torch's batched GEMM
        # (cblas_sgemm_batch) would bind to it, which crashes with OpenBLAS (#100). Loaded
        # with RTLD_DEEPBIND, libtorch_cpu binds its own MKL symbols first.
        spec = importlib.util.find_spec('torch')
        if sys.platform.startswith('linux') and 'torch' not in sys.modules and spec:
            import ctypes
            lib = os.path.join(os.path.dirname(spec.origin), 'lib', 'libtorch_cpu.so')
            ctypes.CDLL(lib, mode=os.RTLD_NOW | os.RTLD_DEEPBIND)
        importlib.import_module(name)
        return importlib.metadata.version('metabeta')
    finally:
        sys.path[:] = saved
")
  version <- reticulate::py_to_r(helper$import_installed(module))
  # now in sys.modules, so this returns the installed module
  list(module = reticulate::import(module), version = version)
}

# metabeta runs IMH_N_CHAINS (metabeta/posthoc/metropolis.py) independent Metropolis-Hastings
# chains and returns their draws chain-major.
IMH_CHAINS <- 4L

LIKELIHOOD_CODES <- c(gaussian = 0L, bernoulli = 1L, poisson = 2L)

# Fit a model with MetaBeta.sample on the data frame, with the priors in the data's units.
#
# Returns Python's output: draws (posterior_draws, one column per global parameter under
# Python's name), groups (group_draws as values, S x (m q), with the group and term of each
# column), method ("imh", "is" or "flow"), burnin, safeguards, evidence (with `evidence = TRUE`),
# report (the dry-run audit of the preprocessing), and result and row, Python's result and the
# fit's place in it. `refine` is "imh", "is" or FALSE (the network's posterior). The option
# `metabeta.sampler` can hold R functions that stand in for Python (`sample`, with these
# arguments), for tests.
python_sample <- function(data, formula, priors, family, n_samples, refine, random_walk, evidence, seed) {
  mock <- getOption("metabeta.sampler")
  if (!is.null(mock)) {
    return(mock$sample(data, formula, priors, family, n_samples, refine, random_walk, evidence, seed))
  }
  api <- network(family)
  without_python_warnings({
    report <- python_report(api, data, formula, family)
    result <- call_sample(api, data, formula, priors, family, n_samples, refine, random_walk, evidence, seed)
  })
  read_fit(api, result, 1L, report)
}

# The fits of one MetaBeta.sample call: `data` is a list of data frames under one `priors`, or one
# data frame under a list of `priors`. Returns a list of python_sample()'s outputs, with NULL for
# a dataset that Python skipped; `mock$sample_many` stands in for it in tests.
python_sample_many <- function(data, formula, priors, family, n_samples, refine, random_walk, evidence, seed) {
  mock <- getOption("metabeta.sampler")
  if (!is.null(mock)) {
    return(mock$sample_many(data, formula, priors, family, n_samples, refine, random_walk, evidence, seed))
  }
  api <- network(family)
  one_dataset <- is.data.frame(data)
  if (one_dataset) priors <- prior_list(priors)
  without_python_warnings({
    result <- call_sample(api, data, formula, priors, family, n_samples, refine, random_walk, evidence, seed)
    if (one_dataset) {
      report <- python_report(api, data, formula, family)
      lapply(seq_along(priors), function(row) read_fit(api, result, row, report))
    } else {
      Map(function(d, r) if (!is.null(r)) read_fit(api, r, 1L, python_report(api, d, formula, family)), data, result)
    }
  })
}

# A list of priors as Python takes it: an empty prior for the defaults, since it refuses None.
prior_list <- function(priors) lapply(priors, function(p) p %||% stats::setNames(list(), character()))

call_sample <- function(api, data, formula, priors, family, n_samples, refine, random_walk, evidence, seed) {
  api$sample(
    data, formula = formula, priors = priors, prior_scale = "original",
    likelihood_family = LIKELIHOOD_CODES[[family]], n_samples = as.integer(n_samples), refine = refine,
    random_walk = random_walk, evidence = evidence, seed = as.integer(seed)
  )
}

python_report <- function(api, data, formula, family) {
  api$prepare_data(data, formula = formula, likelihood_family = LIKELIHOOD_CODES[[family]], dry_run = TRUE)
}

# One fit of Python's result, whose rows are its priors.
read_fit <- function(api, result, row, report) {
  prior_id <- row - 1L
  groups <- reticulate::py_call(reticulate::py_get_attr(api, "group_draws"), result, prior_id = prior_id)
  columns <- groups$columns
  sg <- result$safeguards
  list(
    draws = api$posterior_draws(result, prior_id = prior_id),
    groups = list(
      values = reticulate::py_to_r(groups$to_numpy()),
      group = unlist(reticulate::py_to_r(columns$get_level_values("group")$tolist())),
      term = unlist(reticulate::py_to_r(columns$get_level_values("term")$tolist()))
    ),
    method = if (!is.null(sg$accept_rate)) "imh" else if (!is.null(sg$psis_fallback)) "is" else "flow",
    burnin = reticulate::import("metabeta.posthoc.metropolis")$IMH_BURNIN,
    safeguards = row_values(sg[setdiff(names(sg), "ess")], row),
    evidence = if (!is.null(result$evidence)) row_values(result$evidence, row),
    report = report,
    result = result,
    row = row
  )
}

# MetaBeta.predict (kind "linear", "mean" or "response") or, for kind "loglik", MetaBeta.log_lik of
# a fit's Python result on `data` (NULL: the fitted rows), as a draws x rows matrix of all of
# Python's draws; `mock$predict` and `mock$log_lik` stand in for them in tests. Python's seed comes
# from R's random numbers, so set.seed() makes predictions reproducible.
python_predict <- function(x, data, kind, random) {
  result <- python_result(x)
  row <- x$metabeta$python$row
  seed <- sample.int(.Machine$integer.max, 1)
  mock <- getOption("metabeta.sampler")
  values <- if (!is.null(mock)) {
    if (kind == "loglik") mock$log_lik(result, data, random, seed, row) else mock$predict(result, data, kind, random, seed, row)
  } else {
    api <- network(x$metabeta$model$likelihood)
    without_python_warnings(if (kind == "loglik") {
      api$log_lik(result, data, random = random, prior_id = row - 1L, seed = seed)
    } else {
      api$predict(result, data, kind = kind, random = random, prior_id = row - 1L, seed = seed)
    })
  }
  unname(as.matrix(values))
}

# Python's prior table (MetaBeta.prior_table) of the model, with the priors in the data's units;
# `mock$prior_table` stands in for it in tests.
python_prior_table <- function(data, formula, priors, family) {
  mock <- getOption("metabeta.sampler")
  if (!is.null(mock)) return(mock$prior_table(data, formula, priors, family))
  api <- network(family)
  without_python_warnings(api$prior_table(
    data, formula = formula, priors = priors, prior_scale = "original",
    likelihood_family = LIKELIHOOD_CODES[[family]]
  ))
}

# The prior tables of the model under each prior of a list, in one call of Python.
python_prior_tables <- function(data, formula, priors, family) {
  if (!is.null(getOption("metabeta.sampler"))) {
    return(lapply(priors, function(p) python_prior_table(data, formula, p, family)))
  }
  table <- python_prior_table(data, formula, prior_list(priors), family)
  unname(split(table, table$prior))
}

# The value of `row` in each entry with one value per row (scalars stay as they are).
row_values <- function(x, row) {
  lapply(Filter(Negate(is.null), x), function(v) as.vector(v)[min(row, length(v))])
}

# One warning for all fits of a call that failed a check, with the `value` of each. `outs` is a list
# of python_sample()'s outputs under the names a warning lists them by. A call with one fit gets
# its value in the header, in the format `single`.
warn_failed <- function(outs, failed, value, header, advice, single = " (%s)") {
  bad <- outs[vapply(outs, failed, TRUE)]
  if (!length(bad)) return(invisible())
  if (length(outs) == 1) return(warning2(header, sprintf(single, value(bad[[1]])), advice))
  warning2(header, " for ", length(bad), " of ", length(outs), " fits", advice, listed(names(bad), function(k) value(bad[[k]])))
}

# The lines of a warning that lists the first five of `labels`, each with its `value(k)`.
listed <- function(labels, value) {
  shown <- seq_len(min(length(labels), 5))
  lines <- paste0(labels[shown], ": ", vapply(shown, value, ""))
  if (length(labels) > 5) lines <- c(lines, paste("... and", length(labels) - 5, "more"))
  paste0("\n  ", lines, collapse = "")
}

# One warning listing how Python's preprocessing changed the data (its dry-run audit), since brms
# fits the data as given. `columns` holds the column names of each fit's data.
report_data_changes <- function(outs, columns) {
  outs <- Map(function(out, columns) list(changes = data_changes(out$report, columns)), outs, columns)
  warn_failed(outs, function(out) length(out$changes) > 0, function(out) paste(out$changes, collapse = "; "),
    "metabeta's preprocessing changed the data", single = ", which brms fits as given: %s.",
    advice = if (length(outs) > 1) ", which brms fits as given:")
}

# The changes in Python's audit, which names the columns in lower case.
data_changes <- function(report, columns) {
  name <- function(x) {
    x <- unlist(x)
    collapse_comma(vapply(x, function(v) c(columns[tolower(columns) == tolower(v)], v)[1], ""))
  }
  rows <- function(n, why) if (isTRUE(n > 0)) sprintf("dropped %d rows %s", as.integer(n), why)
  c(
    if (length(report$dropped_heavy_missing)) paste("dropped the mostly missing columns", name(report$dropped_heavy_missing)),
    if (length(report$dropped_near_constant)) paste("dropped the near-constant columns", name(report$dropped_near_constant)),
    if (length(report$dropped_correlated)) paste("dropped the collinear columns", name(report$dropped_correlated)),
    if (length(report$imputed_columns)) paste("imputed missing values in", name(names(report$imputed_columns))),
    if (length(report$winsorized_columns)) paste("winsorized", name(names(report$winsorized_columns)), "at the mean \u00b1 4 SD"),
    if (length(report$count_transformed_columns)) paste("entered the skewed counts", name(report$count_transformed_columns), "as log1p"),
    if (length(report$lumped_categories)) paste("pooled rare levels of", name(names(report$lumped_categories))),
    rows(report$dropped_rare_category_rows, "with rare levels"),
    rows(report$dropped_nonfinite_y_rows, "without a finite response"),
    rows(report$dropped_missing_group_rows, "without a group")
  )
}

# Turn the safeguards Python computed (and whose warnings were silenced) into R warnings, one per
# check for all fits of a call.
report_safeguards <- function(outs, n_samples) {
  flag <- function(name) function(out) isTRUE(out$safeguards[[name]])
  chains_flag <- function(name) function(out) flag(name)(out) && !flag("random_walk_ran")(out)
  number <- function(format, name) function(out) sprintf(format, out$safeguards[[name]])
  suggested <- vapply(outs, function(out) if (chains_flag("accept_flag")(out)) as.numeric(out$safeguards$suggested_n_samples) else 0, 0)
  warn_failed(outs, chains_flag("accept_flag"), number("%.2f", "accept_rate"),
    "The Metropolis-Hastings acceptance rate is low", paste0(
      ": the network's proposal fits this posterior poorly and the draws may be under-dispersed. ",
      sprintf("Consider at least %.0f post-warmup draws ", max(suggested)),
      "(increase 'iter'), or fit the model with brms instead."
    ))
  warn_failed(outs, chains_flag("ess_flag"), number("lowest ESS %.0f", "ess_min"),
    "The Metropolis-Hastings chains repeat few draws", paste0(
      ", so the intervals may be too narrow. Consider more draws (increase 'iter'), ",
      "control = list(random_walk = TRUE), or fitting the model with brms instead."
    ))
  warn_failed(outs, function(out) flag("random_walk_ran")(out) && isTRUE(out$safeguards$ess_min < 10), number("lowest ESS %.0f", "ess_min"),
    "The Metropolis-Hastings chains had very few distinct draws", paste0(
      " before the random-walk moves, which may not have closed the gap; the intervals may still ",
      "be too narrow. Check the results with brms."
    ))
  warn_failed(outs, flag("psis_fallback"), number("%.2f", "psis_k"),
    "The Pareto k of the importance weights is high", paste0(
      ", above 0.7, so metabeta returned the network posterior without correction. Consider ",
      "control = list(random_walk = TRUE), or fit the model with brms instead."
    ))
  warn_failed(outs, flag("map_z_flag"), number("z = %.1f", "map_z"),
    "The posterior mean is far from the analytical point estimates", paste0(
      ". The data may lie outside the range metabeta was trained on; treat the results with ",
      "caution or fit the model with brms instead."
    ))
  warn_failed(outs, flag("prior_flag"), function(out) prior_terms(out$safeguards$prior_outside), single = ": %s",
    "Priors outside the range metabeta's networks were trained on (on the standardized scale)", paste0(
      ". The network extrapolates there, so the ",
      "posterior can be off. Check the results with brms, or choose priors inside that range."
    ))
  warn_failed(outs, flag("size_flag"), function(out) out$safeguards$size_outside, single = ": %s",
    "The data are larger than metabeta's networks were trained on", paste0(
      " (m: groups, n_i: observations per group, n: observations). The network extrapolates ",
      "there, so the posterior can be off. Check the results with brms."
    ))
  if (outs[[1]]$method == "flow" && n_samples < 64) {
    message(
      "Fewer than 64 draws were requested, so the network posterior was returned without ",
      "correction."
    )
  }
}

# The brms prior each hyperparameter of metabeta's priors belongs to.
PRIOR_TERMS <- c(
  nu_ffx = "location of b or Intercept", tau_ffx = "scale of b or Intercept",
  tau_rfx = "scale of sd", tau_eps = "scale of sigma", eta_rfx = "eta of cor"
)

prior_terms <- function(outside) {
  for (key in names(PRIOR_TERMS)) outside <- gsub(key, PRIOR_TERMS[[key]], outside, fixed = TRUE)
  outside
}

# Python's errors on the data or the formula, ending with the brms alternative; the router's
# "outside the checkpoint's limits" error explained.
explain_python_error <- function(e) {
  msg <- conditionMessage(e)
  marker <- "outside the checkpoint's limits: "
  if (!grepl(marker, msg, fixed = TRUE)) {
    # the first line, without Python's exception type and reticulate's hint
    msg <- sub("^[A-Za-z_.]*(Error|Exception): ", "", sub("[\r\n].*$", "", msg))
    stop2(sub("([^.])$", "\\1.", msg), " Use brms::brm() for this model.")
  }
  misfit <- sub("[\r\n].*$", "", sub(paste0(".*", marker), "", msg))
  stop2(
    "The data lie outside the range metabeta's networks were trained on: ", misfit,
    "\n(d: population-level coefficients, q: group-level coefficients, m: groups, ",
    "n_i: observations per group, n: observations). Use brms::brm() for this model."
  )
}
