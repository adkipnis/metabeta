# Bridge to the metabeta Python package.
#
# R translates the brms model and hands `MetaBeta.sample()` the data frame, Python's formula and
# the priors in the data's units; Python owns the rest. A fitted model holds R arrays of Python's
# draws and, for the session, Python's result, from which its predictions come; a fit read back by
# readRDS() rebuilds the result by refitting with its seed.

.metabeta <- new.env(parent = emptyenv())

.onLoad <- function(libname, pkgname) {
  # Declare the Python dependency, so that reticulate installs Python and metabeta by
  # itself the first time they are needed. This has no effect when the user chose an
  # interpreter (RETICULATE_PYTHON, use_python(), ...).
  requirement <- getOption("metabeta.python_requirement", "metabeta>=0.10.0")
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

import_api <- function() {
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
  if (utils::compareVersion(version, "0.10.0") < 0) {
    stop2(
      "The 'metabeta' Python package in ", reticulate::py_config()$python, " is version ",
      version, "; the R interface needs version 0.10.0 or later: pip install -U metabeta"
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
# column), method ("imh" or "flow"), burnin, safeguards, evidence (with `evidence = TRUE`) and
# report (the dry-run audit of the preprocessing). The option `metabeta.sampler` can hold R
# functions that stand in for Python (`sample`, with these arguments), for tests.
python_sample <- function(data, formula, priors, family, n_samples, refine, random_walk, evidence, seed) {
  mock <- getOption("metabeta.sampler")
  if (!is.null(mock)) {
    return(mock$sample(data, formula, priors, family, n_samples, refine, random_walk, evidence, seed))
  }
  api <- network(family)
  code <- LIKELIHOOD_CODES[[family]]
  without_python_warnings({
    report <- api$prepare_data(data, formula = formula, likelihood_family = code, dry_run = TRUE)
    result <- api$sample(
      data, formula = formula, priors = priors, prior_scale = "original",
      likelihood_family = code, n_samples = as.integer(n_samples), refine = refine,
      random_walk = random_walk && refine, evidence = evidence, seed = as.integer(seed)
    )
  })
  groups <- reticulate::py_call(reticulate::py_get_attr(api, "group_draws"), result)
  columns <- groups$columns
  sg <- result$safeguards
  list(
    draws = api$posterior_draws(result),
    groups = list(
      values = reticulate::py_to_r(groups$to_numpy()),
      group = unlist(reticulate::py_to_r(columns$get_level_values("group")$tolist())),
      term = unlist(reticulate::py_to_r(columns$get_level_values("term")$tolist()))
    ),
    method = if (!is.null(sg$accept_rate)) "imh" else "flow",
    burnin = reticulate::import("metabeta.posthoc.metropolis")$IMH_BURNIN,
    safeguards = first_values(sg[setdiff(names(sg), "ess")]),
    evidence = if (evidence) first_values(result$evidence),
    report = report,
    result = result
  )
}

# MetaBeta.predict (kind "linear", "mean" or "response") or, for kind "loglik", MetaBeta.log_lik of
# a fit's Python result on `data` (NULL: the fitted rows), as a draws x rows matrix of all of
# Python's draws; `mock$predict` and `mock$log_lik` stand in for them in tests. Python's seed comes
# from R's random numbers, so set.seed() makes predictions reproducible.
python_predict <- function(x, data, kind, random) {
  result <- python_result(x)
  seed <- sample.int(.Machine$integer.max, 1)
  mock <- getOption("metabeta.sampler")
  values <- if (!is.null(mock)) {
    if (kind == "loglik") mock$log_lik(result, data, random, seed) else mock$predict(result, data, kind, random, seed)
  } else {
    api <- network(x$metabeta$model$likelihood)
    without_python_warnings(if (kind == "loglik") {
      api$log_lik(result, data, random = random, seed = seed)
    } else {
      api$predict(result, data, kind = kind, random = random, seed = seed)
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

# The single dataset's value of each per-dataset entry (scalars stay as they are).
first_values <- function(x) {
  lapply(Filter(Negate(is.null), x), function(v) if (is.character(v)) v else as.vector(v)[1])
}

# One warning listing how Python's preprocessing changed the data (its dry-run audit, which
# names the columns in lower case), since brms fits the data as given.
report_data_changes <- function(report, columns) {
  name <- function(x) {
    x <- unlist(x)
    collapse_comma(vapply(x, function(v) c(columns[tolower(columns) == tolower(v)], v)[1], ""))
  }
  rows <- function(n, why) if (isTRUE(n > 0)) sprintf("dropped %d rows %s", as.integer(n), why)
  changes <- c(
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
  if (length(changes)) {
    warning2("metabeta's preprocessing changed the data, which brms fits as given: ", paste(changes, collapse = "; "), ".")
  }
}

# Turn the safeguards Python computed (and whose warnings were silenced) into R warnings.
report_safeguards <- function(out, n_samples) {
  sg <- out$safeguards
  moved <- isTRUE(sg$random_walk_ran)
  if (out$method == "imh" && isTRUE(sg$accept_flag) && !moved) {
    warning2(
      sprintf("The Metropolis-Hastings acceptance rate is low (%.2f): ", sg$accept_rate),
      "the network's proposal fits this posterior poorly and the draws may be under-dispersed. ",
      sprintf("Consider at least %d post-warmup draws ", as.integer(sg$suggested_n_samples)),
      "(increase 'iter'), or fit the model with brms instead."
    )
  }
  if (out$method == "imh" && isTRUE(sg$ess_flag) && !moved) {
    warning2(
      sprintf("The Metropolis-Hastings chains repeat few draws (lowest ESS %.0f), ", sg$ess_min),
      "so the intervals may be too narrow. Consider more draws (increase 'iter'), ",
      "control = list(random_walk = TRUE), or fitting the model with brms instead."
    )
  }
  if (moved && isTRUE(sg$ess_min < 10)) {
    warning2(
      sprintf("The Metropolis-Hastings chains had very few distinct draws (lowest ESS %.0f) ", sg$ess_min),
      "before the random-walk moves, which may not have closed the gap; the intervals may still ",
      "be too narrow. Check the results with brms."
    )
  }
  if (isTRUE(sg$map_z_flag)) {
    warning2(
      sprintf("The posterior mean is far from the analytical point estimates (z = %.1f). ", sg$map_z),
      "The data may lie outside the range metabeta was trained on; treat the results with ",
      "caution or fit the model with brms instead."
    )
  }
  if (isTRUE(sg$prior_flag)) {
    warning2(
      "Priors outside the range metabeta's networks were trained on (on the standardized ",
      "scale): ", prior_terms(sg$prior_outside), ". The network extrapolates there, so the ",
      "posterior can be off. Check the results with brms, or choose priors inside that range."
    )
  }
  if (isTRUE(sg$size_flag)) {
    warning2(
      "The data are larger than metabeta's networks were trained on: ", sg$size_outside,
      " (m: groups, n_i: observations per group, n: observations). The network extrapolates ",
      "there, so the posterior can be off. Check the results with brms."
    )
  }
  if (out$method == "flow" && n_samples < 64) {
    message(
      "Fewer than 64 draws were requested, so the network posterior was returned without ",
      "Metropolis-Hastings refinement."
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
