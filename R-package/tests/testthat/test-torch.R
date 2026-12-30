# The PyTorch build that R asks uv for, through UV_TORCH_BACKEND, before reticulate installs Python.

build_for <- function(device, platform, given = NULL) {
  old <- Sys.getenv("UV_TORCH_BACKEND", NA)
  old_device <- options(metabeta.device = device)
  on.exit({
    options(old_device)
    if (is.na(old)) Sys.unsetenv("UV_TORCH_BACKEND") else Sys.setenv(UV_TORCH_BACKEND = old)
  })
  if (is.null(given)) Sys.unsetenv("UV_TORCH_BACKEND") else Sys.setenv(UV_TORCH_BACKEND = given)
  set_torch_build(platform)
  Sys.getenv("UV_TORCH_BACKEND", NA)
}

test_that("metabeta.device picks the PyTorch build of the platform", {
  expect_identical(build_for(NULL, "Linux"), "cpu")  # the default
  # Linux: PyPI's build brings CUDA, which the CPU does not need
  expect_identical(build_for("cpu", "Linux"), "cpu")
  expect_identical(build_for("cuda", "Linux"), "auto")
  expect_identical(build_for("cuda:1", "Linux"), "auto")
  # Windows: PyPI's build is the CPU's
  expect_identical(build_for("cpu", "Windows"), NA_character_)
  expect_identical(build_for("cuda", "Windows"), "auto")
  # macOS has one build
  expect_identical(build_for("cpu", "Darwin"), NA_character_)
  expect_identical(build_for("mps", "Darwin"), NA_character_)
})

test_that("a build set by the user wins", {
  expect_identical(build_for("cpu", "Linux", given = "cu128"), "cu128")
  expect_identical(build_for("cuda", "Linux", given = "cpu"), "cpu")
})
