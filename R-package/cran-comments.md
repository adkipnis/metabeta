## Test environments

* **Local:** macOS 26 (aarch64), R 4.6.2.
* **win-builder:** Windows, R-devel (2026-12-16 r91107 ucrt).

## R CMD check results

0 errors | 0 warnings | 1 note

* **New submission:** this is the first release on CRAN.
* **Spelling:** 'pretrained' in DESCRIPTION is the machine-learning term, spelled as intended.

## Python

The package fits models with the 'metabeta' Python package, which 'reticulate' installs on first
use through `py_require()`. The Python package then downloads the pretrained networks (about
135 MB per family) from Hugging Face.

* **Examples:** `brm()`, `bridge_sampler()` and `install_metabeta()` wrap theirs in `\dontrun{}`,
  since each needs Python and these downloads.
* **Tests:** the tests that call Python skip on CRAN, and the rest check the R layer without
  Python.

## License

The package code is Apache 2.0. The pretrained networks are not part of the package: they
download at run time under CC BY-NC-SA 4.0, as SystemRequirements states.
