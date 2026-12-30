Experiments
===========

Experiment scripts are grouped to mirror `metabeta/` package areas:

- `analytical/` - analytical GLMM benchmarks and diagnostics.
- `evaluation/` - posterior quality, LOO, real/oracle, and misspecification
  (likelihood, prior, prior-family) evaluation scripts.
- `posthoc/` - post-hoc correction, local posterior, and warm-start diagnostics.
- `simulation/` - simulator, prior, and PyMC/Bambi equivalence checks.

Shared path and model-loading helpers live in `metabeta/utils/experiments.py`.
Prefer those helpers over computing paths from `__file__` inside individual
scripts.
