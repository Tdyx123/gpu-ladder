# Repository Instructions

## Python Environment

- This project uses `pyenv`; run project commands from the repository root so
  `pyenv` picks up `.python-version`.
- The current configured Python environment is
  `miniconda3-3.12-25.11.1-1`.
- Do not switch to system Python or another environment manager unless the user
  explicitly asks for that change.

## Project Shape

- Organize work by example under `examples/eXX_name/`; keep each example's C++,
  Numba-CUDA, config, tests, and README together.
- Reuse shared infrastructure horizontally:
  - `cpp/` for C++ benchmark, input, check, CLI, and result helpers.
  - `python/gpulab/` for Python benchmark, CUDA timing, checks, result schema,
    and system info.
  - `tools/` for suite runners, comparison, reports, and environment capture.
- Do not split future work into broad `all-cpp` or `all-gpu` directories.

## Implementation Rules

- C++ algorithm files should only compute results. Keep data generation,
  logging, timing, correctness checks, and file I/O in `main.cpp` or shared
  helpers.
- Numba-CUDA variants should expose the `setup`, `launch`, and `download`
  pattern so transfer, kernel-only, and end-to-end timing stay comparable.
- All implementations should emit schema version 1 JSON with `parameters`,
  `correctness`, `timing_ms`, and `environment`.
- Speedups should be computed by `tools/compare.py`, not inside individual
  implementations.

## Verification Commands

- C++ smoke:
  `cmake --preset release`
  `cmake --build --preset release`
  `ctest --preset release`
- Python tests:
  `/home/dwb/.pyenv/bin/pyenv exec python -m pytest`
- CUDA tests require real GPU access and may need sandbox escalation:
  `/home/dwb/.pyenv/bin/pyenv exec python -m pytest -m cuda`
- Run the implemented e01 smoke suite:
  `/home/dwb/.pyenv/bin/pyenv exec python tools/run_one.py examples/e01_vector_add --config configs/smoke.toml`

## Results

- Raw benchmark JSON belongs under `results/raw/`.
- Generated Markdown reports belong under `results/reports/`.
- Keep generated build, cache, and benchmark output out of source changes unless
  the user explicitly asks to inspect or commit them.
