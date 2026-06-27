# GPU Ladder

GPU Ladder is a small lab for learning GPU acceleration one example at a
time. Each example keeps its CPU, OpenMP, Numba-CUDA implementations,
configuration, tests, and notes together, while common benchmark and result
helpers are reused across examples.

The implemented examples are `e01_vector_add`, `e02_reduction`,
`e03_matrix_transpose`, `e05_stencil_2d`, `e07_prefix_sum`, and
`e08_stream_pipeline`.

## Layout

```text
configs/                  Shared benchmark profiles
cpp/                      Shared C++ helpers
python/gpulab/            Shared Python helpers
examples/e01_vector_add/  Elementwise vector addition
examples/e02_reduction/   Float32 sum reduction
examples/e03_matrix_transpose/  Square matrix transpose
examples/e05_stencil_2d/  Single-step 2D 5-point stencil
examples/e07_prefix_sum/  Inclusive int32 prefix sum
examples/e08_stream_pipeline/  Chunked CUDA stream pipeline
tools/                    Suite runners, comparison, and reports
tests/                    Project-level tests
results/                  Raw JSON and generated reports
docs/                     Methodology notes
```

## Build C++

Run commands from the repository root so `pyenv` can use `.python-version`.

```bash
cmake --preset release
cmake --build --preset release
ctest --preset release
```

## Test Python

```bash
/home/dwb/.pyenv/bin/pyenv exec python -m pytest
```

CUDA tests require a working NVIDIA driver, compatible Python dependencies, and
real GPU access:

```bash
/home/dwb/.pyenv/bin/pyenv exec python -m pytest -m cuda
```

## Run The Smoke Suite

```bash
/home/dwb/.pyenv/bin/pyenv exec python tools/run_suite.py --config configs/smoke.toml
```

Run one example directly by passing its directory:

```bash
/home/dwb/.pyenv/bin/pyenv exec python tools/run_one.py examples/e02_reduction --config configs/smoke.toml
```
