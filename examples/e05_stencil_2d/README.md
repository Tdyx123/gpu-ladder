# e05 2D Stencil

This example applies one 5-point stencil step to a square float32 matrix stored
in row-major order. The shared benchmark interface is unchanged: `--size` is the
total element count, so the matrix side is `sqrt(size)`. Non-square total sizes
are rejected.

The stencil keeps boundary values unchanged and updates interior cells with:

```text
out[y, x] = 0.5 * center + 0.125 * (north + south + west + east)
```

## Implementations

- `serial`: CPU baseline with nested row/column loops.
- `openmp`: CPU loop parallelized across rows.
- `gpu_v0_naive`: one CUDA thread computes one output element from global
  memory.
- `gpu_v1_shared_tile`: each block covers a 32x32 output tile and cooperatively
  loads a 34x34 shared-memory tile including halo cells.

## Run

```bash
cmake --preset release
cmake --build --preset release
/home/dwb/.pyenv/bin/pyenv exec python tools/run_one.py examples/e05_stencil_2d --config configs/smoke.toml
```
