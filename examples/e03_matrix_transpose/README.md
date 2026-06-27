# e03 Matrix Transpose

This example transposes a square float32 matrix stored in row-major order. The
benchmark keeps the shared suite interface: `--size` is the total element count,
so the matrix side is `sqrt(size)`. Non-square total sizes are rejected.

## Implementations

- `serial`: CPU baseline with a nested row/column loop.
- `openmp`: CPU loop parallelized across input rows.
- `gpu_v0_naive`: one CUDA thread writes one transposed element through global
  memory.
- `gpu_v1_tiled_shared`: loads 32x32 tiles into padded shared memory before
  writing the transposed tile, improving memory coalescing and avoiding shared
  memory bank conflicts.

## Run

```bash
cmake --preset release
cmake --build --preset release
/home/dwb/.pyenv/bin/pyenv exec python tools/run_one.py examples/e03_matrix_transpose --config configs/smoke.toml
```
