# e08 Stream Pipeline

This example computes a float32 SAXPY-style operation:

```text
out[i] = alpha * a[i] + b[i]
```

The workload is intentionally simple so the GPU variants can focus on CUDA
stream behavior rather than arithmetic complexity. Inputs use the same
deterministic pattern as earlier float32 examples, and all backends compare
against the same CPU reference.

## Implementations

- `serial`: CPU baseline with one loop.
- `openmp`: CPU baseline using an OpenMP parallel loop.
- `gpu_v0_single_stream`: one full-array H2D copy, one grid-stride kernel, and
  one full-array D2H copy on the default stream.
- `gpu_v1_stream_pipeline`: fixed 4-stream pipeline over 16 chunks using pinned
  host buffers, per-stream device chunk buffers, async H2D copies, kernels, and
  async D2H copies.

## Run

```bash
cmake --preset release
cmake --build --preset release
/home/dwb/.pyenv/bin/pyenv exec python tools/run_one.py examples/e08_stream_pipeline --config configs/smoke.toml
```
