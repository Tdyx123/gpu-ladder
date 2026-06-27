# e01 Vector Add

# Problem Definition

Compute `output[i] = a[i] + b[i]` for two `float32` vectors with identical
length. The example is intentionally simple so the benchmark can isolate thread
mapping, launch overhead, and host/device transfer costs.

# CPU Serial Implementation

The serial baseline uses a single loop over all elements. It is the correctness
reference for OpenMP and GPU variants.

# OpenMP Parallel Strategy

The OpenMP implementation keeps the same loop body and parallelizes only the
outer element loop. The executable accepts `--threads` so all thread counts use
the same input and result validation path.

# GPU Parallel Mapping

## V0: Naive

One CUDA thread computes one output element. This is the direct mapping from the
serial loop to the GPU.

## V1: Grid-Stride

Each thread walks the vector with `cuda.gridsize(1)` stride. This allows a fixed
number of blocks to cover larger inputs while preserving coalesced reads and
writes.

## V2: Reuse Device Memory

The variant keeps device buffers on the Python object and copies new host inputs
into existing allocations when shape and dtype match. This separates allocation
overhead from repeated execution.

# Correctness Verification

All implementations compare against the serial CPU result with `atol = 1e-6`
and `rtol = 1e-5` by default.

# Benchmark Config

`case.toml` defines the default workload. `configs/smoke.toml` overrides it for
fast correctness checks.

# Experimental Results

| Implementation | Kernel | End-to-end | Speedup |
|---|---:|---:|---:|
| serial | | | |
| openmp | | | |
| gpu_v0_naive | | | |
| gpu_v1_grid_stride | | | |
| gpu_v2_reuse_device_memory | | | |

# Bottleneck Analysis

Use `tools/compare.py` on raw JSON files to compare CPU time, GPU kernel-only
time, and GPU end-to-end time. For small vectors, launch and transfer overhead
are expected to dominate.

# Conclusion

This example establishes the project protocol: pure algorithm functions,
centralized timing, explicit correctness checks, and JSON results that can be
compared across backends.
