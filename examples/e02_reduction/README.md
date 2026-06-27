# e02 Reduction

# Problem Definition

Compute the sum of one `float32` vector and return a single scalar. This example
introduces parallel reduction, where many input elements must be combined into
one result instead of mapping one thread to one output element.

# CPU Serial Implementation

The serial baseline performs a single `float32` accumulation loop. Correctness is
checked against a double-precision host reference because reduction order changes
the final rounded result.

# OpenMP Parallel Strategy

The OpenMP implementation uses a `reduction(+:sum)` clause over the element loop.
The executable accepts `--threads` so thread counts can be compared with the same
input and validation path.

# GPU Parallel Mapping

## V0: Atomic

Each CUDA thread computes a grid-stride local sum and atomically adds it into one
device scalar. This version is simple and exposes atomic contention.

## V1: Block Partials

Each block reduces its grid-stride work in shared memory and writes one partial
sum. The host downloads the partials and finishes the final sum in `float64`.

## V2: Two-Pass

The first pass writes block partials and the second GPU kernel reduces those
partials into one device scalar. This keeps the reduction end-to-end on the GPU.

# Correctness Verification

All implementations compare against a double-precision reference with
`atol = 1e-2` and `rtol = 1e-4` by default. The looser tolerance accounts for
different valid `float32` reduction orders.

# Benchmark Config

`case.toml` defines the default workload. `configs/smoke.toml` overrides it for
fast correctness checks.

# Experimental Results

| Implementation | Kernel | End-to-end | Speedup |
|---|---:|---:|---:|
| serial | | | |
| openmp | | | |
| gpu_v0_atomic | | | |
| gpu_v1_block_partials | | | |
| gpu_v2_two_pass | | | |

# Bottleneck Analysis

Use `tools/compare.py` on raw JSON files to compare CPU time, GPU kernel-only
time, and GPU end-to-end time. For reduction, compare atomic contention against
shared-memory block reduction and the cost of finishing partials on host versus
a second GPU pass.

# Conclusion

This example moves from elementwise parallelism to many-to-one parallelism while
keeping the same benchmark protocol as `e01_vector_add`.
