# e07 Prefix Sum

This example computes an inclusive prefix sum over an `int32` vector:

```text
out[i] = input[0] + input[1] + ... + input[i]
```

Inputs use the deterministic pattern `((i * 13 + 7) % 4) + 1`, which keeps
values small and makes all backends exactly comparable with zero tolerance.
Sizes that would overflow an `int32` prefix sum are rejected.

## Implementations

- `serial`: CPU baseline with one running sum.
- `openmp`: each thread scans a contiguous chunk, the chunk totals are scanned,
  and per-chunk offsets are added to the local results.
- `gpu_v0_hillis_steele`: global-memory ping-pong Hillis-Steele scan.
- `gpu_v1_block_scan`: shared-memory block scans over `2 * threads_per_block`
  elements, followed by a scan of block sums and a block-offset add.

## Run

```bash
cmake --preset release
cmake --build --preset release
/home/dwb/.pyenv/bin/pyenv exec python tools/run_one.py examples/e07_prefix_sum --config configs/smoke.toml
```
