# Methodology

GPU Ladder keeps one algorithm per example directory. C++ serial, OpenMP,
Numba-CUDA variants, tests, config, notes, and result artifacts stay together so
the learning path remains readable.

Common infrastructure lives in `cpp/`, `python/gpulab/`, and `tools/`. Example
code should not own timing policy, JSON schema, or environment collection.
