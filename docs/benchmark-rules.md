# Benchmark Rules

1. Build C++ examples in Release mode.
2. Keep input generation, allocation, and correctness checks outside
   kernel-only timing.
3. Record raw timing samples; reports use medians.
4. For Numba-CUDA, record the first JIT warm-up separately as `compile`.
5. Report both GPU kernel-only and end-to-end timings.
6. Use the same dtype, seed pattern, shape, and tolerance across backends.
7. Treat CUDA simulator results as correctness-only, never performance data.
