from __future__ import annotations

from tools.compare import summarize


def _record(implementation: str, timing_ms: dict[str, object]) -> dict[str, object]:
    backend = "numba-cuda" if implementation.startswith("gpu_") else "cpp"
    return {
        "schema_version": 1,
        "example": "e01_vector_add",
        "implementation": implementation,
        "backend": backend,
        "parameters": {"size": 32, "dtype": "float32"},
        "correctness": {"passed": True, "max_abs_error": 0.0, "max_rel_error": 0.0},
        "timing_ms": timing_ms,
        "environment": {},
    }


def test_summarize_computes_cpu_and_gpu_speedups() -> None:
    rows = summarize(
        [
            _record("serial", {"end_to_end_samples": [10.0, 12.0, 14.0]}),
            _record("openmp", {"end_to_end_samples": [5.0, 6.0, 7.0]}),
            _record(
                "gpu_v0_naive",
                {"kernel_samples": [1.0, 2.0, 3.0], "end_to_end_samples": [4.0, 5.0, 6.0]},
            ),
        ]
    )

    openmp = next(row for row in rows if row["implementation"] == "openmp")
    gpu = next(row for row in rows if row["implementation"] == "gpu_v0_naive")
    assert openmp["end_to_end_speedup"] == 2.0
    assert gpu["end_to_end_speedup"] == 12.0 / 5.0
    assert gpu["kernel_speedup"] == 12.0 / 2.0
