from __future__ import annotations

import json

from gpulab.result import dumps_result, make_result, validate_result


def test_make_result_validates_required_schema() -> None:
    result = make_result(
        example="e01_vector_add",
        implementation="serial",
        backend="cpp",
        parameters={"size": 32, "dtype": "float32"},
        correctness={"passed": True, "max_abs_error": 0.0, "max_rel_error": 0.0},
        timing_ms={"end_to_end_samples": [0.1, 0.2]},
        environment={"device": None, "compiler": "g++", "openmp_threads": None},
    )

    validate_result(result)
    loaded = json.loads(dumps_result(result))
    assert loaded["schema_version"] == 1
    assert loaded["parameters"]["size"] == 32


def test_validate_result_rejects_missing_field() -> None:
    result = {
        "schema_version": 1,
        "example": "e01_vector_add",
    }

    try:
        validate_result(result)
    except ValueError as exc:
        assert "missing result fields" in str(exc)
    else:
        raise AssertionError("validate_result should reject incomplete records")
