from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

REQUIRED_TOP_LEVEL = {
    "schema_version",
    "example",
    "implementation",
    "backend",
    "parameters",
    "correctness",
    "timing_ms",
    "environment",
}


def make_result(
    *,
    example: str,
    implementation: str,
    backend: str,
    parameters: dict[str, Any],
    correctness: dict[str, Any],
    timing_ms: dict[str, Any],
    environment: dict[str, Any],
) -> dict[str, Any]:
    result = {
        "schema_version": SCHEMA_VERSION,
        "example": example,
        "implementation": implementation,
        "backend": backend,
        "parameters": parameters,
        "correctness": correctness,
        "timing_ms": timing_ms,
        "environment": environment,
    }
    validate_result(result)
    return result


def validate_result(result: dict[str, Any]) -> None:
    missing = REQUIRED_TOP_LEVEL.difference(result)
    if missing:
        raise ValueError(f"missing result fields: {sorted(missing)}")
    if result["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema version: {result['schema_version']}")
    if not isinstance(result["parameters"], dict):
        raise TypeError("parameters must be an object")
    if not isinstance(result["timing_ms"], dict):
        raise TypeError("timing_ms must be an object")
    correctness = result["correctness"]
    if not isinstance(correctness, dict):
        raise TypeError("correctness must be an object")
    for key in ("passed", "max_abs_error", "max_rel_error"):
        if key not in correctness:
            raise ValueError(f"missing correctness.{key}")


def dumps_result(result: dict[str, Any]) -> str:
    validate_result(result)
    return json.dumps(result, indent=2, sort_keys=False) + "\n"


def write_result(path: str | Path, result: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_result(result), encoding="utf-8")


def load_result(path: str | Path) -> dict[str, Any]:
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_result(result)
    return result
