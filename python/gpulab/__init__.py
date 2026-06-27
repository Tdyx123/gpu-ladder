"""Shared helpers for GPU Ladder examples."""

from gpulab.check import CheckResult, check_close
from gpulab.result import SCHEMA_VERSION, make_result, validate_result

__all__ = [
    "CheckResult",
    "SCHEMA_VERSION",
    "check_close",
    "make_result",
    "validate_result",
]
