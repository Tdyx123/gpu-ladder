from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    max_abs_error: float
    max_rel_error: float

    def to_dict(self) -> dict[str, bool | float]:
        return asdict(self)


def check_close(
    expected: np.ndarray,
    actual: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> CheckResult:
    if expected.shape != actual.shape:
        return CheckResult(False, float("inf"), float("inf"))

    expected64 = expected.astype(np.float64, copy=False)
    actual64 = actual.astype(np.float64, copy=False)
    abs_error = np.abs(expected64 - actual64)
    rel_error = abs_error / np.maximum(np.abs(expected64), 1.0e-30)
    max_abs_error = float(abs_error.max(initial=0.0))
    max_rel_error = float(rel_error.max(initial=0.0))
    passed = bool(np.all(abs_error <= atol + rtol * np.abs(expected64)))
    return CheckResult(passed, max_abs_error, max_rel_error)
