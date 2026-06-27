from __future__ import annotations

from statistics import median
from time import perf_counter
from typing import Callable, Iterable


def time_repeated(
    func: Callable[[], object],
    *,
    warmup: int,
    repeat: int,
) -> list[float]:
    for _ in range(warmup):
        func()

    samples: list[float] = []
    for _ in range(repeat):
        start = perf_counter()
        func()
        stop = perf_counter()
        samples.append((stop - start) * 1000.0)
    return samples


def median_ms(samples: Iterable[float]) -> float:
    values = list(samples)
    return float(median(values)) if values else 0.0


def percentile_ms(samples: Iterable[float], percentile: float) -> float:
    values = sorted(samples)
    if not values:
        return 0.0
    if percentile <= 0:
        return float(values[0])
    if percentile >= 100:
        return float(values[-1])
    rank = (len(values) - 1) * (percentile / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(values) - 1)
    weight = rank - lower
    return float(values[lower] * (1.0 - weight) + values[upper] * weight)
