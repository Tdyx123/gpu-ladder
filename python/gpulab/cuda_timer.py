from __future__ import annotations

from typing import Callable


def _cuda():
    from numba import cuda

    return cuda


def synchronize() -> None:
    _cuda().synchronize()


def time_cuda_event_ms(func: Callable[[], object]) -> float:
    cuda = _cuda()
    start = cuda.event(timing=True)
    stop = cuda.event(timing=True)
    cuda.synchronize()
    start.record()
    func()
    stop.record()
    stop.synchronize()
    return float(cuda.event_elapsed_time(start, stop))
