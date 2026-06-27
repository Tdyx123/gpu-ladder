from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


MAX_INPUT_VALUE = 4
MAX_SAFE_SIZE = int(np.iinfo(np.int32).max // MAX_INPUT_VALUE)


@dataclass
class DeviceState:
    d_input: Any
    d_output: Any
    size: int
    blocks_per_grid: int
    threads_per_block: int
    d_work: Any | None = None
    d_temp: Any | None = None
    d_block_sums: Any | None = None
    d_block_offsets: Any | None = None
    d_block_scratch: Any | None = None
    elements_per_block: int = 1


class GpuVariant(Protocol):
    name: str

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        """Allocate/copy device data and return launch state."""

    def launch(self, state: DeviceState) -> None:
        """Launch the kernel without copying results back."""

    def download(self, state: DeviceState) -> np.ndarray:
        """Copy the prefix sum result back to the host."""


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def validate_size(size: int) -> None:
    if size <= 0:
        raise ValueError("size must be positive")
    if size > MAX_SAFE_SIZE:
        raise ValueError("size is too large for int32 prefix sums")


def validate_threads_per_block(threads_per_block: int) -> None:
    if threads_per_block <= 0 or threads_per_block > 1024:
        raise ValueError("threads_per_block must be positive and <= 1024")


def make_inputs(size: int, dtype: np.dtype = np.dtype("int32")) -> tuple[np.ndarray]:
    validate_size(size)
    index = np.arange(size, dtype=np.int64)
    values = ((index * 13 + 7) % MAX_INPUT_VALUE) + 1
    return (values.astype(dtype, copy=False),)


def reference(inputs: tuple[np.ndarray]) -> np.ndarray:
    (values,) = inputs
    validate_size(values.size)
    return np.cumsum(values, dtype=np.int64).astype(np.int32)
