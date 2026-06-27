from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass
class DeviceState:
    d_input: Any
    d_partials: Any
    d_output: Any
    size: int
    blocks_per_grid: int
    threads_per_block: int


class GpuVariant(Protocol):
    name: str

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        """Allocate/copy device data and return launch state."""

    def launch(self, state: DeviceState) -> None:
        """Launch the kernel without copying results back."""

    def download(self, state: DeviceState) -> np.ndarray:
        """Copy the scalar reduction result back to the host."""


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def validate_threads_per_block(threads_per_block: int) -> None:
    is_power_of_two = threads_per_block > 0 and (
        threads_per_block & (threads_per_block - 1)
    ) == 0
    if not is_power_of_two or threads_per_block > 1024:
        raise ValueError("threads_per_block must be a positive power of two <= 1024")


def make_inputs(size: int, dtype: np.dtype = np.dtype("float32")) -> tuple[np.ndarray]:
    index = np.arange(size, dtype=np.float32)
    values = ((index * 13.0 + 7.0) % 1024.0) * np.float32(0.001) + np.float32(0.25)
    return (values.astype(dtype, copy=False),)


def reference(inputs: tuple[np.ndarray]) -> np.ndarray:
    (values,) = inputs
    return np.array([values.astype(np.float64).sum()], dtype=np.float64)
