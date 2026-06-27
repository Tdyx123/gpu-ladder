from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass
class DeviceState:
    d_a: Any
    d_b: Any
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
        """Copy the output array back to the host."""


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def make_inputs(size: int, dtype: np.dtype = np.dtype("float32")) -> tuple[np.ndarray, np.ndarray]:
    index = np.arange(size, dtype=np.float32)
    a = ((index * 13.0 + 7.0) % 1024.0) * np.float32(0.001) + np.float32(0.25)
    b = ((index * 13.0 + 7.0) % 1024.0) * np.float32(-0.0007) + np.float32(0.75)
    return a.astype(dtype, copy=False), b.astype(dtype, copy=False)


def reference(inputs: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    a, b = inputs
    return a + b
