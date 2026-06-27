from __future__ import annotations

from dataclasses import dataclass
from math import isqrt
from typing import Any, Protocol

import numpy as np


TILE_DIM = 32
CENTER_WEIGHT = np.float32(0.5)
NEIGHBOR_WEIGHT = np.float32(0.125)


@dataclass
class DeviceState:
    d_input: Any
    d_output: Any
    rows: int
    cols: int
    blocks_per_grid: tuple[int, int]
    threads_per_block: tuple[int, int]


class GpuVariant(Protocol):
    name: str

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        """Allocate/copy device data and return launch state."""

    def launch(self, state: DeviceState) -> None:
        """Launch the kernel without copying results back."""

    def download(self, state: DeviceState) -> np.ndarray:
        """Copy the output matrix back to the host."""


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def matrix_side_from_size(size: int) -> int:
    side = isqrt(size)
    if side <= 0 or side * side != size:
        raise ValueError("size must be a positive perfect square")
    return side


def block_rows_from_threads(threads_per_block: int) -> int:
    if threads_per_block <= 0 or threads_per_block % TILE_DIM != 0:
        raise ValueError("threads_per_block must be a positive multiple of 32")
    block_rows = threads_per_block // TILE_DIM
    if block_rows > TILE_DIM:
        raise ValueError("threads_per_block must be <= 1024")
    return block_rows


def make_inputs(size: int, dtype: np.dtype = np.dtype("float32")) -> tuple[np.ndarray]:
    side = matrix_side_from_size(size)
    index = np.arange(size, dtype=np.float32)
    values = ((index * 13.0 + 7.0) % 1024.0) * np.float32(0.001) + np.float32(0.25)
    return (values.astype(dtype, copy=False).reshape(side, side),)


def reference(inputs: tuple[np.ndarray]) -> np.ndarray:
    (values,) = inputs
    output = np.array(values, copy=True)
    if values.shape[0] > 2 and values.shape[1] > 2:
        output[1:-1, 1:-1] = (
            CENTER_WEIGHT * values[1:-1, 1:-1]
            + NEIGHBOR_WEIGHT
            * (
                values[:-2, 1:-1]
                + values[2:, 1:-1]
                + values[1:-1, :-2]
                + values[1:-1, 2:]
            )
        )
    return np.ascontiguousarray(output)
