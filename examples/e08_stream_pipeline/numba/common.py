from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


ALPHA = np.float32(1.5)
DEFAULT_STREAM_COUNT = 4
DEFAULT_CHUNKS_PER_STREAM = 4


@dataclass(frozen=True)
class Chunk:
    offset: int
    size: int
    stream_index: int

    @property
    def end(self) -> int:
        return self.offset + self.size


@dataclass
class DeviceState:
    size: int
    threads_per_block: int
    blocks_per_grid: int
    d_a: Any | None = None
    d_b: Any | None = None
    d_output: Any | None = None
    h_a: Any | None = None
    h_b: Any | None = None
    h_output: Any | None = None
    streams: list[Any] | None = None
    d_a_chunks: list[Any] | None = None
    d_b_chunks: list[Any] | None = None
    d_output_chunks: list[Any] | None = None
    chunks: list[Chunk] | None = None
    stream_count: int = 1
    chunks_per_stream: int = 1
    chunk_capacity: int = 0
    alpha: np.float32 = ALPHA


class GpuVariant(Protocol):
    name: str

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        """Allocate/copy device data and return launch state."""

    def launch(self, state: DeviceState) -> None:
        """Launch the GPU work without returning a host result."""

    def download(self, state: DeviceState) -> np.ndarray:
        """Copy or finalize the output array on the host."""


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def validate_size(size: int) -> None:
    if size <= 0:
        raise ValueError("size must be positive")


def validate_threads_per_block(threads_per_block: int) -> None:
    if threads_per_block <= 0 or threads_per_block > 1024:
        raise ValueError("threads_per_block must be positive and <= 1024")


def validate_stream_config(stream_count: int, chunks_per_stream: int) -> None:
    if stream_count <= 0:
        raise ValueError("stream_count must be positive")
    if chunks_per_stream <= 0:
        raise ValueError("chunks_per_stream must be positive")


def validate_inputs(inputs: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    if len(inputs) != 2:
        raise ValueError("expected two input arrays")
    a, b = inputs
    validate_size(a.size)
    if a.shape != b.shape:
        raise ValueError("input arrays must have the same shape")
    if a.dtype != b.dtype:
        raise ValueError("input arrays must have the same dtype")
    return a, b


def make_inputs(size: int, dtype: np.dtype = np.dtype("float32")) -> tuple[np.ndarray, np.ndarray]:
    validate_size(size)
    index = np.arange(size, dtype=np.float32)
    pattern = (index * np.float32(13.0) + np.float32(7.0)) % np.float32(1024.0)
    a = pattern * np.float32(0.001) + np.float32(0.25)
    b = pattern * np.float32(-0.0007) + np.float32(0.75)
    return a.astype(dtype, copy=False), b.astype(dtype, copy=False)


def reference(inputs: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    a, b = validate_inputs(inputs)
    return (ALPHA * a + b).astype(a.dtype, copy=False)


def plan_chunks(
    size: int,
    stream_count: int = DEFAULT_STREAM_COUNT,
    chunks_per_stream: int = DEFAULT_CHUNKS_PER_STREAM,
) -> list[Chunk]:
    validate_size(size)
    validate_stream_config(stream_count, chunks_per_stream)

    chunk_count = min(size, stream_count * chunks_per_stream)
    base_size = size // chunk_count
    extra = size % chunk_count
    chunks: list[Chunk] = []
    offset = 0
    for index in range(chunk_count):
        chunk_size = base_size + (1 if index < extra else 0)
        chunks.append(Chunk(offset, chunk_size, index % stream_count))
        offset += chunk_size
    return chunks
