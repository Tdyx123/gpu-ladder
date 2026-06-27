from __future__ import annotations

import numpy as np
from numba import cuda

from common import (
    DEFAULT_CHUNKS_PER_STREAM,
    DEFAULT_STREAM_COUNT,
    DeviceState,
    ceil_div,
    plan_chunks,
    validate_inputs,
    validate_threads_per_block,
)
from v0_single_stream import _saxpy_grid_stride


class Variant:
    name = "gpu_v1_stream_pipeline"
    pipeline_timing = True

    def __init__(
        self,
        threads_per_block: int,
        stream_count: int = DEFAULT_STREAM_COUNT,
        chunks_per_stream: int = DEFAULT_CHUNKS_PER_STREAM,
        max_blocks: int = 1024,
    ) -> None:
        validate_threads_per_block(threads_per_block)
        self.threads_per_block = threads_per_block
        self.stream_count = stream_count
        self.chunks_per_stream = chunks_per_stream
        self.max_blocks = max_blocks

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        a, b = validate_inputs(inputs)
        a = np.ascontiguousarray(a)
        b = np.ascontiguousarray(b)
        chunks = plan_chunks(a.size, self.stream_count, self.chunks_per_stream)
        chunk_capacity = max(chunk.size for chunk in chunks)

        h_a = cuda.pinned_array(a.shape, dtype=a.dtype)
        h_b = cuda.pinned_array(b.shape, dtype=b.dtype)
        h_output = cuda.pinned_array(a.shape, dtype=a.dtype)
        np.copyto(h_a, a)
        np.copyto(h_b, b)

        streams = [cuda.stream() for _ in range(self.stream_count)]
        d_a_chunks = [cuda.device_array(chunk_capacity, dtype=a.dtype) for _ in streams]
        d_b_chunks = [cuda.device_array(chunk_capacity, dtype=b.dtype) for _ in streams]
        d_output_chunks = [cuda.device_array(chunk_capacity, dtype=a.dtype) for _ in streams]
        blocks = max(1, min(ceil_div(chunk_capacity, self.threads_per_block), self.max_blocks))

        return DeviceState(
            size=a.size,
            threads_per_block=self.threads_per_block,
            blocks_per_grid=blocks,
            h_a=h_a,
            h_b=h_b,
            h_output=h_output,
            streams=streams,
            d_a_chunks=d_a_chunks,
            d_b_chunks=d_b_chunks,
            d_output_chunks=d_output_chunks,
            chunks=chunks,
            stream_count=self.stream_count,
            chunks_per_stream=self.chunks_per_stream,
            chunk_capacity=chunk_capacity,
        )

    def launch(self, state: DeviceState) -> None:
        assert state.chunks is not None
        assert state.streams is not None
        assert state.d_a_chunks is not None
        assert state.d_b_chunks is not None
        assert state.d_output_chunks is not None
        assert state.h_a is not None
        assert state.h_b is not None
        assert state.h_output is not None

        for chunk in state.chunks:
            stream = state.streams[chunk.stream_index]
            d_a = state.d_a_chunks[chunk.stream_index]
            d_b = state.d_b_chunks[chunk.stream_index]
            d_output = state.d_output_chunks[chunk.stream_index]
            host_slice = slice(chunk.offset, chunk.end)
            device_slice = slice(0, chunk.size)
            d_a[device_slice].copy_to_device(state.h_a[host_slice], stream=stream)
            d_b[device_slice].copy_to_device(state.h_b[host_slice], stream=stream)
            blocks = max(1, min(ceil_div(chunk.size, state.threads_per_block), self.max_blocks))
            _saxpy_grid_stride[blocks, state.threads_per_block, stream](
                d_a,
                d_b,
                d_output,
                state.alpha,
                chunk.size,
            )
            d_output[device_slice].copy_to_host(state.h_output[host_slice], stream=stream)

    def download(self, state: DeviceState) -> np.ndarray:
        assert state.streams is not None
        assert state.h_output is not None
        for stream in state.streams:
            stream.synchronize()
        return np.asarray(state.h_output).copy()
