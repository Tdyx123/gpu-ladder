from __future__ import annotations

import numpy as np
from numba import cuda, int32

from common import DeviceState, ceil_div, validate_threads_per_block
from v0_hillis_steele import _copy_kernel, _hillis_steele_step


@cuda.jit
def _scan_blocks(values, output, block_sums, size, elements_per_block):
    current = cuda.shared.array(2048, dtype=int32)
    next_values = cuda.shared.array(2048, dtype=int32)
    tid = cuda.threadIdx.x
    block_start = cuda.blockIdx.x * elements_per_block
    total = size - block_start
    if total > elements_per_block:
        total = elements_per_block

    first = tid
    second = tid + cuda.blockDim.x
    if first < total:
        current[first] = values[block_start + first]
    else:
        current[first] = 0
    if second < total:
        current[second] = values[block_start + second]
    else:
        current[second] = 0
    cuda.syncthreads()

    offset = 1
    while offset < total:
        if first < total:
            value = current[first]
            if first >= offset:
                value += current[first - offset]
            next_values[first] = value
        if second < total:
            value = current[second]
            if second >= offset:
                value += current[second - offset]
            next_values[second] = value
        cuda.syncthreads()

        if first < total:
            current[first] = next_values[first]
        if second < total:
            current[second] = next_values[second]
        cuda.syncthreads()

        offset *= 2

    if first < total:
        output[block_start + first] = current[first]
    if second < total:
        output[block_start + second] = current[second]
    if tid == 0:
        block_sums[cuda.blockIdx.x] = current[total - 1]


@cuda.jit
def _add_block_offsets(output, scanned_block_sums, size, elements_per_block):
    block_id = cuda.blockIdx.x
    if block_id == 0:
        return

    tid = cuda.threadIdx.x
    block_start = block_id * elements_per_block
    total = size - block_start
    if total > elements_per_block:
        total = elements_per_block
    offset = scanned_block_sums[block_id - 1]

    first = tid
    second = tid + cuda.blockDim.x
    if first < total:
        output[block_start + first] += offset
    if second < total:
        output[block_start + second] += offset


class Variant:
    name = "gpu_v1_block_scan"

    def __init__(self, threads_per_block: int) -> None:
        validate_threads_per_block(threads_per_block)
        self.threads_per_block = threads_per_block
        self.elements_per_block = threads_per_block * 2

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        (values,) = inputs
        blocks = max(1, ceil_div(values.size, self.elements_per_block))
        scan_blocks = max(1, ceil_div(blocks, self.threads_per_block))
        d_input = cuda.to_device(values)
        d_output = cuda.device_array_like(values)
        d_block_sums = cuda.device_array(blocks, dtype=np.int32)
        d_block_offsets = cuda.device_array(blocks, dtype=np.int32)
        d_block_scratch = cuda.device_array(blocks, dtype=np.int32)
        return DeviceState(
            d_input=d_input,
            d_output=d_output,
            d_block_sums=d_block_sums,
            d_block_offsets=d_block_offsets,
            d_block_scratch=d_block_scratch,
            size=values.size,
            blocks_per_grid=blocks,
            threads_per_block=self.threads_per_block,
            elements_per_block=self.elements_per_block,
            d_temp=scan_blocks,
        )

    def launch(self, state: DeviceState) -> None:
        _scan_blocks[state.blocks_per_grid, state.threads_per_block](
            state.d_input,
            state.d_output,
            state.d_block_sums,
            state.size,
            state.elements_per_block,
        )

        scan_blocks = state.d_temp
        _copy_kernel[scan_blocks, state.threads_per_block](
            state.d_block_sums,
            state.d_block_offsets,
            state.blocks_per_grid,
        )

        source = state.d_block_offsets
        destination = state.d_block_scratch
        offset = 1
        while offset < state.blocks_per_grid:
            _hillis_steele_step[scan_blocks, state.threads_per_block](
                source,
                destination,
                state.blocks_per_grid,
                offset,
            )
            source, destination = destination, source
            offset *= 2

        if source is not state.d_block_offsets:
            _copy_kernel[scan_blocks, state.threads_per_block](
                source,
                state.d_block_offsets,
                state.blocks_per_grid,
            )

        _add_block_offsets[state.blocks_per_grid, state.threads_per_block](
            state.d_output,
            state.d_block_offsets,
            state.size,
            state.elements_per_block,
        )

    def download(self, state: DeviceState) -> np.ndarray:
        return state.d_output.copy_to_host()
