from __future__ import annotations

import numpy as np
from numba import cuda

from common import DeviceState, ceil_div, validate_threads_per_block


@cuda.jit
def _copy_kernel(source, destination, size):
    i = cuda.grid(1)
    if i < size:
        destination[i] = source[i]


@cuda.jit
def _hillis_steele_step(source, destination, size, offset):
    i = cuda.grid(1)
    if i < size:
        value = source[i]
        if i >= offset:
            value += source[i - offset]
        destination[i] = value


class Variant:
    name = "gpu_v0_hillis_steele"

    def __init__(self, threads_per_block: int) -> None:
        validate_threads_per_block(threads_per_block)
        self.threads_per_block = threads_per_block

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        (values,) = inputs
        d_input = cuda.to_device(values)
        d_output = cuda.device_array_like(values)
        d_temp = cuda.device_array_like(values)
        blocks = max(1, ceil_div(values.size, self.threads_per_block))
        return DeviceState(
            d_input=d_input,
            d_output=d_output,
            d_work=d_output,
            d_temp=d_temp,
            size=values.size,
            blocks_per_grid=blocks,
            threads_per_block=self.threads_per_block,
        )

    def launch(self, state: DeviceState) -> None:
        _copy_kernel[state.blocks_per_grid, state.threads_per_block](
            state.d_input,
            state.d_output,
            state.size,
        )

        source = state.d_output
        destination = state.d_temp
        offset = 1
        while offset < state.size:
            _hillis_steele_step[state.blocks_per_grid, state.threads_per_block](
                source,
                destination,
                state.size,
                offset,
            )
            source, destination = destination, source
            offset *= 2

        if source is not state.d_output:
            _copy_kernel[state.blocks_per_grid, state.threads_per_block](
                source,
                state.d_output,
                state.size,
            )

    def download(self, state: DeviceState) -> np.ndarray:
        return state.d_output.copy_to_host()
