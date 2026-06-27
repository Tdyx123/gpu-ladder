from __future__ import annotations

import numpy as np
from numba import cuda

from common import DeviceState, ceil_div, validate_threads_per_block


@cuda.jit
def _reset_scalar(output):
    output[0] = np.float32(0.0)


@cuda.jit
def _reduction_atomic(values, output, size):
    start = cuda.grid(1)
    stride = cuda.gridsize(1)
    local_sum = np.float32(0.0)
    for i in range(start, size, stride):
        local_sum += values[i]
    cuda.atomic.add(output, 0, local_sum)


class Variant:
    name = "gpu_v0_atomic"

    def __init__(self, threads_per_block: int, max_blocks: int = 1024) -> None:
        validate_threads_per_block(threads_per_block)
        self.threads_per_block = threads_per_block
        self.max_blocks = max_blocks

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        (values,) = inputs
        blocks = max(1, min(ceil_div(values.size, self.threads_per_block), self.max_blocks))
        d_input = cuda.to_device(values)
        d_output = cuda.device_array(1, dtype=np.float32)
        return DeviceState(
            d_input,
            None,
            d_output,
            values.size,
            blocks,
            self.threads_per_block,
        )

    def launch(self, state: DeviceState) -> None:
        _reset_scalar[1, 1](state.d_output)
        _reduction_atomic[state.blocks_per_grid, state.threads_per_block](
            state.d_input,
            state.d_output,
            state.size,
        )

    def download(self, state: DeviceState) -> np.ndarray:
        return state.d_output.copy_to_host()
