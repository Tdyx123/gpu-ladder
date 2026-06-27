from __future__ import annotations

import numpy as np
from numba import cuda

from common import ALPHA, DeviceState, ceil_div, validate_inputs, validate_threads_per_block


@cuda.jit
def _saxpy_grid_stride(a, b, output, alpha, size):
    start = cuda.grid(1)
    stride = cuda.gridsize(1)
    for i in range(start, size, stride):
        output[i] = alpha * a[i] + b[i]


class Variant:
    name = "gpu_v0_single_stream"

    def __init__(self, threads_per_block: int, max_blocks: int = 1024) -> None:
        validate_threads_per_block(threads_per_block)
        self.threads_per_block = threads_per_block
        self.max_blocks = max_blocks

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        a, b = validate_inputs(inputs)
        d_a = cuda.to_device(a)
        d_b = cuda.to_device(b)
        d_output = cuda.device_array_like(a)
        blocks = max(1, min(ceil_div(a.size, self.threads_per_block), self.max_blocks))
        return DeviceState(
            size=a.size,
            threads_per_block=self.threads_per_block,
            blocks_per_grid=blocks,
            d_a=d_a,
            d_b=d_b,
            d_output=d_output,
        )

    def launch(self, state: DeviceState) -> None:
        _saxpy_grid_stride[state.blocks_per_grid, state.threads_per_block](
            state.d_a,
            state.d_b,
            state.d_output,
            state.alpha,
            state.size,
        )

    def download(self, state: DeviceState) -> np.ndarray:
        return state.d_output.copy_to_host()
