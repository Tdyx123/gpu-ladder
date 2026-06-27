from __future__ import annotations

import numpy as np
from numba import cuda

from common import DeviceState, ceil_div


@cuda.jit
def _vector_add_grid_stride(a, b, output, size):
    start = cuda.grid(1)
    stride = cuda.gridsize(1)
    for i in range(start, size, stride):
        output[i] = a[i] + b[i]


class Variant:
    name = "gpu_v1_grid_stride"

    def __init__(self, threads_per_block: int, max_blocks: int = 1024) -> None:
        self.threads_per_block = threads_per_block
        self.max_blocks = max_blocks

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        a, b = inputs
        d_a = cuda.to_device(a)
        d_b = cuda.to_device(b)
        d_output = cuda.device_array_like(a)
        blocks = max(1, min(ceil_div(a.size, self.threads_per_block), self.max_blocks))
        return DeviceState(d_a, d_b, d_output, a.size, blocks, self.threads_per_block)

    def launch(self, state: DeviceState) -> None:
        _vector_add_grid_stride[state.blocks_per_grid, state.threads_per_block](
            state.d_a,
            state.d_b,
            state.d_output,
            state.size,
        )

    def download(self, state: DeviceState) -> np.ndarray:
        return state.d_output.copy_to_host()
