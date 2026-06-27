from __future__ import annotations

import numpy as np
from numba import cuda

from common import DeviceState, TILE_DIM, ceil_div


@cuda.jit
def _transpose_naive(input_matrix, output_matrix, rows, cols):
    col, row = cuda.grid(2)
    if row < rows and col < cols:
        output_matrix[col, row] = input_matrix[row, col]


class Variant:
    name = "gpu_v0_naive"

    def __init__(self, threads_per_block: int) -> None:
        if threads_per_block <= 0:
            raise ValueError("threads_per_block must be positive")
        block_y = max(1, min(threads_per_block // TILE_DIM, TILE_DIM))
        self.threads_per_block = (TILE_DIM, block_y)

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        (input_matrix,) = inputs
        d_input = cuda.to_device(input_matrix)
        d_output = cuda.device_array_like(input_matrix)
        rows, cols = input_matrix.shape
        blocks = (ceil_div(cols, self.threads_per_block[0]), ceil_div(rows, self.threads_per_block[1]))
        return DeviceState(d_input, d_output, rows, cols, blocks, self.threads_per_block)

    def launch(self, state: DeviceState) -> None:
        _transpose_naive[state.blocks_per_grid, state.threads_per_block](
            state.d_input,
            state.d_output,
            state.rows,
            state.cols,
        )

    def download(self, state: DeviceState) -> np.ndarray:
        return state.d_output.copy_to_host()
