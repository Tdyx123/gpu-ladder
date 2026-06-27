from __future__ import annotations

import numpy as np
from numba import cuda

from common import DeviceState, TILE_DIM, block_rows_from_threads, ceil_div


@cuda.jit
def _stencil_naive(input_matrix, output_matrix, rows, cols):
    col, row = cuda.grid(2)
    if row < rows and col < cols:
        if row == 0 or col == 0 or row + 1 == rows or col + 1 == cols:
            output_matrix[row, col] = input_matrix[row, col]
        else:
            output_matrix[row, col] = (
                np.float32(0.5) * input_matrix[row, col]
                + np.float32(0.125)
                * (
                    input_matrix[row - 1, col]
                    + input_matrix[row + 1, col]
                    + input_matrix[row, col - 1]
                    + input_matrix[row, col + 1]
                )
            )


class Variant:
    name = "gpu_v0_naive"

    def __init__(self, threads_per_block: int) -> None:
        self.block_rows = block_rows_from_threads(threads_per_block)
        self.threads_per_block = (TILE_DIM, self.block_rows)

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        (input_matrix,) = inputs
        d_input = cuda.to_device(input_matrix)
        d_output = cuda.device_array_like(input_matrix)
        rows, cols = input_matrix.shape
        blocks = (ceil_div(cols, self.threads_per_block[0]), ceil_div(rows, self.threads_per_block[1]))
        return DeviceState(d_input, d_output, rows, cols, blocks, self.threads_per_block)

    def launch(self, state: DeviceState) -> None:
        _stencil_naive[state.blocks_per_grid, state.threads_per_block](
            state.d_input,
            state.d_output,
            state.rows,
            state.cols,
        )

    def download(self, state: DeviceState) -> np.ndarray:
        return state.d_output.copy_to_host()
