from __future__ import annotations

import numpy as np
from numba import cuda, float32

from common import DeviceState, TILE_DIM, block_rows_from_threads, ceil_div


@cuda.jit
def _stencil_shared_tile(input_matrix, output_matrix, rows, cols):
    tile = cuda.shared.array((34, 34), dtype=float32)
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    tile_origin_col = cuda.blockIdx.x * TILE_DIM
    tile_origin_row = cuda.blockIdx.y * TILE_DIM
    total_threads = cuda.blockDim.x * cuda.blockDim.y
    linear_thread = ty * cuda.blockDim.x + tx

    for linear in range(linear_thread, 34 * 34, total_threads):
        local_row = linear // 34
        local_col = linear - local_row * 34
        global_row = tile_origin_row + local_row - 1
        global_col = tile_origin_col + local_col - 1
        if global_row >= 0 and global_row < rows and global_col >= 0 and global_col < cols:
            tile[local_row, local_col] = input_matrix[global_row, global_col]
        else:
            tile[local_row, local_col] = np.float32(0.0)

    cuda.syncthreads()

    col = tile_origin_col + tx
    for row in range(tile_origin_row + ty, min(tile_origin_row + TILE_DIM, rows), cuda.blockDim.y):
        if col < cols:
            local_row = row - tile_origin_row + 1
            local_col = tx + 1
            if row == 0 or col == 0 or row + 1 == rows or col + 1 == cols:
                output_matrix[row, col] = tile[local_row, local_col]
            else:
                output_matrix[row, col] = (
                    np.float32(0.5) * tile[local_row, local_col]
                    + np.float32(0.125)
                    * (
                        tile[local_row - 1, local_col]
                        + tile[local_row + 1, local_col]
                        + tile[local_row, local_col - 1]
                        + tile[local_row, local_col + 1]
                    )
                )


class Variant:
    name = "gpu_v1_shared_tile"

    def __init__(self, threads_per_block: int) -> None:
        self.block_rows = block_rows_from_threads(threads_per_block)
        self.threads_per_block = (TILE_DIM, self.block_rows)

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        (input_matrix,) = inputs
        d_input = cuda.to_device(input_matrix)
        d_output = cuda.device_array_like(input_matrix)
        rows, cols = input_matrix.shape
        blocks = (ceil_div(cols, TILE_DIM), ceil_div(rows, TILE_DIM))
        return DeviceState(d_input, d_output, rows, cols, blocks, self.threads_per_block)

    def launch(self, state: DeviceState) -> None:
        _stencil_shared_tile[state.blocks_per_grid, state.threads_per_block](
            state.d_input,
            state.d_output,
            state.rows,
            state.cols,
        )

    def download(self, state: DeviceState) -> np.ndarray:
        return state.d_output.copy_to_host()
