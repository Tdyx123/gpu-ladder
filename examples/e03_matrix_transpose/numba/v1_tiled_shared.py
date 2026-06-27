from __future__ import annotations

import numpy as np
from numba import cuda, float32

from common import DeviceState, TILE_DIM, block_rows_from_threads, ceil_div


@cuda.jit
def _transpose_tiled_shared(input_matrix, output_matrix, rows, cols):
    tile = cuda.shared.array((32, 33), dtype=float32)
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y

    x = cuda.blockIdx.x * TILE_DIM + tx
    y_base = cuda.blockIdx.y * TILE_DIM
    for y in range(y_base + ty, min(y_base + TILE_DIM, rows), cuda.blockDim.y):
        tile[y - y_base, tx] = input_matrix[y, x] if x < cols else np.float32(0.0)

    cuda.syncthreads()

    x_out = cuda.blockIdx.y * TILE_DIM + tx
    y_out_base = cuda.blockIdx.x * TILE_DIM
    for y_out in range(y_out_base + ty, min(y_out_base + TILE_DIM, cols), cuda.blockDim.y):
        tile_row = tx
        tile_col = y_out - y_out_base
        if x_out < rows:
            output_matrix[y_out, x_out] = tile[tile_row, tile_col]


class Variant:
    name = "gpu_v1_tiled_shared"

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
        _transpose_tiled_shared[state.blocks_per_grid, state.threads_per_block](
            state.d_input,
            state.d_output,
            state.rows,
            state.cols,
        )

    def download(self, state: DeviceState) -> np.ndarray:
        return state.d_output.copy_to_host()
