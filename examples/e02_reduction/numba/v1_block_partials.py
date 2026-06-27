from __future__ import annotations

import numpy as np
from numba import cuda, float32

from common import DeviceState, ceil_div, validate_threads_per_block


@cuda.jit
def _reduce_blocks(values, partials, size):
    shared = cuda.shared.array(1024, dtype=float32)
    tid = cuda.threadIdx.x
    start = cuda.blockIdx.x * cuda.blockDim.x + tid
    stride = cuda.blockDim.x * cuda.gridDim.x
    local_sum = np.float32(0.0)

    for i in range(start, size, stride):
        local_sum += values[i]

    shared[tid] = local_sum
    cuda.syncthreads()

    offset = cuda.blockDim.x // 2
    while offset > 0:
        if tid < offset:
            shared[tid] += shared[tid + offset]
        cuda.syncthreads()
        offset //= 2

    if tid == 0:
        partials[cuda.blockIdx.x] = shared[0]


class Variant:
    name = "gpu_v1_block_partials"

    def __init__(self, threads_per_block: int, max_blocks: int = 1024) -> None:
        validate_threads_per_block(threads_per_block)
        self.threads_per_block = threads_per_block
        self.max_blocks = max_blocks

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        (values,) = inputs
        blocks = max(1, min(ceil_div(values.size, self.threads_per_block), self.max_blocks))
        d_input = cuda.to_device(values)
        d_partials = cuda.device_array(blocks, dtype=np.float32)
        return DeviceState(
            d_input,
            d_partials,
            None,
            values.size,
            blocks,
            self.threads_per_block,
        )

    def launch(self, state: DeviceState) -> None:
        _reduce_blocks[state.blocks_per_grid, state.threads_per_block](
            state.d_input,
            state.d_partials,
            state.size,
        )

    def download(self, state: DeviceState) -> np.ndarray:
        partials = state.d_partials.copy_to_host()
        return np.array([partials.astype(np.float64).sum()], dtype=np.float64)
