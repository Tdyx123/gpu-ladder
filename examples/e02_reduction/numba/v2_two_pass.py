from __future__ import annotations

import numpy as np
from numba import cuda, float32

from common import DeviceState, ceil_div, validate_threads_per_block
from v1_block_partials import _reduce_blocks


@cuda.jit
def _reduce_partials_to_scalar(partials, output, partial_count):
    shared = cuda.shared.array(1024, dtype=float32)
    tid = cuda.threadIdx.x
    local_sum = np.float32(0.0)

    for i in range(tid, partial_count, cuda.blockDim.x):
        local_sum += partials[i]

    shared[tid] = local_sum
    cuda.syncthreads()

    offset = cuda.blockDim.x // 2
    while offset > 0:
        if tid < offset:
            shared[tid] += shared[tid + offset]
        cuda.syncthreads()
        offset //= 2

    if tid == 0:
        output[0] = shared[0]


class Variant:
    name = "gpu_v2_two_pass"

    def __init__(self, threads_per_block: int, max_blocks: int = 1024) -> None:
        validate_threads_per_block(threads_per_block)
        self.threads_per_block = threads_per_block
        self.max_blocks = max_blocks

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        (values,) = inputs
        blocks = max(1, min(ceil_div(values.size, self.threads_per_block), self.max_blocks))
        d_input = cuda.to_device(values)
        d_partials = cuda.device_array(blocks, dtype=np.float32)
        d_output = cuda.device_array(1, dtype=np.float32)
        return DeviceState(
            d_input,
            d_partials,
            d_output,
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
        _reduce_partials_to_scalar[1, state.threads_per_block](
            state.d_partials,
            state.d_output,
            state.blocks_per_grid,
        )

    def download(self, state: DeviceState) -> np.ndarray:
        return state.d_output.copy_to_host()
