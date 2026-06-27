from __future__ import annotations

import numpy as np
from numba import cuda

from common import DeviceState, ceil_div
from v1_grid_stride import _vector_add_grid_stride


class Variant:
    name = "gpu_v2_reuse_device_memory"

    def __init__(self, threads_per_block: int, max_blocks: int = 1024) -> None:
        self.threads_per_block = threads_per_block
        self.max_blocks = max_blocks
        self._state: DeviceState | None = None
        self._shape_dtype: tuple[tuple[int, ...], np.dtype] | None = None

    def setup(self, inputs: tuple[np.ndarray, ...]) -> DeviceState:
        a, b = inputs
        shape_dtype = (a.shape, a.dtype)
        blocks = max(1, min(ceil_div(a.size, self.threads_per_block), self.max_blocks))
        if self._state is None or self._shape_dtype != shape_dtype:
            self._state = DeviceState(
                cuda.device_array_like(a),
                cuda.device_array_like(b),
                cuda.device_array_like(a),
                a.size,
                blocks,
                self.threads_per_block,
            )
            self._shape_dtype = shape_dtype

        self._state.d_a.copy_to_device(a)
        self._state.d_b.copy_to_device(b)
        self._state.size = a.size
        self._state.blocks_per_grid = blocks
        self._state.threads_per_block = self.threads_per_block
        return self._state

    def launch(self, state: DeviceState) -> None:
        _vector_add_grid_stride[state.blocks_per_grid, state.threads_per_block](
            state.d_a,
            state.d_b,
            state.d_output,
            state.size,
        )

    def download(self, state: DeviceState) -> np.ndarray:
        return state.d_output.copy_to_host()
