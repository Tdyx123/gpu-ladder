from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
NUMBA_DIR = ROOT / "examples" / "e03_matrix_transpose" / "numba"
LOCAL_MODULES = [
    "common",
    "v0_naive",
    "v1_tiled_shared",
]


def _load_common_module():
    spec = importlib.util.spec_from_file_location("e03_matrix_transpose_common", NUMBA_DIR / "common.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_run_module():
    for name in LOCAL_MODULES:
        sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location("e03_matrix_transpose_numba_run", NUMBA_DIR / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_make_inputs_and_reference_use_square_shape() -> None:
    common = _load_common_module()
    (input_matrix,) = common.make_inputs(64)

    assert input_matrix.shape == (8, 8)
    assert input_matrix.dtype == np.float32
    np.testing.assert_allclose(common.reference((input_matrix,)), input_matrix.T)


def test_non_square_size_is_rejected() -> None:
    common = _load_common_module()

    with pytest.raises(ValueError, match="perfect square"):
        common.make_inputs(32)


@pytest.mark.cuda
@pytest.mark.parametrize("variant", ["v0_naive", "v1_tiled_shared"])
def test_numba_cuda_variants_produce_correct_results(
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
) -> None:
    pytest.importorskip("numba")
    from numba import cuda

    if not cuda.is_available():
        pytest.skip("CUDA driver/runtime is not available")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--variant",
            variant,
            "--size",
            "64",
            "--warmup",
            "1",
            "--repeat",
            "1",
            "--threads-per-block",
            "64",
        ],
    )
    module = _load_run_module()
    assert module.main() == 0
