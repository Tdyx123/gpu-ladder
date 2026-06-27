from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
NUMBA_DIR = ROOT / "examples" / "e05_stencil_2d" / "numba"
LOCAL_MODULES = [
    "common",
    "v0_naive",
    "v1_shared_tile",
]


def _load_common_module():
    spec = importlib.util.spec_from_file_location("e05_stencil_2d_common", NUMBA_DIR / "common.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_run_module():
    for name in LOCAL_MODULES:
        sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location("e05_stencil_2d_numba_run", NUMBA_DIR / "run.py")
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
    assert common.reference((input_matrix,)).shape == (8, 8)


def test_reference_applies_five_point_stencil_and_copies_boundary() -> None:
    common = _load_common_module()
    input_matrix = (np.arange(25, dtype=np.float32).reshape(5, 5) ** 2).astype(np.float32)
    actual = common.reference((input_matrix,))
    expected = input_matrix.copy()
    expected[1:-1, 1:-1] = (
        np.float32(0.5) * input_matrix[1:-1, 1:-1]
        + np.float32(0.125)
        * (
            input_matrix[:-2, 1:-1]
            + input_matrix[2:, 1:-1]
            + input_matrix[1:-1, :-2]
            + input_matrix[1:-1, 2:]
        )
    )

    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(actual[0, :], input_matrix[0, :])
    np.testing.assert_allclose(actual[:, 0], input_matrix[:, 0])
    assert actual[2, 2] == np.float32(150.5)


def test_non_square_size_is_rejected() -> None:
    common = _load_common_module()

    with pytest.raises(ValueError, match="perfect square"):
        common.make_inputs(32)


@pytest.mark.cuda
@pytest.mark.parametrize("variant", ["v0_naive", "v1_shared_tile"])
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
