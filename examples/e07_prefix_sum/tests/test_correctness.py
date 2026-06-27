from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
NUMBA_DIR = ROOT / "examples" / "e07_prefix_sum" / "numba"
LOCAL_MODULES = [
    "common",
    "v0_hillis_steele",
    "v1_block_scan",
]


def _load_common_module():
    spec = importlib.util.spec_from_file_location("e07_prefix_sum_common", NUMBA_DIR / "common.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_run_module():
    for name in LOCAL_MODULES:
        sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location("e07_prefix_sum_numba_run", NUMBA_DIR / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_make_inputs_and_reference_use_inclusive_int32_scan() -> None:
    common = _load_common_module()
    (values,) = common.make_inputs(7)

    assert values.dtype == np.int32
    np.testing.assert_array_equal(values, np.array([4, 1, 2, 3, 4, 1, 2], dtype=np.int32))
    np.testing.assert_array_equal(
        common.reference((values,)),
        np.array([4, 5, 7, 10, 14, 15, 17], dtype=np.int32),
    )


def test_reference_handles_non_power_of_two_size() -> None:
    common = _load_common_module()
    (values,) = common.make_inputs(257)
    actual = common.reference((values,))

    assert actual.shape == (257,)
    assert actual.dtype == np.int32
    assert actual[-1] == np.int32(644)


def test_invalid_sizes_are_rejected() -> None:
    common = _load_common_module()

    with pytest.raises(ValueError, match="positive"):
        common.make_inputs(0)
    with pytest.raises(ValueError, match="too large"):
        common.validate_size(common.MAX_SAFE_SIZE + 1)


@pytest.mark.cuda
@pytest.mark.parametrize("variant", ["v0_hillis_steele", "v1_block_scan"])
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
            "257",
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
