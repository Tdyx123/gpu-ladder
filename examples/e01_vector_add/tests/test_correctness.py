from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
NUMBA_DIR = ROOT / "examples" / "e01_vector_add" / "numba"
LOCAL_MODULES = [
    "common",
    "v0_naive",
    "v1_grid_stride",
    "v2_reuse_device_memory",
]


def _load_run_module():
    for name in LOCAL_MODULES:
        sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location("e01_vector_add_numba_run", NUMBA_DIR / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.cuda
@pytest.mark.parametrize("variant", ["v0_naive", "v1_grid_stride", "v2_reuse_device_memory"])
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
            "32",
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
