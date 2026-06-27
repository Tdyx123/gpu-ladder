from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
NUMBA_DIR = ROOT / "examples" / "e08_stream_pipeline" / "numba"
LOCAL_MODULES = [
    "common",
    "v0_single_stream",
    "v1_stream_pipeline",
]


def _load_common_module():
    spec = importlib.util.spec_from_file_location("e08_stream_pipeline_common", NUMBA_DIR / "common.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_run_module():
    for name in LOCAL_MODULES:
        sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location("e08_stream_pipeline_numba_run", NUMBA_DIR / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_make_inputs_and_reference_use_saxpy_pattern() -> None:
    common = _load_common_module()
    inputs = common.make_inputs(4)
    a, b = inputs

    assert a.dtype == np.float32
    assert b.dtype == np.float32
    np.testing.assert_allclose(
        a,
        np.array([0.257, 0.270, 0.283, 0.296], dtype=np.float32),
        rtol=0.0,
        atol=1.0e-7,
    )
    np.testing.assert_allclose(
        b,
        np.array([0.7451, 0.7360, 0.7269, 0.7178], dtype=np.float32),
        rtol=0.0,
        atol=1.0e-7,
    )
    np.testing.assert_allclose(common.reference(inputs), common.ALPHA * a + b)


def test_plan_chunks_uses_fixed_round_robin_stream_schedule() -> None:
    common = _load_common_module()
    chunks = common.plan_chunks(65)

    assert len(chunks) == 16
    assert sum(chunk.size for chunk in chunks) == 65
    assert [chunk.stream_index for chunk in chunks[:8]] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert chunks[0].offset == 0
    assert chunks[-1].end == 65
    assert max(chunk.size for chunk in chunks) == 5
    assert min(chunk.size for chunk in chunks) == 4


def test_invalid_inputs_and_pipeline_config_are_rejected() -> None:
    common = _load_common_module()

    with pytest.raises(ValueError, match="positive"):
        common.make_inputs(0)
    with pytest.raises(ValueError, match="same shape"):
        common.reference((np.ones(3, dtype=np.float32), np.ones(4, dtype=np.float32)))
    with pytest.raises(ValueError, match="stream_count"):
        common.plan_chunks(32, stream_count=0)
    with pytest.raises(ValueError, match="chunks_per_stream"):
        common.plan_chunks(32, chunks_per_stream=0)


@pytest.mark.cuda
@pytest.mark.parametrize("variant", ["v0_single_stream", "v1_stream_pipeline"])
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
