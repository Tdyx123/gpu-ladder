from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter
from typing import Callable


ROOT = Path(__file__).resolve().parents[3]
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gpulab.check import check_close
from gpulab.cuda_timer import synchronize, time_cuda_event_ms
from gpulab.result import dumps_result, make_result
from gpulab.system_info import cuda_environment, python_environment

from common import ALPHA, DEFAULT_CHUNKS_PER_STREAM, DEFAULT_STREAM_COUNT, GpuVariant, make_inputs, reference
from v0_single_stream import Variant as V0SingleStream
from v1_stream_pipeline import Variant as V1StreamPipeline


VariantFactory = Callable[[int], GpuVariant]

VARIANTS: dict[str, VariantFactory] = {
    "v0_single_stream": V0SingleStream,
    "gpu_v0_single_stream": V0SingleStream,
    "v1_stream_pipeline": V1StreamPipeline,
    "gpu_v1_stream_pipeline": V1StreamPipeline,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run e08 stream pipeline Numba-CUDA benchmark.")
    parser.add_argument("--variant", default="v0_single_stream", choices=sorted(VARIANTS))
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--threads-per-block", type=int, default=128)
    parser.add_argument("--atol", type=float, default=1.0e-6)
    parser.add_argument("--rtol", type=float, default=1.0e-5)
    return parser.parse_args()


def measure_h2d_ms(variant: GpuVariant, inputs) -> tuple[float, object]:
    start = perf_counter()
    state = variant.setup(inputs)
    synchronize()
    stop = perf_counter()
    return (stop - start) * 1000.0, state


def measure_d2h_ms(variant: GpuVariant, state) -> tuple[float, object]:
    start = perf_counter()
    output = variant.download(state)
    synchronize()
    stop = perf_counter()
    return (stop - start) * 1000.0, output


def measure_end_to_end_ms(variant: GpuVariant, inputs) -> tuple[float, object]:
    start = perf_counter()
    state = variant.setup(inputs)
    variant.launch(state)
    output = variant.download(state)
    synchronize()
    stop = perf_counter()
    return (stop - start) * 1000.0, output


def measure_pipeline_ms(variant: GpuVariant, state) -> tuple[float, object]:
    start = perf_counter()
    variant.launch(state)
    output = variant.download(state)
    synchronize()
    stop = perf_counter()
    return (stop - start) * 1000.0, output


def main() -> int:
    args = parse_args()
    inputs = make_inputs(args.size)
    expected = reference(inputs)
    variant = VARIANTS[args.variant](args.threads_per_block)

    compile_start = perf_counter()
    compile_state = variant.setup(inputs)
    variant.launch(compile_state)
    compile_output = variant.download(compile_state)
    synchronize()
    compile_ms = (perf_counter() - compile_start) * 1000.0

    is_pipeline = bool(getattr(variant, "pipeline_timing", False))
    timing_ms: dict[str, object] = {"compile": compile_ms}

    if is_pipeline:
        setup_ms, state = measure_h2d_ms(variant, inputs)
        timing_ms["setup"] = setup_ms
        pipeline_samples: list[float] = []
        output = compile_output
        for _ in range(args.warmup):
            _, output = measure_pipeline_ms(variant, state)
        for _ in range(args.repeat):
            sample_ms, output = measure_pipeline_ms(variant, state)
            pipeline_samples.append(sample_ms)
        timing_ms["pipeline_samples"] = pipeline_samples
    else:
        h2d_ms, state = measure_h2d_ms(variant, inputs)
        timing_ms["h2d"] = h2d_ms
        for _ in range(args.warmup):
            variant.launch(state)
            synchronize()
        timing_ms["kernel_samples"] = [
            time_cuda_event_ms(lambda: variant.launch(state)) for _ in range(args.repeat)
        ]
        d2h_ms, output = measure_d2h_ms(variant, state)
        timing_ms["d2h"] = d2h_ms

    end_to_end_samples: list[float] = []
    end_to_end_output = compile_output
    for _ in range(args.repeat):
        sample_ms, end_to_end_output = measure_end_to_end_ms(variant, inputs)
        end_to_end_samples.append(sample_ms)
    timing_ms["end_to_end_samples"] = end_to_end_samples

    check = check_close(expected, output, atol=args.atol, rtol=args.rtol)
    end_to_end_check = check_close(expected, end_to_end_output, atol=args.atol, rtol=args.rtol)
    passed = check.passed and end_to_end_check.passed

    environment = python_environment()
    environment.update(cuda_environment())
    environment["compiler"] = None
    environment["openmp_threads"] = None

    parameters: dict[str, object] = {
        "size": args.size,
        "dtype": "float32",
        "operation": "saxpy_stream_pipeline",
        "alpha": float(ALPHA),
        "threads_per_block": args.threads_per_block,
    }
    if is_pipeline:
        parameters.update(
            {
                "stream_count": DEFAULT_STREAM_COUNT,
                "chunks_per_stream": DEFAULT_CHUNKS_PER_STREAM,
                "chunk_count": len(state.chunks or []),
                "chunk_capacity": state.chunk_capacity,
            }
        )

    result = make_result(
        example="e08_stream_pipeline",
        implementation=variant.name,
        backend="numba-cuda",
        parameters=parameters,
        correctness={
            "passed": passed,
            "max_abs_error": max(check.max_abs_error, end_to_end_check.max_abs_error),
            "max_rel_error": max(check.max_rel_error, end_to_end_check.max_rel_error),
        },
        timing_ms=timing_ms,
        environment=environment,
    )
    sys.stdout.write(dumps_result(result))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
