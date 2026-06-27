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

from common import CENTER_WEIGHT, NEIGHBOR_WEIGHT, GpuVariant, make_inputs, matrix_side_from_size, reference
from v0_naive import Variant as V0Naive
from v1_shared_tile import Variant as V1SharedTile


VariantFactory = Callable[[int], GpuVariant]

VARIANTS: dict[str, VariantFactory] = {
    "v0_naive": V0Naive,
    "gpu_v0_naive": V0Naive,
    "v1_shared_tile": V1SharedTile,
    "gpu_v1_shared_tile": V1SharedTile,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run e05 2D stencil Numba-CUDA benchmark.")
    parser.add_argument("--variant", default="v0_naive", choices=sorted(VARIANTS))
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


def main() -> int:
    args = parse_args()
    side = matrix_side_from_size(args.size)
    inputs = make_inputs(args.size)
    expected = reference(inputs)
    variant = VARIANTS[args.variant](args.threads_per_block)

    compile_start = perf_counter()
    compile_state = variant.setup(inputs)
    variant.launch(compile_state)
    compile_output = variant.download(compile_state)
    synchronize()
    compile_ms = (perf_counter() - compile_start) * 1000.0

    h2d_ms, state = measure_h2d_ms(variant, inputs)
    for _ in range(args.warmup):
        variant.launch(state)
        synchronize()

    kernel_samples = [time_cuda_event_ms(lambda: variant.launch(state)) for _ in range(args.repeat)]
    d2h_ms, output = measure_d2h_ms(variant, state)

    end_to_end_samples: list[float] = []
    end_to_end_output = compile_output
    for _ in range(args.repeat):
        sample_ms, end_to_end_output = measure_end_to_end_ms(variant, inputs)
        end_to_end_samples.append(sample_ms)

    check = check_close(expected, output, atol=args.atol, rtol=args.rtol)
    end_to_end_check = check_close(expected, end_to_end_output, atol=args.atol, rtol=args.rtol)
    passed = check.passed and end_to_end_check.passed

    environment = python_environment()
    environment.update(cuda_environment())
    environment["compiler"] = None
    environment["openmp_threads"] = None

    result = make_result(
        example="e05_stencil_2d",
        implementation=variant.name,
        backend="numba-cuda",
        parameters={
            "size": args.size,
            "rows": side,
            "cols": side,
            "dtype": "float32",
            "operation": "stencil_2d_5_point",
            "boundary": "copy",
            "center_weight": float(CENTER_WEIGHT),
            "neighbor_weight": float(NEIGHBOR_WEIGHT),
            "threads_per_block": args.threads_per_block,
        },
        correctness={
            "passed": passed,
            "max_abs_error": max(check.max_abs_error, end_to_end_check.max_abs_error),
            "max_rel_error": max(check.max_rel_error, end_to_end_check.max_rel_error),
        },
        timing_ms={
            "compile": compile_ms,
            "h2d": h2d_ms,
            "kernel_samples": kernel_samples,
            "d2h": d2h_ms,
            "end_to_end_samples": end_to_end_samples,
        },
        environment=environment,
    )
    sys.stdout.write(dumps_result(result))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
