from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from gpulab.result import write_result

RESULTS_DIR = ROOT / "results" / "raw"


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = {key: value.copy() if isinstance(value, dict) else value for key, value in base.items()}
    for section, values in override.items():
        if isinstance(values, dict) and isinstance(merged.get(section), dict):
            merged[section].update(values)
        else:
            merged[section] = values
    return merged


def cpp_binary_for(example: Path) -> Path:
    return ROOT / "build" / "release" / "examples" / example.name / "cpp" / example.name


def numba_runner_for(example: Path) -> Path:
    return example / "numba" / "run.py"


def gpu_variants(config: dict[str, Any]) -> list[str]:
    variants = config.get("gpu", {}).get("variants", [])
    if not isinstance(variants, list) or not all(isinstance(item, str) for item in variants):
        raise TypeError("[gpu].variants must be a list of strings")
    return variants


def run_json(command: list[str], *, env: dict[str, str] | None = None) -> dict[str, Any]:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "command failed with exit code {code}: {cmd}\nstdout:\n{stdout}\nstderr:\n{stderr}".format(
                code=completed.returncode,
                cmd=" ".join(command),
                stdout=completed.stdout,
                stderr=completed.stderr,
            )
        )
    return json.loads(completed.stdout)


def save_result(result: dict[str, Any]) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parameters = result["parameters"]
    size = parameters["size"]
    implementation = result["implementation"]
    suffix_parts = []
    for key in sorted(parameters):
        if key in {"dtype", "size"}:
            continue
        suffix_parts.append(f"{key}{parameters[key]}")
    suffix = "_" + "_".join(suffix_parts) if suffix_parts else ""
    path = RESULTS_DIR / f"{stamp}_{result['example']}_{implementation}_n{size}{suffix}.json"
    write_result(path, result)
    return path


def run_cpp(config: dict[str, Any], example: Path) -> list[Path]:
    cpp_binary = cpp_binary_for(example)
    if not cpp_binary.exists():
        raise FileNotFoundError(f"C++ binary not found: {cpp_binary}")

    benchmark = config["benchmark"]
    cpu = config.get("cpu", {})
    case = config["case"]
    outputs: list[Path] = []
    for size in benchmark["sizes"]:
        common_args = [
            "--size",
            str(size),
            "--warmup",
            str(benchmark["warmup"]),
            "--repeat",
            str(benchmark["repeat"]),
            "--atol",
            str(case["atol"]),
            "--rtol",
            str(case["rtol"]),
        ]
        outputs.append(
            save_result(run_json([str(cpp_binary), "--implementation", "serial", *common_args]))
        )
        for threads in cpu.get("openmp_threads", [1]):
            outputs.append(
                save_result(
                    run_json(
                        [
                            str(cpp_binary),
                            "--implementation",
                            "openmp",
                            "--threads",
                            str(threads),
                            *common_args,
                        ]
                    )
                )
            )
    return outputs


def run_numba(config: dict[str, Any], example: Path) -> list[Path]:
    variants = gpu_variants(config)
    if not variants:
        return []

    numba_runner = numba_runner_for(example)
    if not numba_runner.exists():
        raise FileNotFoundError(f"Numba runner not found: {numba_runner}")

    benchmark = config["benchmark"]
    gpu = config.get("gpu", {})
    case = config["case"]
    outputs: list[Path] = []
    env = os.environ.copy()
    pythonpath = [str(PYTHON_DIR), str(ROOT)]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)

    for size in benchmark["sizes"]:
        for threads_per_block in gpu.get("threads_per_block", [128]):
            for variant in variants:
                outputs.append(
                    save_result(
                        run_json(
                            [
                                sys.executable,
                                str(numba_runner),
                                "--variant",
                                variant,
                                "--size",
                                str(size),
                                "--warmup",
                                str(benchmark["warmup"]),
                                "--repeat",
                                str(benchmark["repeat"]),
                                "--threads-per-block",
                                str(threads_per_block),
                                "--atol",
                                str(case["atol"]),
                                "--rtol",
                                str(case["rtol"]),
                            ],
                            env=env,
                        )
                    )
                )
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run every implementation for one example.")
    parser.add_argument("example", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "smoke.toml")
    parser.add_argument("--skip-cpp", action="store_true")
    parser.add_argument("--skip-gpu", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    example = args.example.resolve()
    case_path = example / "case.toml"
    if not case_path.exists():
        raise FileNotFoundError(f"case.toml not found for example: {example}")

    config = merge_config(load_toml(case_path), load_toml(args.config.resolve()))
    outputs: list[Path] = []
    if not args.skip_cpp:
        outputs.extend(run_cpp(config, example))
    if not args.skip_gpu:
        outputs.extend(run_numba(config, example))

    for path in outputs:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
