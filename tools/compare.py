from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from gpulab.result import load_result


def median_timing(record: dict[str, Any], key: str) -> float | None:
    value = record.get("timing_ms", {}).get(key)
    if value is None:
        return None
    if isinstance(value, list):
        return float(statistics.median(value)) if value else None
    return float(value)


def speedup(baseline_ms: float | None, candidate_ms: float | None) -> float | None:
    if baseline_ms is None or candidate_ms is None or candidate_ms == 0.0:
        return None
    return baseline_ms / candidate_ms


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    serial_by_size: dict[int, float] = {}
    for record in records:
        if record["implementation"] != "serial":
            continue
        size = int(record["parameters"]["size"])
        serial_by_size[size] = median_timing(record, "end_to_end_samples") or 0.0

    rows: list[dict[str, Any]] = []
    for record in records:
        size = int(record["parameters"]["size"])
        baseline = serial_by_size.get(size)
        e2e_ms = median_timing(record, "end_to_end_samples")
        kernel_ms = median_timing(record, "kernel_samples")
        pipeline_ms = median_timing(record, "pipeline_samples")
        rows.append(
            {
                "example": record["example"],
                "implementation": record["implementation"],
                "backend": record["backend"],
                "size": size,
                "median_end_to_end_ms": e2e_ms,
                "median_kernel_ms": kernel_ms,
                "median_pipeline_ms": pipeline_ms,
                "end_to_end_speedup": speedup(baseline, e2e_ms),
                "kernel_speedup": speedup(baseline, kernel_ms),
                "pipeline_speedup": speedup(baseline, pipeline_ms),
                "correct": bool(record["correctness"]["passed"]),
            }
        )
    return rows


def markdown_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Example | Implementation | Size | E2E ms | Kernel ms | Pipeline ms | E2E speedup | Kernel speedup | Pipeline speedup | Correct |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        e2e = row["median_end_to_end_ms"]
        kernel = row["median_kernel_ms"]
        pipeline = row["median_pipeline_ms"]
        e2e_speedup = row["end_to_end_speedup"]
        kernel_speedup = row["kernel_speedup"]
        pipeline_speedup = row["pipeline_speedup"]
        lines.append(
            "| {example} | {implementation} | {size} | {e2e} | {kernel} | {pipeline} | {e2e_speedup} | {kernel_speedup} | {pipeline_speedup} | {correct} |".format(
                example=row["example"],
                implementation=row["implementation"],
                size=row["size"],
                e2e=f"{e2e:.4f}" if e2e is not None else "",
                kernel=f"{kernel:.4f}" if kernel is not None else "",
                pipeline=f"{pipeline:.4f}" if pipeline is not None else "",
                e2e_speedup=f"{e2e_speedup:.2f}x" if e2e_speedup is not None else "",
                kernel_speedup=f"{kernel_speedup:.2f}x" if kernel_speedup is not None else "",
                pipeline_speedup=f"{pipeline_speedup:.2f}x" if pipeline_speedup is not None else "",
                correct="yes" if row["correct"] else "no",
            )
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare GPU Ladder result JSON files.")
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = [load_result(path) for path in args.results]
    rows = summarize(records)
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(markdown_table(rows), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
