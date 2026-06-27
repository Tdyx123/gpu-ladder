from __future__ import annotations

import argparse
from pathlib import Path

from compare import markdown_table, summarize

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a Markdown report from result JSON files.")
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "reports" / "summary.md")
    return parser.parse_args()


def main() -> int:
    from gpulab.result import load_result

    args = parse_args()
    rows = summarize([load_result(path) for path in args.results])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown_table(rows), encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
