from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def discover_examples() -> list[Path]:
    return sorted(path.parent for path in (ROOT / "examples").glob("e*/case.toml"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the implemented GPU Ladder suite.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "smoke.toml")
    parser.add_argument("--skip-cpp", action="store_true")
    parser.add_argument("--skip-gpu", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    examples = discover_examples()
    if not examples:
        raise FileNotFoundError(f"no examples found under {ROOT / 'examples'}")

    for example in examples:
        command = [
            sys.executable,
            str(ROOT / "tools" / "run_one.py"),
            str(example),
            "--config",
            str(args.config),
        ]
        if args.skip_cpp:
            command.append("--skip-cpp")
        if args.skip_gpu:
            command.append("--skip-gpu")
        status = subprocess.call(command, cwd=ROOT)
        if status != 0:
            return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
