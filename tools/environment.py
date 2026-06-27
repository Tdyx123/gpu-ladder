from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from gpulab.system_info import compiler_environment, cuda_environment, python_environment


def collect_environment() -> dict[str, object]:
    environment: dict[str, object] = {}
    environment.update(python_environment())
    environment.update(compiler_environment())
    environment.update(cuda_environment())
    return environment


def main() -> int:
    print(json.dumps(collect_environment(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
