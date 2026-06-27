from __future__ import annotations

import platform
import subprocess
import sys
from typing import Any


def python_environment() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or None,
    }


def compiler_environment() -> dict[str, Any]:
    try:
        completed = subprocess.run(
            ["c++", "--version"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return {"compiler": None}
    first_line = completed.stdout.splitlines()[0] if completed.stdout else None
    return {"compiler": first_line}


def cuda_environment() -> dict[str, Any]:
    try:
        from numba import cuda
    except Exception as exc:  # pragma: no cover - depends on local CUDA stack
        return {"device": None, "cuda_error": str(exc)}

    try:
        device = cuda.get_current_device()
    except Exception as exc:  # pragma: no cover - depends on local CUDA stack
        return {"device": None, "cuda_error": str(exc)}

    return {
        "device": device.name.decode() if isinstance(device.name, bytes) else device.name,
        "compute_capability": f"{device.compute_capability[0]}.{device.compute_capability[1]}",
    }
