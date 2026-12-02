"""Execution-environment and resource metadata for reproducible experiments."""

from __future__ import annotations

import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np


def _git_commit(root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _package_versions() -> Dict[str, str]:
    packages = [
        "numpy", "pandas", "polars", "scipy", "sklearn", "duckdb",
        "lightgbm", "xgboost", "torch", "streamlit", "plotly", "pyarrow",
    ]
    versions: Dict[str, str] = {}
    for name in packages:
        try:
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:
            versions[name] = "not_installed"
    return versions


def peak_rss_mb() -> float:
    """Peak resident set size in MiB for the current process."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # Linux reports ru_maxrss in KiB.
    return round(usage.ru_maxrss / 1024.0, 2)


def environment_metadata(root: Path | str = ".") -> Dict[str, Any]:
    root = Path(root).resolve()
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": _package_versions(),
        "git_commit": _git_commit(root),
        "numpy_seed_global": int(np.random.get_state()[1][0]),
    }


def write_json(path: Path | str, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
