"""Configuration loading and validation for ExamShift experiments."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override into base without mutating either input."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load_yaml_with_extends(path: Path, _seen: Optional[set[Path]] = None) -> Dict[str, Any]:
    """Load a YAML file, resolving a single `extends` parent recursively."""
    _seen = _seen or set()
    path = path.resolve()
    if path in _seen:
        raise ValueError(f"Circular config inheritance detected at {path}")
    _seen.add(path)

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    parent_name = data.pop("extends", None)
    if parent_name:
        parent_path = path.parent / str(parent_name)
        parent = _load_yaml_with_extends(parent_path, _seen)
        data = _deep_merge(parent, data)
    return data


def load_config(path: str | Path, profile: Optional[str] = None) -> Dict[str, Any]:
    """Load and validate an experiment configuration.

    Parameters
    ----------
    path:
        YAML config path. Relative paths are resolved against the project root
        first and then the current working directory.
    profile:
        Optional profile override (development, research, full). If omitted,
        the config's `profile` value is used, defaulting to development.
    """
    candidate = Path(path)
    if not candidate.is_absolute() and not candidate.exists():
        candidate = PROJECT_ROOT / candidate
    if not candidate.exists():
        raise FileNotFoundError(f"Configuration not found: {path}")

    config = _load_yaml_with_extends(candidate)
    resolved_profile = profile or config.get("profile", "development")
    profiles = config.get("data", {}).get("profiles", {})
    if resolved_profile not in profiles:
        raise ValueError(
            f"Unknown profile '{resolved_profile}'. Available: {sorted(profiles)}"
        )
    config["profile"] = resolved_profile
    config["sample_size"] = int(profiles[resolved_profile])
    config["config_path"] = str(candidate)
    _validate_config(config)
    return config


def _validate_config(config: Dict[str, Any]) -> None:
    required = ["project", "data", "temporal", "earf", "evaluation"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Configuration missing required sections: {missing}")

    individual_years = set(config["data"].get("individual_years", []))
    aggregate_years = set(config["data"].get("aggregate_only_years", []))
    overlap = individual_years & aggregate_years
    if overlap:
        raise ValueError(f"Years cannot be both individual and aggregate-only: {overlap}")

    for protocol in config["temporal"].get("protocols", []):
        if not protocol.get("train_years") or "test_year" not in protocol:
            raise ValueError(f"Malformed temporal protocol: {protocol}")
        if int(protocol["test_year"]) <= max(protocol["train_years"]):
            raise ValueError(
                "Temporal protocols must be forward-looking: "
                f"{protocol['train_years']} -> {protocol['test_year']}"
            )

    for section, keys in {
        "temporal": ("final_protocol_seeds", "other_protocol_seeds"),
        "earf": ("seeds",),
        "geographic": ("seeds",),
    }.items():
        for key in keys:
            values = config.get(section, {}).get(key)
            if not values:
                raise ValueError(f"{section}.{key} must contain at least one seed.")


def config_fingerprint(config: Dict[str, Any]) -> str:
    """Stable SHA-256 hash of the resolved config (excluding volatile paths)."""
    payload = copy.deepcopy(config)
    payload.pop("config_path", None)
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def ensure_directories(config: Dict[str, Any]) -> Dict[str, Path]:
    """Create and return the standard output directories."""
    data_cfg = config.get("data", {})
    paths = {
        "processed": PROJECT_ROOT / data_cfg.get("processed_dir", "data/processed"),
        "reports": PROJECT_ROOT / data_cfg.get("reports_dir", "reports"),
        "predictions": PROJECT_ROOT / data_cfg.get("predictions_dir", "reports/predictions"),
        "manifests": PROJECT_ROOT / data_cfg.get("manifests_dir", "data/manifests"),
        "mlruns": PROJECT_ROOT / "mlruns",
    }
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)
    return paths
