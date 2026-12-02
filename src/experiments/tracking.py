"""Lightweight experiment tracking with optional MLflow logging."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.logger import get_logger

logger = get_logger("tracking")


def _flatten(prefix: str, value: Any, output: Dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}.{key}" if prefix else str(key), item, output)
    elif isinstance(value, (list, tuple)):
        output[prefix] = json.dumps(value, default=str)
    elif value is None:
        output[prefix] = "null"
    else:
        output[prefix] = value


class ExperimentTracker:
    """Record run metadata in JSONL and, optionally, MLflow."""

    def __init__(
        self,
        reports_dir: Path | str,
        profile: str,
        enabled_mlflow: bool = False,
        experiment_name: str = "examshift",
        tracking_dir: Optional[Path | str] = None,
    ) -> None:
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.profile = profile
        self.enabled_mlflow = enabled_mlflow
        self.experiment_name = experiment_name
        self.jsonl_path = self.reports_dir / f"run_log_{profile}.jsonl"
        self.mlflow = None
        if enabled_mlflow:
            try:
                import mlflow

                tracking_dir = Path(tracking_dir or self.reports_dir.parent / "mlruns")
                tracking_dir.mkdir(parents=True, exist_ok=True)
                mlflow.set_tracking_uri(f"file:{tracking_dir.resolve()}")
                mlflow.set_experiment(experiment_name)
                self.mlflow = mlflow
                logger.info("MLflow tracking enabled at %s", tracking_dir)
            except Exception as error:
                logger.warning("MLflow unavailable (%s); using JSONL only.", error)

    def log_run(
        self,
        run_name: str,
        params: Dict[str, Any],
        metrics: Dict[str, Any],
        artifacts: Optional[Dict[str, str]] = None,
    ) -> None:
        record = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "profile": self.profile,
            "run_name": run_name,
            "params": params,
            "metrics": metrics,
            "artifacts": artifacts or {},
        }
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")

        if self.mlflow is not None:
            try:
                with self.mlflow.start_run(run_name=run_name):
                    flat_params: Dict[str, Any] = {}
                    _flatten("", params, flat_params)
                    self.mlflow.log_params({key: str(value) for key, value in flat_params.items()})
                    flat_metrics: Dict[str, Any] = {}
                    _flatten("", metrics, flat_metrics)
                    numeric = {
                        key: float(value)
                        for key, value in flat_metrics.items()
                        if isinstance(value, (int, float)) and not isinstance(value, bool)
                    }
                    self.mlflow.log_metrics(numeric)
                    for name, path in (artifacts or {}).items():
                        if Path(path).exists():
                            self.mlflow.log_artifact(path, artifact_path=name)
            except Exception as error:
                logger.warning("MLflow logging failed for %s: %s", run_name, error)
