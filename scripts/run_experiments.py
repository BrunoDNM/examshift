#!/usr/bin/env python3
"""CLI for ExamShift experiments.

Examples
--------
Development smoke test:
    python scripts/run_experiments.py --profile development --experiment all

Research run:
    python scripts/run_experiments.py --profile research --experiment all

Single protocol:
    python scripts/run_experiments.py --config configs/research.yaml --experiment a
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.experiments.runner import ExperimentRunner
from src.utils.logger import get_logger

logger = get_logger("cli")


def main() -> None:
    parser = argparse.ArgumentParser(description="ExamShift scientific experiment CLI")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML config path. Defaults to configs/<profile>.yaml.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="development",
        choices=["development", "research", "full"],
        help="Data profile; overrides the config profile.",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="all",
        choices=["all", "a", "b", "c", "d", "shift", "aggregate", "summary"],
        help="Experiment to run.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated model override, e.g. ridge,lightgbm,tabular_mlp.",
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--force", action="store_true", help="Recompute cached parquet extracts.")
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Allow synthetic fallback when raw data are missing (pipeline tests only).",
    )
    parser.add_argument("--mlflow", action="store_true", help="Enable MLflow tracking.")
    args = parser.parse_args()

    config_path = args.config or f"configs/{args.profile}.yaml"
    logger.info(
        "ExamShift CLI: config=%s profile=%s experiment=%s",
        config_path, args.profile, args.experiment,
    )
    started = time.time()
    runner = ExperimentRunner(
        config_path=config_path,
        profile=args.profile,
        output_dir=args.output_dir,
        force_recompute=args.force,
        allow_synthetic=args.allow_synthetic,
        models_override=args.models.split(",") if args.models else None,
        enable_mlflow=args.mlflow or None,
    )

    if args.experiment == "all":
        runner.run_all()
    elif args.experiment == "a":
        runner.run_temporal()
        runner.build_summary()
    elif args.experiment == "b":
        runner.run_geographic()
        runner.build_summary()
    elif args.experiment == "c":
        runner.run_socioeconomic()
        runner.build_summary()
    elif args.experiment == "d":
        runner.run_earf()
        runner.build_summary()
    elif args.experiment == "shift":
        runner.run_shift()
    elif args.experiment == "aggregate":
        runner.run_aggregate()
    elif args.experiment == "summary":
        runner.build_summary()

    logger.info("Requested work completed in %.1fs.", time.time() - started)


if __name__ == "__main__":
    main()
