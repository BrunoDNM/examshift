#!/usr/bin/env python3
"""Verify that reported metrics are recomputable from saved predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.metrics import compute_regression_metrics

ROOT = Path(__file__).resolve().parent.parent
TOLERANCE = 0.02


def check(label: str, condition: bool, detail: str = "") -> bool:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}" + (f" — {detail}" if detail else ""))
    return condition


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="development")
    parser.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args()
    profile = args.profile
    ok = True

    temporal_path = ROOT / "reports" / f"experiment_a_temporal_{profile}.json"
    predictions_path = ROOT / "reports" / "predictions" / f"temporal_{profile}.parquet"
    if temporal_path.exists() and predictions_path.exists():
        report = json.loads(temporal_path.read_text(encoding="utf-8"))
        predictions = pd.read_parquet(predictions_path)
        ok &= check(
            "temporal report is real data",
            report.get("data_source") != "synthetic_fallback" or args.allow_synthetic,
            report.get("data_source", "unknown"),
        )
        checked = 0
        for protocol_name, protocol in report.get("protocols", {}).items():
            ok &= check(
                f"{protocol_name} is forward-looking",
                max(protocol["train_years"]) < protocol["test_year"],
            )
            for model_name, model_result in protocol.get("models", {}).items():
                frame = predictions[
                    (predictions["protocol"] == protocol_name)
                    & (predictions["model"] == model_name)
                    & (predictions["seed"] == model_result["primary_seed"])
                ]
                if frame.empty:
                    ok &= check(f"{protocol_name}/{model_name} predictions exist", False)
                    continue
                metrics = compute_regression_metrics(
                    frame["y_true"].to_numpy(), frame["y_pred"].to_numpy()
                )
                reported = model_result["test_metrics"]
                matches = (
                    abs(metrics["mae"] - reported["mae"]) <= TOLERANCE
                    and abs(metrics["rmse"] - reported["rmse"]) <= TOLERANCE
                    and abs(metrics["r2"] - reported["r2"]) <= TOLERANCE
                )
                ok &= check(
                    f"{protocol_name}/{model_name} metrics recompute",
                    matches,
                    f"recomputed MAE={metrics['mae']}, reported={reported['mae']}",
                )
                checked += 1
        ok &= check("at least one temporal model verified", checked > 0, f"{checked} model-runs")
    else:
        print(f"[SKIP] temporal artifacts for profile {profile} not found")

    earf_path = ROOT / "reports" / f"experiment_d_earf_ablation_{profile}.json"
    if earf_path.exists():
        earf = json.loads(earf_path.read_text(encoding="utf-8"))
        for condition, data in earf.get("conditions", {}).items():
            ok &= check(
                f"EARF {condition} has seeds",
                data.get("n_seeds", 0) >= 1,
                f"n_seeds={data.get('n_seeds')}",
            )
            ok &= check(
                f"EARF {condition} PICP is plausible",
                0.5 <= float(data.get("picp_mean", 0.0)) <= 1.0,
                f"PICP={data.get('picp_mean')}",
            )
    else:
        print(f"[SKIP] EARF artifacts for profile {profile} not found")

    aggregate_path = ROOT / "data" / "processed" / "aggregate_2024_summary.json"
    if aggregate_path.exists():
        aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
        ok &= check("2024 aggregate has no individual linkage", aggregate.get("linkage") == "none")
    else:
        print("[SKIP] 2024 aggregate summary not found")

    print("\nVerification result:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
