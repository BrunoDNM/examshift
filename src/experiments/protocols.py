"""Protocol helpers: source splits, temporal windows, and seed aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.constants import PRIMARY_TARGET


@dataclass(frozen=True)
class TemporalProtocol:
    name: str
    train_years: Tuple[int, ...]
    test_year: int


def temporal_protocols(config: Dict[str, Any]) -> List[TemporalProtocol]:
    return [
        TemporalProtocol(
            name=str(item["name"]),
            train_years=tuple(int(year) for year in item["train_years"]),
            test_year=int(item["test_year"]),
        )
        for item in config["temporal"]["protocols"]
    ]


def _stratify_key(df: pd.DataFrame, columns: Iterable[str]) -> Optional[pd.Series]:
    available = [column for column in columns if column in df.columns]
    if not available:
        return None
    key = df[available].astype(str).agg("|".join, axis=1)
    counts = key.value_counts()
    if len(counts) == 0 or counts.min() < 2:
        return None
    return key


def source_calibration_split(
    df: pd.DataFrame,
    calibration_fraction: float = 0.20,
    seed: int = 42,
    stratify_columns: Iterable[str] = ("NU_ANO", "INCOME_TIER"),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split source data into model-fitting and conformal-calibration parts.

    The calibration split is never used for fitting or tuning. Stratification
    is attempted on year and income; if any stratum is too small, a seeded
    random split is used instead.
    """
    if not 0.0 < calibration_fraction < 0.8:
        raise ValueError("calibration_fraction must be between 0 and 0.8.")
    stratify = _stratify_key(df, stratify_columns)
    train_df, calibration_df = train_test_split(
        df,
        test_size=calibration_fraction,
        random_state=seed,
        shuffle=True,
        stratify=stratify,
    )
    return train_df.reset_index(drop=True), calibration_df.reset_index(drop=True)


def tuning_split(
    fit_df: pd.DataFrame,
    validation_fraction: float = 0.20,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create a source-only validation split for hyperparameter tuning.

    When multiple source years are available, the most recent source year is
    used as validation. This mirrors forward deployment without touching the
    target year. With a single source year, a seeded random split is used.
    """
    years = sorted(fit_df["NU_ANO"].dropna().unique().tolist()) if "NU_ANO" in fit_df else []
    if len(years) >= 2:
        validation_year = int(years[-1])
        validation_df = fit_df[fit_df["NU_ANO"] == validation_year].reset_index(drop=True)
        train_df = fit_df[fit_df["NU_ANO"] != validation_year].reset_index(drop=True)
        if len(validation_df) >= 300 and len(train_df) >= 500:
            return train_df, validation_df

    stratify = _stratify_key(fit_df, ("INCOME_TIER",))
    train_df, validation_df = train_test_split(
        fit_df,
        test_size=validation_fraction,
        random_state=seed,
        shuffle=True,
        stratify=stratify,
    )
    return train_df.reset_index(drop=True), validation_df.reset_index(drop=True)


def group_mean_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_column: str,
    target: str = PRIMARY_TARGET,
) -> np.ndarray:
    """Predict each test row with its source-training group mean.

    This baseline is a descriptive difficulty reference. It is fitted only on
    source data and never on the target year.
    """
    if group_column not in train_df.columns or group_column not in test_df.columns:
        return np.full(len(test_df), float(train_df[target].mean()))
    means = train_df.groupby(group_column)[target].mean()
    global_mean = float(train_df[target].mean())
    return test_df[group_column].map(means).fillna(global_mean).to_numpy(dtype=float)


def aggregate_seed_runs(runs: List[Dict[str, Any]], metric_keys: Iterable[str] = ("mae", "rmse", "r2")) -> Dict[str, Any]:
    """Aggregate per-seed test metrics into mean/std/min/max summaries."""
    if not runs:
        return {}
    output: Dict[str, Any] = {"n_seeds": len(runs), "per_seed": []}
    for metric in metric_keys:
        values = [
            float(run["test_metrics"][metric])
            for run in runs
            if run.get("test_metrics", {}).get(metric) is not None
        ]
        if values:
            output[f"{metric}_mean"] = round(float(np.mean(values)), 4)
            output[f"{metric}_std"] = round(float(np.std(values, ddof=1)), 4) if len(values) > 1 else 0.0
            output[f"{metric}_min"] = round(float(np.min(values)), 4)
            output[f"{metric}_max"] = round(float(np.max(values)), 4)
    output["per_seed"] = [
        {
            "seed": run.get("seed"),
            "mae": run.get("test_metrics", {}).get("mae"),
            "rmse": run.get("test_metrics", {}).get("rmse"),
            "r2": run.get("test_metrics", {}).get("r2"),
            "rpd": run.get("rpd"),
        }
        for run in runs
    ]
    return output


def summarize_rpd_by_year(
    protocol_results: Dict[str, Dict[str, Any]],
    model_names: Iterable[str],
) -> Dict[str, Any]:
    """Summarize relative performance degradation for hypothesis H1."""
    rows = []
    for protocol_name, result in protocol_results.items():
        for model_name in model_names:
            model_result = result.get("models", {}).get(model_name)
            if not model_result:
                continue
            rows.append(
                {
                    "protocol": protocol_name,
                    "test_year": result.get("test_year"),
                    "model": model_name,
                    "rpd": model_result.get("aggregate", {}).get("rpd_mean"),
                    "mae": model_result.get("aggregate", {}).get("mae_mean"),
                }
            )
    rpds = [row["rpd"] for row in rows if row["rpd"] is not None]
    return {
        "rows": rows,
        "mean_rpd": round(float(np.mean(rpds)), 4) if rpds else None,
        "min_rpd": round(float(np.min(rpds)), 4) if rpds else None,
        "max_rpd": round(float(np.max(rpds)), 4) if rpds else None,
        "positive_fraction": round(float(np.mean(np.array(rpds) > 0)), 4) if rpds else None,
    }
