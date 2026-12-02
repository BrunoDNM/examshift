"""Data-quality reporting for harmonized ENEM extracts."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from src.utils.constants import GROUP_COLUMNS, PRIMARY_TARGET, SECONDARY_TARGET


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def compute_quality_report(df: pd.DataFrame, year: int) -> Dict[str, Any]:
    """Compute a compact, auditable quality report for one harmonized edition."""
    target = pd.to_numeric(df[PRIMARY_TARGET], errors="coerce")
    secondary = pd.to_numeric(df[SECONDARY_TARGET], errors="coerce") if SECONDARY_TARGET in df else None

    missing = {
        column: round(float(df[column].isna().mean()), 6)
        for column in df.columns
        if df[column].isna().any()
    }

    group_counts: Dict[str, Dict[str, int]] = {}
    for column in GROUP_COLUMNS:
        if column in df.columns:
            group_counts[column] = {
                str(key): int(value)
                for key, value in df[column].astype(str).value_counts().head(50).items()
            }

    numeric_summary: Dict[str, Dict[str, float | None]] = {}
    for column in [PRIMARY_TARGET, SECONDARY_TARGET, "TP_FAIXA_ETARIA", "Q005"]:
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if len(values) == 0:
            continue
        numeric_summary[column] = {
            "count": int(len(values)),
            "mean": round(float(values.mean()), 3),
            "std": round(float(values.std()), 3),
            "min": round(float(values.min()), 3),
            "p01": round(float(values.quantile(0.01)), 3),
            "p25": round(float(values.quantile(0.25)), 3),
            "median": round(float(values.median()), 3),
            "p75": round(float(values.quantile(0.75)), 3),
            "p99": round(float(values.quantile(0.99)), 3),
            "max": round(float(values.max()), 3),
        }

    duplicate_ids = int(df["NU_INSCRICAO"].astype(str).duplicated().sum()) if "NU_INSCRICAO" in df else None

    return {
        "year": year,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_ids": duplicate_ids,
        "target": {
            "non_null": int(target.notna().sum()),
            "mean": round(float(target.mean()), 3),
            "std": round(float(target.std()), 3),
        },
        "secondary_target_mean": round(float(secondary.mean()), 3) if secondary is not None else None,
        "missing_fraction": missing,
        "group_counts": group_counts,
        "numeric_summary": numeric_summary,
        "notes": [
            "Group counts are descriptive and are not used for model selection.",
            "No personally identifying information is included in this report.",
        ],
    }
