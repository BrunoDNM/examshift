"""Evaluation metrics for predictive performance, subgroup robustness, and uncertainty."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kruskal, wilcoxon
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.var(y_true) == 0:
        return float("nan")
    value = float(r2_score(y_true, y_pred))
    return value if np.isfinite(value) else float("nan")


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, R², median absolute error, and mean signed error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty array.")
    errors = y_pred - y_true
    return {
        "n": int(len(y_true)),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "r2": round(_safe_r2(y_true, y_pred), 4),
        "median_ae": round(float(np.median(np.abs(errors))), 3),
        "mean_error": round(float(np.mean(errors)), 3),
    }


def compute_subgroup_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    min_group_size: int = 1,
) -> Dict[str, Any]:
    """Compute per-group metrics, worst-group MAE, and disparity measures.

    Groups below ``min_group_size`` are reported in ``small_groups`` but are
    excluded from worst-group calculations to avoid unstable estimates.
    """
    groups = np.asarray(groups)
    if len(groups) != len(y_true):
        raise ValueError("groups must have the same length as y_true.")

    group_mae: Dict[str, float] = {}
    group_rmse: Dict[str, float] = {}
    group_r2: Dict[str, float] = {}
    group_counts: Dict[str, int] = {}
    group_n: Dict[str, int] = {}
    small_groups: Dict[str, int] = {}

    for group in pd.unique(groups):
        mask = groups == group
        count = int(np.sum(mask))
        if count < min_group_size:
            small_groups[str(group)] = count
            continue
        metrics = compute_regression_metrics(y_true[mask], y_pred[mask])
        group_mae[str(group)] = metrics["mae"]
        group_rmse[str(group)] = metrics["rmse"]
        group_r2[str(group)] = metrics["r2"]
        group_counts[str(group)] = count
        group_n[str(group)] = count

    if not group_mae:
        return {
            "worst_group_mae": None,
            "best_group_mae": None,
            "worst_group": None,
            "best_group": None,
            "disparity_ratio": None,
            "group_mae_gap": None,
            "group_mae_std": None,
            "per_group_mae": {},
            "per_group_rmse": {},
            "per_group_r2": {},
            "group_counts": {},
            "small_groups": small_groups,
        }

    worst_group = max(group_mae, key=group_mae.get)
    best_group = min(group_mae, key=group_mae.get)
    worst_mae = float(group_mae[worst_group])
    best_mae = float(group_mae[best_group])
    maes = np.array(list(group_mae.values()), dtype=float)

    return {
        "worst_group_mae": round(worst_mae, 3),
        "best_group_mae": round(best_mae, 3),
        "worst_group": worst_group,
        "best_group": best_group,
        "disparity_ratio": round(worst_mae / best_mae, 3) if best_mae > 0 else None,
        "group_mae_gap": round(worst_mae - best_mae, 3),
        "group_mae_std": round(float(np.std(maes)), 3),
        "per_group_mae": group_mae,
        "per_group_rmse": group_rmse,
        "per_group_r2": group_r2,
        "group_counts": group_counts,
        "small_groups": small_groups,
    }


def compute_group_difficulty(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    baseline_pred: np.ndarray,
    min_group_size: int = 1,
) -> Dict[str, Any]:
    """Separate model error from intrinsic within-group score difficulty.

    ``baseline_pred`` must come from a source-only group-mean baseline. The
    resulting ``excess_mae`` is the model's MAE minus the group-mean baseline
    MAE. It is descriptive, not causal.
    """
    groups = np.asarray(groups)
    per_group: Dict[str, Any] = {}
    for group in pd.unique(groups):
        mask = groups == group
        count = int(np.sum(mask))
        if count < min_group_size:
            continue
        model_mae = float(mean_absolute_error(y_true[mask], y_pred[mask]))
        baseline_mae = float(mean_absolute_error(y_true[mask], baseline_pred[mask]))
        per_group[str(group)] = {
            "n": count,
            "model_mae": round(model_mae, 3),
            "group_mean_baseline_mae": round(baseline_mae, 3),
            "excess_mae": round(model_mae - baseline_mae, 3),
            "relative_excess": round((model_mae - baseline_mae) / baseline_mae, 4)
            if baseline_mae > 0
            else None,
        }
    if not per_group:
        return {"per_group": {}, "mean_excess_mae": None, "max_excess_mae": None}
    excesses = [entry["excess_mae"] for entry in per_group.values()]
    return {
        "per_group": per_group,
        "mean_excess_mae": round(float(np.mean(excesses)), 3),
        "max_excess_mae": round(float(np.max(excesses)), 3),
    }


def compute_relative_performance_degradation(mae_source: float, mae_target: float) -> float:
    """RPD = (MAE_target - MAE_source) / MAE_source."""
    if mae_source <= 0:
        return 0.0
    return round(float((mae_target - mae_source) / mae_source), 4)


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] = mean_absolute_error,
    n_bootstraps: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Non-parametric row bootstrap confidence interval."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.RandomState(seed)
    n = len(y_true)
    point = float(metric_fn(y_true, y_pred))
    stats = np.empty(n_bootstraps, dtype=float)
    for index in range(n_bootstraps):
        sample = rng.randint(0, n, size=n)
        stats[index] = metric_fn(y_true[sample], y_pred[sample])
    alpha_half = (1.0 - ci) / 2.0
    return (
        round(point, 3),
        round(float(np.percentile(stats, 100.0 * alpha_half)), 3),
        round(float(np.percentile(stats, 100.0 * (1.0 - alpha_half))), 3),
    )


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clusters: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] = mean_absolute_error,
    n_bootstraps: int = 500,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Cluster bootstrap that resamples whole geographic/school clusters."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    clusters = np.asarray(clusters)
    if len(clusters) != len(y_true):
        raise ValueError("clusters must have the same length as y_true.")
    unique_clusters = pd.unique(clusters)
    indices_by_cluster = {cluster: np.where(clusters == cluster)[0] for cluster in unique_clusters}
    rng = np.random.RandomState(seed)
    point = float(metric_fn(y_true, y_pred))
    stats = np.empty(n_bootstraps, dtype=float)
    for index in range(n_bootstraps):
        drawn = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
        selected = np.concatenate([indices_by_cluster[cluster] for cluster in drawn])
        stats[index] = metric_fn(y_true[selected], y_pred[selected])
    alpha_half = (1.0 - ci) / 2.0
    return (
        round(point, 3),
        round(float(np.percentile(stats, 100.0 * alpha_half)), 3),
        round(float(np.percentile(stats, 100.0 * (1.0 - alpha_half))), 3),
    )


def paired_bootstrap_difference(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    clusters: Optional[np.ndarray] = None,
    n_bootstraps: int = 500,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap CI for MAE(a) - MAE(b), optionally cluster-resampled."""
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    rng = np.random.RandomState(seed)
    n = len(y_true)
    point = float(np.mean(np.abs(pred_a - y_true)) - np.mean(np.abs(pred_b - y_true)))
    stats = np.empty(n_bootstraps, dtype=float)

    if clusters is None:
        for index in range(n_bootstraps):
            selected = rng.randint(0, n, size=n)
            stats[index] = float(
                np.mean(np.abs(pred_a[selected] - y_true[selected]))
                - np.mean(np.abs(pred_b[selected] - y_true[selected]))
            )
    else:
        clusters = np.asarray(clusters)
        unique_clusters = pd.unique(clusters)
        indices_by_cluster = {cluster: np.where(clusters == cluster)[0] for cluster in unique_clusters}
        for index in range(n_bootstraps):
            drawn = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
            selected = np.concatenate([indices_by_cluster[cluster] for cluster in drawn])
            stats[index] = float(
                np.mean(np.abs(pred_a[selected] - y_true[selected]))
                - np.mean(np.abs(pred_b[selected] - y_true[selected]))
            )
    alpha_half = (1.0 - ci) / 2.0
    return {
        "difference": round(point, 3),
        "ci_lower": round(float(np.percentile(stats, 100.0 * alpha_half)), 3),
        "ci_upper": round(float(np.percentile(stats, 100.0 * (1.0 - alpha_half))), 3),
        "n_bootstraps": n_bootstraps,
    }


def paired_statistical_test(
    errors_model_a: np.ndarray, errors_model_b: np.ndarray
) -> Dict[str, float]:
    """Paired Wilcoxon signed-rank test on absolute errors."""
    errors_model_a = np.asarray(errors_model_a)
    errors_model_b = np.asarray(errors_model_b)
    differences = errors_model_a - errors_model_b
    if np.allclose(differences, 0):
        return {"stat": 0.0, "p_value": 1.0, "rank_biserial": 0.0}
    statistic, p_value = wilcoxon(differences, alternative="two-sided", zero_method="wilcox")
    # Matched-pairs rank-biserial correlation as an effect size.
    positive = np.sum(differences > 0)
    negative = np.sum(differences < 0)
    rank_biserial = float((positive - negative) / max(positive + negative, 1))
    return {
        "stat": float(statistic),
        "p_value": float(p_value),
        "rank_biserial": round(rank_biserial, 4),
    }


def holm_correction(p_values: Iterable[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    values = np.asarray(list(p_values), dtype=float)
    n = len(values)
    order = np.argsort(values)
    adjusted = np.empty(n, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (n - rank) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return [float(value) for value in adjusted]


def kruskal_wallis_test(groups: np.ndarray, values: np.ndarray) -> Dict[str, float]:
    """Kruskal-Wallis test of whether error distributions differ across groups."""
    groups = np.asarray(groups)
    values = np.asarray(values, dtype=float)
    samples = [values[groups == group] for group in pd.unique(groups)]
    samples = [sample for sample in samples if len(sample) >= 2]
    if len(samples) < 2:
        return {"stat": 0.0, "p_value": 1.0}
    statistic, p_value = kruskal(*samples)
    return {"stat": float(statistic), "p_value": float(p_value)}
