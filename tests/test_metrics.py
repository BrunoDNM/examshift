"""Tests for regression, subgroup, bootstrap, and multiple-testing utilities."""

import numpy as np
import pytest

from src.evaluation.metrics import (
    bootstrap_ci,
    cluster_bootstrap_ci,
    compute_group_difficulty,
    compute_regression_metrics,
    compute_subgroup_metrics,
    holm_correction,
    paired_bootstrap_difference,
    paired_statistical_test,
)


def test_regression_metrics_known_values():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 2.0, 2.0])
    metrics = compute_regression_metrics(y_true, y_pred)
    assert metrics["mae"] == pytest.approx(2 / 3, abs=1e-3)
    assert metrics["rmse"] == pytest.approx(np.sqrt(2 / 3), abs=1e-3)
    assert metrics["n"] == 3


def test_subgroup_metrics_excludes_small_groups():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.5, 2.5, 2.0, 5.0, 5.0])
    groups = np.array(["A", "A", "A", "B", "B"])
    result = compute_subgroup_metrics(y_true, y_pred, groups, min_group_size=3)
    assert "A" in result["per_group_mae"]
    assert "B" in result["small_groups"]
    assert result["worst_group"] == "A"


def test_holm_correction_monotonic():
    adjusted = holm_correction([0.01, 0.04, 0.03])
    assert adjusted[0] <= adjusted[2] <= adjusted[1]
    assert all(0.0 <= value <= 1.0 for value in adjusted)


def test_paired_test_detects_consistent_difference():
    rng = np.random.RandomState(42)
    errors_a = np.abs(rng.normal(0, 1, 200)) + 1.0
    errors_b = np.abs(rng.normal(0, 1, 200))
    result = paired_statistical_test(errors_a, errors_b)
    assert result["p_value"] < 0.01
    assert result["rank_biserial"] > 0


def test_bootstrap_and_cluster_bootstrap_contain_point():
    rng = np.random.RandomState(42)
    y_true = rng.normal(500, 100, 500)
    y_pred = y_true + rng.normal(0, 50, 500)
    point, low, high = bootstrap_ci(y_true, y_pred, n_bootstraps=50, seed=1)
    assert low <= point <= high
    clusters = np.repeat(np.arange(20), 25)
    point_c, low_c, high_c = cluster_bootstrap_ci(
        y_true, y_pred, clusters, n_bootstraps=50, seed=1
    )
    assert low_c <= point_c <= high_c


def test_paired_bootstrap_difference_has_nonzero_width():
    rng = np.random.RandomState(42)
    y_true = rng.normal(500, 100, 300)
    pred_a = y_true + rng.normal(0, 50, 300)
    pred_b = y_true + rng.normal(0, 60, 300)
    result = paired_bootstrap_difference(
        y_true, pred_a, pred_b, n_bootstraps=100, seed=1
    )
    assert result["ci_lower"] < result["ci_upper"]


def test_group_difficulty_separates_baseline_from_model():
    y_true = np.array([10.0, 11.0, 20.0, 21.0])
    y_pred = np.array([10.5, 11.5, 19.5, 20.5])
    baseline = np.array([10.0, 10.0, 20.0, 20.0])
    groups = np.array(["A", "A", "B", "B"])
    result = compute_group_difficulty(y_true, y_pred, groups, baseline, min_group_size=2)
    assert result["per_group"]["A"]["model_mae"] == pytest.approx(0.5)
    assert result["per_group"]["B"]["model_mae"] == pytest.approx(0.5)
