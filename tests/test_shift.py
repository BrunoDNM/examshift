"""Tests for distribution-shift statistics."""

import numpy as np
import pandas as pd
import pytest

from src.shift_detection.detector import (
    DistributionShiftDetector,
    calculate_psi,
    domain_classifier_auc,
    mmd_rbf,
)


def test_psi_is_near_zero_for_identical_distributions():
    rng = np.random.RandomState(42)
    values = rng.normal(0, 1, 2000)
    assert calculate_psi(values, values) < 0.01


def test_psi_increases_under_shift():
    rng = np.random.RandomState(42)
    source = rng.normal(0, 1, 2000)
    target = rng.normal(2, 1, 2000)
    assert calculate_psi(source, target) > 0.25


def test_mmd_near_zero_for_same_distribution_and_larger_under_shift():
    rng = np.random.RandomState(42)
    source = rng.normal(0, 1, (500, 3))
    same = rng.normal(0, 1, (500, 3))
    shifted = rng.normal(1.0, 1, (500, 3))
    assert mmd_rbf(source, same, max_samples=500, seed=1) < 0.02
    assert mmd_rbf(source, shifted, max_samples=500, seed=1) > 0.1


def test_domain_auc_separates_distributions():
    rng = np.random.RandomState(42)
    columns = ["x1", "x2", "cat"]
    source = pd.DataFrame(
        {
            "x1": rng.normal(0, 1, 500),
            "x2": rng.normal(0, 1, 500),
            "cat": rng.choice(["A", "B"], 500),
        }
    )
    target = pd.DataFrame(
        {
            "x1": rng.normal(2, 1, 500),
            "x2": rng.normal(2, 1, 500),
            "cat": rng.choice(["B", "C"], 500),
        }
    )
    auc = domain_classifier_auc(source, target, columns, max_sample=500, seed=1)["auc"]
    assert auc > 0.8


def test_compute_pair_shift_returns_target_shift():
    rng = np.random.RandomState(42)
    source = pd.DataFrame(
        {
            "x1": rng.normal(500, 50, 300),
            "cat": rng.choice(["A", "B"], 300),
            "NU_NOTA_MT": rng.normal(500, 50, 300),
        }
    )
    target = pd.DataFrame(
        {
            "x1": rng.normal(550, 50, 300),
            "cat": rng.choice(["B", "C"], 300),
            "NU_NOTA_MT": rng.normal(530, 50, 300),
        }
    )
    detector = DistributionShiftDetector()
    result = detector.compute_pair_shift(
        source, target, ["x1", "cat"], target_column="NU_NOTA_MT",
        max_sample=300, mmd_max_sample=200, domain_max_sample=300, seed=1,
    )
    assert result["target_shift"]["target_mean"] == pytest.approx(
        float(target["NU_NOTA_MT"].mean()), abs=1e-3
    )
    assert len(result["features"]) == 2
    assert result["domain_auc"]["auc"] is not None
