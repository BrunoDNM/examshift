"""Unit tests for EARF (ExamShift Adaptive Robustness Framework)."""

import pytest
import numpy as np
import pandas as pd
from src.robustness.earf import EARFRegressor
from src.robustness.conformal import ConformalPredictor
from src.preprocessing.preprocessor import ENEMPreprocessor
from src.ingestion.synthetic import generate_synthetic_enem_data
from src.utils.constants import PRIMARY_TARGET


def test_conformal_predictor_coverage_property():
    """Verifies that conformal predictor achieves nominal empirical coverage."""
    rng = np.random.RandomState(42)
    y_true = rng.normal(500, 50, size=500)
    y_pred = y_true + rng.normal(0, 20, size=500)

    cal_true = y_true[:250]
    cal_pred = y_pred[:250]
    test_true = y_true[250:]
    test_pred = y_pred[250:]

    conformal = ConformalPredictor(alpha=0.10)
    conformal.calibrate(cal_true, cal_pred)
    assert conformal.is_calibrated

    lower, upper = conformal.predict_intervals(test_pred)
    eval_res = conformal.evaluate_coverage(test_true, lower, upper)
    # Coverage should be close to 90% (e.g. >= 85%)
    assert eval_res["overall_picp"] >= 0.85
    assert eval_res["overall_mpiw"] > 0.0


def test_weighted_conformal_calibration_runs():
    """Weighted conformal calibration should produce finite, ordered intervals."""
    rng = np.random.RandomState(42)
    y_true = rng.normal(500, 50, size=400)
    y_pred = y_true + rng.normal(0, 20, size=400)
    weights = rng.uniform(0.2, 3.0, size=200)
    conformal = ConformalPredictor(alpha=0.10)
    conformal.calibrate(y_true[:200], y_pred[:200], sample_weights=weights)
    lower, upper = conformal.predict_intervals(y_pred[200:])
    assert np.all(upper >= lower)
    evaluation = conformal.evaluate_coverage(y_true[200:], lower, upper)
    assert 0.5 <= evaluation["overall_picp"] <= 1.0
    assert conformal.weighted_ is True


def test_earf_source_only_access_does_not_use_target_covariates():
    df_train = generate_synthetic_enem_data(n_samples=200, year=2020, seed=42)
    df_test = generate_synthetic_enem_data(n_samples=60, year=2023, seed=42)
    prep = ENEMPreprocessor(encode_strategy="onehot", scale_numeric=True)
    prep.fit(df_train)
    X_train = prep.transform(df_train)
    X_test = prep.transform(df_test)
    y_train = df_train[PRIMARY_TARGET].values
    earf = EARFRegressor(
        mode="full_source_only", target_access="none", conformal_mode="group",
        epochs=4, seed=42,
    )
    earf.fit(X_train, y_train, groups=df_train["INCOME_TIER"].values)
    assert earf.use_weights is False
    predictions = earf.predict(X_test)
    assert np.all(np.isfinite(predictions))


def test_earf_fit_predict_all_modes():
    """Verifies that all EARF ablation modes train and generate finite predictions."""
    df_train = generate_synthetic_enem_data(n_samples=150, year=2020, seed=42)
    df_test = generate_synthetic_enem_data(n_samples=50, year=2023, seed=42)

    prep = ENEMPreprocessor(encode_strategy="onehot", scale_numeric=True)
    prep.fit(df_train)
    X_train = prep.transform(df_train)
    y_train = df_train[PRIMARY_TARGET].values
    g_train = df_train["INCOME_TIER"].values

    X_test = prep.transform(df_test)
    y_test = df_test[PRIMARY_TARGET].values
    g_test = df_test["INCOME_TIER"].values

    for mode in ["erm", "dro_only", "full"]:
        earf = EARFRegressor(mode=mode, epochs=5, seed=42)
        earf.fit(X_train, y_train, groups=g_train, X_target_unlabeled=X_test)
        assert earf.is_fitted
        preds = earf.predict(X_test)
        assert np.all(np.isfinite(preds))
        lower, upper = earf.predict_interval(X_test, groups=g_test)
        assert np.all(upper >= lower)
