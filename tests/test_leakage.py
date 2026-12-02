"""Unit tests verifying strict absence of data leakage."""

import pytest
import pandas as pd
from src.harmonization.schema import assert_no_data_leakage, LEAKAGE_COLUMNS
from src.utils.constants import ALL_RAW_FEATURES, PREDICTOR_FEATURES, PRIMARY_TARGET
from src.ingestion.synthetic import generate_synthetic_enem_data


def test_leakage_assertion_raises_on_forbidden_columns():
    """Asserts that post-exam columns trigger a ValueError."""
    forbidden = ["TX_RESPOSTAS_MT", "CO_PROVA_CN", "TP_STATUS_REDACAO"]
    for col in forbidden:
        with pytest.raises(ValueError, match="CRITICAL DATA LEAKAGE DETECTED"):
            assert_no_data_leakage(["TP_FAIXA_ETARIA", col])


def test_all_raw_features_contain_zero_leakage():
    """Verifies that the standard feature set has zero intersection with post-exam leakage."""
    assert_no_data_leakage(ALL_RAW_FEATURES)
    intersection = set(ALL_RAW_FEATURES).intersection(LEAKAGE_COLUMNS)
    assert len(intersection) == 0, f"Found leaking columns in ALL_RAW_FEATURES: {intersection}"


def test_synthetic_dataset_has_no_leakage_in_features():
    """Verifies synthetic dataset respects feature hygiene."""
    df = generate_synthetic_enem_data(n_samples=50, year=2023)
    feature_cols = [column for column in PREDICTOR_FEATURES if column in df.columns]
    assert feature_cols, "Synthetic data should expose the documented predictor columns."
    assert_no_data_leakage(feature_cols)
    assert PRIMARY_TARGET not in feature_cols
