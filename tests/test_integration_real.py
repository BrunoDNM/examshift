"""Integration checks against real, locally available ENEM extracts.

These tests skip when the raw/processed data are not present. They are not a
substitute for the full experiments; they verify that the real-data schema and
cached artifacts remain usable end to end.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import compute_regression_metrics
from src.harmonization.schema import assert_no_data_leakage
from src.preprocessing.preprocessor import ENEMPreprocessor
from src.models.registry import get_model
from src.utils.constants import PREDICTOR_FEATURES, PRIMARY_TARGET

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"


@pytest.mark.skipif(
    not (PROCESSED / "enem_2023_development.parquet").exists(),
    reason="real 2023 development extract not available",
)
def test_real_data_fit_and_predict():
    df = pd.read_parquet(PROCESSED / "enem_2023_development.parquet")
    assert len(df) >= 1000
    assert_no_data_leakage([column for column in PREDICTOR_FEATURES if column in df.columns])
    preprocessor = ENEMPreprocessor(encode_strategy="onehot", scale_numeric=True)
    train = df.iloc[:900]
    test = df.iloc[900:1000]
    preprocessor.fit(train)
    X_train = preprocessor.transform(train)
    X_test = preprocessor.transform(test)
    model = get_model("ridge", seed=42)
    model.fit(X_train, train[PRIMARY_TARGET].to_numpy())
    predictions = model.predict(X_test)
    metrics = compute_regression_metrics(test[PRIMARY_TARGET].to_numpy(), predictions)
    assert np.isfinite(predictions).all()
    assert 30 < metrics["mae"] < 200


@pytest.mark.skipif(
    not (ROOT / "reports" / "experiment_a_temporal_development.json").exists()
    or not (ROOT / "reports" / "predictions" / "temporal_development.parquet").exists(),
    reason="development temporal artifacts not available",
)
def test_reported_temporal_metrics_match_predictions():
    report = json.loads(
        (ROOT / "reports" / "experiment_a_temporal_development.json").read_text(encoding="utf-8")
    )
    predictions = pd.read_parquet(ROOT / "reports" / "predictions" / "temporal_development.parquet")
    checked = 0
    for protocol_name, protocol in report["protocols"].items():
        for model_name, model_result in protocol["models"].items():
            frame = predictions[
                (predictions["protocol"] == protocol_name)
                & (predictions["model"] == model_name)
                & (predictions["seed"] == model_result["primary_seed"])
            ]
            if frame.empty:
                continue
            metrics = compute_regression_metrics(
                frame["y_true"].to_numpy(), frame["y_pred"].to_numpy()
            )
            reported = model_result["test_metrics"]
            assert metrics["mae"] == pytest.approx(reported["mae"], abs=0.01)
            assert metrics["rmse"] == pytest.approx(reported["rmse"], abs=0.01)
            checked += 1
    assert checked > 0


@pytest.mark.skipif(
    not (PROCESSED / "aggregate_2024_summary.json").exists(),
    reason="2024 aggregate summary not available",
)
def test_2024_aggregate_has_no_individual_linkage():
    summary = json.loads(
        (PROCESSED / "aggregate_2024_summary.json").read_text(encoding="utf-8")
    )
    assert summary["linkage"] == "none"
    assert "NU_SEQUENCIAL" in summary["reason"]
    assert "result_summary" in summary
