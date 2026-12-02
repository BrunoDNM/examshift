"""Unit tests for models registry, determinism, and prediction sanity."""

import pytest
import numpy as np
import pandas as pd
from src.models.registry import get_model, list_available_models
from src.preprocessing.preprocessor import ENEMPreprocessor
from src.ingestion.synthetic import generate_synthetic_enem_data
from src.utils.constants import PRIMARY_TARGET


@pytest.fixture
def sample_data():
    df = generate_synthetic_enem_data(n_samples=150, year=2023, seed=42)
    prep = ENEMPreprocessor(encode_strategy="ordinal")
    prep.fit(df)
    X = prep.transform(df)
    y = df[PRIMARY_TARGET].values
    return X, y


def test_registry_contains_required_models():
    models = list_available_models()
    required = ["mean", "ridge", "elastic_net", "random_forest", "hist_gb", "lightgbm", "xgboost", "tabular_mlp"]
    for r in required:
        assert r in models, f"Model '{r}' missing from registry!"


@pytest.mark.parametrize("model_name", ["mean", "ridge", "elastic_net", "hist_gb", "lightgbm", "xgboost", "tabular_mlp"])
def test_model_fit_and_predict_finite(model_name, sample_data):
    X, y = sample_data
    model = get_model(model_name, seed=42)
    model.fit(X, y)
    assert model.is_fitted
    preds = model.predict(X)
    assert len(preds) == len(y)
    assert np.all(np.isfinite(preds)), f"Model {model_name} generated non-finite predictions!"
    assert preds.min() > 100.0 and preds.max() < 1200.0


def test_reproducibility_with_fixed_seed(sample_data):
    X, y = sample_data
    m1 = get_model("ridge", seed=42)
    m2 = get_model("ridge", seed=42)
    m1.fit(X, y)
    m2.fit(X, y)
    np.testing.assert_allclose(m1.predict(X), m2.predict(X))
