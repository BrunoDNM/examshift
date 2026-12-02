"""Tests for temporal splits and source-only validation protocols."""

import numpy as np
import pandas as pd

from src.config import load_config
from src.experiments.protocols import (
    group_mean_baseline,
    source_calibration_split,
    temporal_protocols,
    tuning_split,
)
from src.utils.constants import PRIMARY_TARGET


def test_temporal_protocols_are_forward_looking():
    protocols = temporal_protocols(load_config("configs/base.yaml"))
    assert len(protocols) == 4
    for protocol in protocols:
        assert max(protocol.train_years) < protocol.test_year


def test_source_calibration_split_is_disjoint_and_stratified():
    df = pd.DataFrame(
        {
            "NU_ANO": [2018] * 100 + [2020] * 100,
            "INCOME_TIER": ["Low", "High"] * 100,
            PRIMARY_TARGET: np.arange(200, dtype=float),
        }
    )
    train, calibration = source_calibration_split(df, calibration_fraction=0.2, seed=42)
    assert len(train) == 160
    assert len(calibration) == 40
    assert set(train[PRIMARY_TARGET]).isdisjoint(set(calibration[PRIMARY_TARGET]))
    assert set(train["NU_ANO"]) == {2018, 2020}


def test_tuning_split_uses_latest_source_year():
    df = pd.DataFrame(
        {
            "NU_ANO": [2018] * 600 + [2020] * 600,
            "INCOME_TIER": ["Low", "High"] * 600,
            PRIMARY_TARGET: np.arange(1200, dtype=float),
        }
    )
    train, validation = tuning_split(df, seed=42)
    assert set(train["NU_ANO"]) == {2018}
    assert set(validation["NU_ANO"]) == {2020}


def test_group_mean_baseline_uses_source_only():
    train = pd.DataFrame(
        {
            "INCOME_TIER": ["Low", "Low", "High", "High"],
            PRIMARY_TARGET: [400.0, 500.0, 700.0, 900.0],
        }
    )
    test = pd.DataFrame({"INCOME_TIER": ["Low", "High", "Unknown"]})
    baseline = group_mean_baseline(train, test, "INCOME_TIER")
    assert baseline[0] == 450.0
    assert baseline[1] == 800.0
    assert baseline[2] == 625.0
