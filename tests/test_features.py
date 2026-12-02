"""Tests for feature hygiene, coding harmonization, and preprocessing."""

import numpy as np
import pandas as pd
import pytest

from src.harmonization.harmonizer import ENEMHarmonizer
from src.harmonization.schema import assert_no_data_leakage, assert_valid_predictors
from src.ingestion.synthetic import generate_synthetic_enem_data
from src.preprocessing.preprocessor import ENEMPreprocessor
from src.utils.constants import (
    PREDICTOR_FEATURES,
    PRIMARY_TARGET,
    SECONDARY_TARGET,
)


def _raw_record(year: int, estado_civil: int, escola: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "NU_INSCRICAO": f"{year}000000001",
                "NU_ANO": year,
                "TP_FAIXA_ETARIA": 3,
                "TP_SEXO": "F",
                "TP_ESTADO_CIVIL": estado_civil,
                "TP_COR_RACA": 3,
                "TP_NACIONALIDADE": 1,
                "TP_ST_CONCLUSAO": 1,
                "TP_ANO_CONCLUIU": 1,
                "TP_ESCOLA": escola,
                "TP_ENSINO": 1,
                "SG_UF_PROVA": "SP",
                "SG_UF_ESC": "SP",
                "TP_DEPENDENCIA_ADM_ESC": 2,
                "TP_LOCALIZACAO_ESC": 1,
                "TP_SIT_FUNC_ESC": 1,
                "TP_LINGUA": 0,
                "Q001": "E", "Q002": "F", "Q003": "A", "Q004": "A",
                "Q005": 4, "Q006": "G", "Q008": "C", "Q010": "B",
                "Q022": "C", "Q024": "B", "Q025": "B",
                "NU_NOTA_CN": 500.0, "NU_NOTA_CH": 510.0,
                "NU_NOTA_LC": 520.0, "NU_NOTA_MT": 530.0,
                "NU_NOTA_REDACAO": 600.0,
            }
        ]
    )


def test_predictor_features_exclude_targets_and_other_scores():
    assert PRIMARY_TARGET not in PREDICTOR_FEATURES
    assert SECONDARY_TARGET not in PREDICTOR_FEATURES
    assert "NU_NOTA_CN" not in PREDICTOR_FEATURES
    assert "NU_NOTA_CH" not in PREDICTOR_FEATURES
    assert_no_data_leakage(PREDICTOR_FEATURES)
    assert_valid_predictors(PREDICTOR_FEATURES)


def test_valid_predictors_reject_group_columns():
    with pytest.raises(ValueError, match="group or target"):
        assert_valid_predictors(PREDICTOR_FEATURES + ["INCOME_TIER"])


def test_2018_and_2020_school_codes_are_harmonized():
    harmonizer = ENEMHarmonizer()
    raw_2018 = _raw_record(2018, estado_civil=0, escola=4)  # single, private
    raw_2020 = _raw_record(2020, estado_civil=1, escola=3)  # single, private
    h2018 = harmonizer.harmonize_pandas(raw_2018, 2018)
    h2020 = harmonizer.harmonize_pandas(raw_2020, 2020)
    assert h2018.loc[0, "TP_ESCOLA"] == 3
    assert h2020.loc[0, "TP_ESCOLA"] == 3
    assert h2018.loc[0, "NO_ESCOLA"] == "Privada"
    assert h2020.loc[0, "NO_ESCOLA"] == "Privada"
    assert h2018.loc[0, "TP_ESTADO_CIVIL"] == 1
    assert h2020.loc[0, "TP_ESTADO_CIVIL"] == 1
    assert h2018.loc[0, "NO_ESTADO_CIVIL"] == "Solteiro"


def test_2018_exterior_school_code_is_not_private():
    harmonizer = ENEMHarmonizer()
    raw = _raw_record(2018, estado_civil=0, escola=3)
    harmonized = harmonizer.harmonize_pandas(raw, 2018)
    assert harmonized.loc[0, "NO_ESCOLA"] == "Exterior"


def test_preprocessor_handles_unknown_category_and_missing_numeric():
    train = generate_synthetic_enem_data(300, year=2023)
    test = generate_synthetic_enem_data(40, year=2022)
    test.loc[0, "SG_UF_PROVA"] = "ZZ"
    test.loc[1, "Q005"] = np.nan
    for strategy in ("ordinal", "onehot"):
        preprocessor = ENEMPreprocessor(
            encode_strategy=strategy,
            scale_numeric=strategy == "onehot",
        )
        preprocessor.fit(train)
        transformed = preprocessor.transform(test)
        assert transformed.shape[0] == len(test)
        assert np.isfinite(transformed).all()
        assert transformed.dtype == np.float32


def test_preprocessor_rejects_missing_fitted_column():
    train = generate_synthetic_enem_data(200, year=2023)
    test = generate_synthetic_enem_data(20, year=2022).drop(columns=["SG_UF_ESC"])
    preprocessor = ENEMPreprocessor(encode_strategy="ordinal")
    preprocessor.fit(train)
    with pytest.raises(ValueError, match="missing fitted predictor columns"):
        preprocessor.transform(test)
