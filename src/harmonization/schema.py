"""Schema definitions, validation rules, and leakage guards for ENEM harmonization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

import numpy as np
import pandas as pd

from src.utils.constants import (
    ALL_RAW_FEATURES,
    DEMOGRAPHIC_FEATURES,
    GROUP_COLUMNS,
    PRIMARY_TARGET,
    QUESTIONNAIRE_FEATURES,
    SCHOOL_CONTEXT_FEATURES,
    SECONDARY_TARGET,
)

# Forbidden columns that represent post-exam data, answer keys, or test items.
LEAKAGE_COLUMNS: Set[str] = {
    "TX_RESPOSTAS_CN", "TX_RESPOSTAS_CH", "TX_RESPOSTAS_LC", "TX_RESPOSTAS_MT",
    "TX_GABARITO_CN", "TX_GABARITO_CH", "TX_GABARITO_LC", "TX_GABARITO_MT",
    "CO_PROVA_CN", "CO_PROVA_CH", "CO_PROVA_LC", "CO_PROVA_MT",
    "NU_NOTA_COMP1", "NU_NOTA_COMP2", "NU_NOTA_COMP3", "NU_NOTA_COMP4", "NU_NOTA_COMP5",
    "TP_STATUS_REDACAO", "NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC",
    "NU_NOTA_REDACAO", SECONDARY_TARGET, PRIMARY_TARGET,
}

# Any column with one of these prefixes is post-exam or answer-key content.
LEAKAGE_PREFIXES = ("TX_RESPOSTAS", "TX_GABARITO", "CO_PROVA", "NU_NOTA_COMP")

CORE_INDIVIDUAL_COLUMNS: List[str] = [
    "NU_INSCRICAO", "NU_ANO", "TP_FAIXA_ETARIA", "TP_SEXO",
    "TP_COR_RACA", "TP_ST_CONCLUSAO", "TP_ESCOLA", "TP_ENSINO",
    "SG_UF_PROVA", "Q001", "Q002", "Q006", "Q025", PRIMARY_TARGET,
]

OPTIONAL_INDIVIDUAL_COLUMNS: List[str] = [
    column for column in ALL_RAW_FEATURES if column not in CORE_INDIVIDUAL_COLUMNS
]


@dataclass
class HarmonizedRecordSchema:
    """Expected schema after harmonization."""

    identifier: str = "NU_INSCRICAO"
    year: str = "NU_ANO"
    demographic_features: List[str] = field(default_factory=lambda: list(DEMOGRAPHIC_FEATURES))
    school_context_features: List[str] = field(default_factory=lambda: list(SCHOOL_CONTEXT_FEATURES))
    questionnaire_features: List[str] = field(default_factory=lambda: list(QUESTIONNAIRE_FEATURES))
    derived_features: List[str] = field(default_factory=lambda: [
        "NO_REGIAO", "INCOME_TIER", "PARENTAL_EDU_TIER", "NO_COR_RACA",
        "NO_ESCOLA", "NO_DEPENDENCIA_ESC", "NO_LOCALIZACAO_ESC", "UF_PROVA",
    ])
    primary_target: str = PRIMARY_TARGET
    secondary_target: str = SECONDARY_TARGET

    def all_features(self) -> List[str]:
        return (
            self.demographic_features
            + self.school_context_features
            + self.questionnaire_features
            + self.derived_features
        )


def assert_no_data_leakage(features: List[str]) -> None:
    """Raise ValueError if any predictor belongs to the post-exam leakage set."""
    intersection = set(features).intersection(LEAKAGE_COLUMNS)
    prefixed = [name for name in features if name.startswith(LEAKAGE_PREFIXES)]
    if intersection or prefixed:
        raise ValueError(
            "CRITICAL DATA LEAKAGE DETECTED! Features contain post-exam "
            f"variables: {sorted(intersection) + prefixed}"
        )


def assert_valid_predictors(features: List[str]) -> None:
    """Validate that the predictor list contains only pre-exam raw fields."""
    assert_no_data_leakage(features)
    forbidden = set(features).intersection({PRIMARY_TARGET, SECONDARY_TARGET, *GROUP_COLUMNS})
    if forbidden:
        raise ValueError(
            "Derived/group or target columns must not be used as predictors: "
            f"{sorted(forbidden)}"
        )


def validate_raw_dataframe(
    df: pd.DataFrame,
    year: int,
    require_optional: bool = False,
) -> Dict[str, List[str]]:
    """Validate a raw/harmonized dataframe and return missing-column metadata.

    Raises a clear error for missing core columns. Optional year-specific
    columns are reported but do not abort the pipeline, because some editions
    legitimately omit them (for example, the 2024/2025 split files).
    """
    missing_core = [column for column in CORE_INDIVIDUAL_COLUMNS if column not in df.columns]
    if missing_core:
        raise ValueError(
            f"Year {year} is missing required columns {missing_core}. "
            "Check the INEP dictionary and the ingestion column mapping."
        )
    missing_optional = [
        column for column in OPTIONAL_INDIVIDUAL_COLUMNS if column not in df.columns
    ]
    if require_optional and missing_optional:
        raise ValueError(
            f"Year {year} is missing expected optional columns {missing_optional}."
        )

    target = pd.to_numeric(df[PRIMARY_TARGET], errors="coerce")
    if target.notna().sum() == 0:
        raise ValueError(f"Year {year} has no numeric {PRIMARY_TARGET} values.")

    duplicated = int(df["NU_INSCRICAO"].astype(str).duplicated().sum()) if len(df) else 0
    return {
        "missing_optional": missing_optional,
        "duplicated_ids": [str(duplicated)],
        "n_rows": [str(len(df))],
        "target_non_null": [str(int(target.notna().sum()))],
    }


def validate_harmonized_dataframe(df: pd.DataFrame, year: int) -> None:
    """Check the harmonized output contract before caching to Parquet."""
    required = [
        "NU_INSCRICAO", "NU_ANO", PRIMARY_TARGET, SECONDARY_TARGET,
        "NO_REGIAO", "INCOME_TIER", "PARENTAL_EDU_TIER",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Harmonized year {year} is missing columns: {missing}")

    if len(df) == 0:
        raise ValueError(f"Harmonized year {year} is empty after target filtering.")

    target = pd.to_numeric(df[PRIMARY_TARGET], errors="coerce")
    if target.isna().any() or (target <= 0).any():
        raise ValueError(f"Harmonized year {year} contains invalid target values.")

    if not pd.api.types.is_numeric_dtype(df[SECONDARY_TARGET]):
        raise ValueError(f"Harmonized year {year} secondary target is not numeric.")
