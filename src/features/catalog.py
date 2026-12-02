"""Feature availability and availability-timing metadata.

The catalogue is deliberately explicit: a feature is usable only if it is
collected before the exam and present in the edition being modelled. It also
documents year-specific availability and coding changes, which are easy to
miss when pooling microdata from different INEP releases.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from src.utils.constants import (
    DEMOGRAPHIC_FEATURES,
    PREDICTOR_FEATURES,
    QUESTIONNAIRE_FEATURES,
    SCHOOL_CONTEXT_FEATURES,
)

INDIVIDUAL_YEARS = [2018, 2020, 2021, 2022, 2023]
AGGREGATE_ONLY_YEARS = [2024, 2025]

FEATURE_TIMING: Dict[str, str] = {
    **{column: "registration/pre-exam" for column in DEMOGRAPHIC_FEATURES},
    **{column: "registration/pre-exam school context" for column in SCHOOL_CONTEXT_FEATURES},
    **{column: "pre-exam socioeconomic questionnaire" for column in QUESTIONNAIRE_FEATURES},
}

CODING_NOTES: Dict[str, str] = {
    "TP_ESTADO_CIVIL": (
        "2018 raw 0=Solteiro; 2020+ raw 0=Não informado. "
        "Harmonized to 0=unknown,1=single,2=married,3=divorced,4=widowed."
    ),
    "TP_ESCOLA": (
        "2018 raw 3=Exterior,4=Privada; 2020+ raw 3=Privada,4=Exterior. "
        "Harmonized to 1=not informed,2=public,3=private,4=exterior."
    ),
    "TP_ENSINO": "Missingness differs substantially across editions; missing is an explicit Unknown category.",
    "Q024": "Present in 2018-2023; absent from 2024/2025 PARTICIPANTES.",
    "Q025": "Present in 2018-2023; absent from 2024/2025 PARTICIPANTES.",
}


def feature_availability_table() -> pd.DataFrame:
    """Return a tidy table of feature availability by edition."""
    rows: List[Dict[str, Any]] = []
    for feature in PREDICTOR_FEATURES:
        row = {
            "feature": feature,
            "timing": FEATURE_TIMING.get(feature, "unknown"),
            "coding_note": CODING_NOTES.get(feature, ""),
        }
        for year in INDIVIDUAL_YEARS:
            row[str(year)] = "yes"
        for year in AGGREGATE_ONLY_YEARS:
            row[str(year)] = "no_individual_linkage"
        if feature in {"Q024", "Q025"}:
            row["2024"] = "absent"
            row["2025"] = "absent"
        rows.append(row)
    return pd.DataFrame(rows)


def availability_summary() -> Dict[str, Any]:
    return {
        "individual_years": INDIVIDUAL_YEARS,
        "aggregate_only_years": AGGREGATE_ONLY_YEARS,
        "n_predictors": len(PREDICTOR_FEATURES),
        "features": list(PREDICTOR_FEATURES),
        "coding_notes": CODING_NOTES,
        "timing": FEATURE_TIMING,
    }
