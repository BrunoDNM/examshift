"""Data harmonizer for cross-edition ENEM microdata.

The harmonizer is intentionally explicit about year-specific availability.
It validates the raw contract, derives analysis groups, and records
transformation statistics. It does not silently invent columns that an
edition does not provide; missing optional fields become ``Unknown`` and are
listed in the returned statistics.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import polars as pl

from src.harmonization.schema import (
    assert_no_data_leakage,
    validate_harmonized_dataframe,
    validate_raw_dataframe,
)
from src.utils.constants import (
    ALL_RAW_FEATURES,
    ESTADO_CIVIL_2018_TO_HARMONIZED,
    ESTADO_CIVIL_MAPPING,
    INCOME_TIERS,
    PARENTAL_EDU_TIERS,
    PRIMARY_TARGET,
    RACE_MAPPING,
    SCHOOL_DEPENDENCY_MAPPING,
    SCHOOL_LOCATION_MAPPING,
    SCHOOL_STATUS_MAPPING,
    SCHOOL_TYPE_2018_TO_HARMONIZED,
    SCHOOL_TYPE_MAPPING,
    SECONDARY_TARGET,
    UF_TO_REGION,
)
from src.utils.logger import get_logger

logger = get_logger("harmonizer")


class ENEMHarmonizer:
    """Harmonizes raw ENEM data from different editions into a standard schema."""

    def __init__(self) -> None:
        self.stats: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _ensure_column(df: pl.DataFrame, name: str, dtype: pl.DataType | None = None) -> pl.DataFrame:
        if name in df.columns:
            return df
        return df.with_columns(pl.lit(None, dtype=dtype).alias(name))

    @staticmethod
    def _normalise_strings(df: pl.DataFrame) -> pl.DataFrame:
        string_columns = [name for name, dtype in zip(df.columns, df.dtypes) if dtype == pl.String]
        if not string_columns:
            return df
        return df.with_columns(
            [pl.col(name).str.strip_chars().str.to_uppercase().alias(name) for name in string_columns]
        )

    @staticmethod
    def _mapped_int(
        df: pl.DataFrame,
        column: str,
        mapping: Dict[int, str],
        output: str,
        default: str = "Unknown",
    ) -> pl.DataFrame:
        """Map an integer-coded column, tolerating nulls and unknown codes."""
        if column not in df.columns:
            return df.with_columns(pl.lit(default).alias(output))
        return df.with_columns(
            pl.col(column)
            .cast(pl.Int64, strict=False)
            .replace_strict(mapping, default=default)
            .alias(output)
        )

    # ------------------------------------------------------------------
    # main API
    # ------------------------------------------------------------------
    def harmonize_polars(self, df: pl.DataFrame, year: int) -> pl.DataFrame:
        """Harmonize a Polars dataframe extracted from an ENEM edition."""
        initial_count = len(df)
        logger.info("Harmonizing %s raw records for year %s...", f"{initial_count:,}", year)

        if "NU_ANO" not in df.columns:
            df = df.with_columns(pl.lit(year, dtype=pl.Int32).alias("NU_ANO"))

        # 1. Normalize strings and numeric codes.
        df = self._normalise_strings(df)
        for column in (
            "NU_ANO", "TP_FAIXA_ETARIA", "TP_ESTADO_CIVIL", "TP_COR_RACA",
            "TP_NACIONALIDADE", "TP_ST_CONCLUSAO", "TP_ANO_CONCLUIU",
            "TP_ESCOLA", "TP_ENSINO", "TP_LINGUA", "Q005",
            "TP_DEPENDENCIA_ADM_ESC", "TP_LOCALIZACAO_ESC", "TP_SIT_FUNC_ESC",
        ):
            if column in df.columns:
                df = df.with_columns(pl.col(column).cast(pl.Int64, strict=False).alias(column))

        for column in (PRIMARY_TARGET, "NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_REDACAO"):
            if column in df.columns:
                df = df.with_columns(pl.col(column).cast(pl.Float64, strict=False).alias(column))

        # 1b. Harmonize raw coding changes discovered in the official dictionaries.
        # 2018 uses 0=Solteiro for TP_ESTADO_CIVIL and 3=Exterior/4=Privada for TP_ESCOLA.
        if year <= 2018:
            df = df.with_columns(
                pl.col("TP_ESTADO_CIVIL")
                .cast(pl.Int64, strict=False)
                .fill_null(-1)
                .replace_strict(ESTADO_CIVIL_2018_TO_HARMONIZED, default=0)
                .alias("TP_ESTADO_CIVIL"),
                pl.col("TP_ESCOLA")
                .cast(pl.Int64, strict=False)
                .fill_null(-1)
                .replace_strict(SCHOOL_TYPE_2018_TO_HARMONIZED, default=1)
                .alias("TP_ESCOLA"),
            )
        else:
            df = df.with_columns(
                pl.col("TP_ESTADO_CIVIL").cast(pl.Int64, strict=False).fill_null(0).alias("TP_ESTADO_CIVIL"),
                pl.col("TP_ESCOLA").cast(pl.Int64, strict=False).fill_null(1).alias("TP_ESCOLA"),
            )

        # 2. Ensure optional columns exist for uniform downstream processing.
        for column in ("SG_UF_PROVA", "SG_UF_ESC"):
            df = self._ensure_column(df, column, pl.String)
        for column in ("Q001", "Q002", "Q003", "Q004", "Q006", "Q008", "Q010", "Q022", "Q024", "Q025"):
            df = self._ensure_column(df, column, pl.String)

        # 3. Derive geography.
        df = df.with_columns(
            pl.col("SG_UF_PROVA").replace_strict(UF_TO_REGION, default="Outro").alias("NO_REGIAO"),
            pl.col("SG_UF_PROVA").alias("UF_PROVA"),
        )

        # 4. Derive socioeconomic groups.
        df = df.with_columns(
            pl.col("Q006").replace_strict(INCOME_TIERS, default="Unknown").alias("INCOME_TIER")
        )
        q001_tier = pl.col("Q001").replace_strict(PARENTAL_EDU_TIERS, default="Unknown")
        q002_tier = pl.col("Q002").replace_strict(PARENTAL_EDU_TIERS, default="Unknown")
        df = df.with_columns(
            pl.when((q001_tier == "High") | (q002_tier == "High"))
            .then(pl.lit("High"))
            .when((q001_tier == "Medium") | (q002_tier == "Medium"))
            .then(pl.lit("Medium"))
            .when((q001_tier == "Low") | (q002_tier == "Low"))
            .then(pl.lit("Low"))
            .otherwise(pl.lit("Unknown"))
            .alias("PARENTAL_EDU_TIER")
        )

        # 5. Derive readable demographic / school labels.
        df = self._mapped_int(df, "TP_ESTADO_CIVIL", ESTADO_CIVIL_MAPPING, "NO_ESTADO_CIVIL", "Unknown")
        df = self._mapped_int(df, "TP_COR_RACA", RACE_MAPPING, "NO_COR_RACA", "Não declarado")
        df = self._mapped_int(df, "TP_ESCOLA", SCHOOL_TYPE_MAPPING, "NO_ESCOLA", "Não informado")
        df = self._mapped_int(
            df, "TP_DEPENDENCIA_ADM_ESC", SCHOOL_DEPENDENCY_MAPPING, "NO_DEPENDENCIA_ESC", "Unknown"
        )
        df = self._mapped_int(
            df, "TP_LOCALIZACAO_ESC", SCHOOL_LOCATION_MAPPING, "NO_LOCALIZACAO_ESC", "Unknown"
        )
        df = self._mapped_int(
            df, "TP_SIT_FUNC_ESC", SCHOOL_STATUS_MAPPING, "NO_SIT_FUNC_ESC", "Unknown"
        )

        # 6. Secondary target: mean of the four objective tests when available.
        objective = ["NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", PRIMARY_TARGET]
        if all(column in df.columns for column in objective):
            df = df.with_columns(
                ((pl.col("NU_NOTA_CN") + pl.col("NU_NOTA_CH") + pl.col("NU_NOTA_LC") + pl.col(PRIMARY_TARGET)) / 4.0)
                .alias(SECONDARY_TARGET)
            )
        else:
            df = df.with_columns(pl.col(PRIMARY_TARGET).alias(SECONDARY_TARGET))

        # 7. Retain candidates with a valid primary target.
        df = df.filter(
            pl.col(PRIMARY_TARGET).is_not_null() & (pl.col(PRIMARY_TARGET) > 0.0)
        )

        final_count = len(df)
        dropped_count = initial_count - final_count
        missing_optional = [column for column in ALL_RAW_FEATURES if column not in df.columns]
        self.stats[str(year)] = {
            "initial_rows": initial_count,
            "final_rows": final_count,
            "dropped_invalid_target": dropped_count,
            "retention_rate": final_count / initial_count if initial_count > 0 else 0.0,
            "missing_optional": missing_optional,
            "regions": {
                str(key): int(value)
                for key, value in df["NO_REGIAO"].value_counts().iter_rows()
            }
            if "NO_REGIAO" in df.columns
            else {},
        }

        logger.info(
            "Year %s harmonized: %s valid records retained (%s dropped, %.1f%%).",
            year, f"{final_count:,}", f"{dropped_count:,}",
            100.0 * final_count / initial_count if initial_count else 0.0,
        )
        return df

    def harmonize_pandas(self, df: pd.DataFrame, year: int) -> pd.DataFrame:
        """Harmonize a pandas dataframe and run the output contract checks."""
        validate_raw_dataframe(df, year)
        assert_no_data_leakage([column for column in df.columns if column in ALL_RAW_FEATURES])
        pl_df = pl.from_pandas(df)
        harmonized_pl = self.harmonize_polars(pl_df, year)
        harmonized = harmonized_pl.to_pandas()
        validate_harmonized_dataframe(harmonized, year)
        return harmonized
