"""High-performance extraction and Parquet conversion for ENEM microdata.

Individual-level modelling is restricted to editions 2018-2023, which contain
pre-exam socioeconomic fields and scores in the same record. The 2024/2025
releases split PARTICIPANTES and RESULTADOS and deliberately provide no valid
individual key; those editions are processed only as aggregate distributions.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import pandas as pd

from src.harmonization.harmonizer import ENEMHarmonizer
from src.ingestion.manifest import (
    AGGREGATE_ONLY_YEARS,
    INDIVIDUAL_YEARS,
    discover_edition,
    extract_zip_members,
)
from src.ingestion.quality import compute_quality_report
from src.ingestion.synthetic import generate_synthetic_enem_data
from src.utils.constants import (
    ALL_RAW_FEATURES,
    PRIMARY_TARGET,
    PROFILES,
    RANDOM_SEED,
    SCHEMA_VERSION,
)
from src.utils.logger import get_logger

logger = get_logger("extractor")

# Explicit CSV projection. Reading only these columns keeps memory bounded
# even on the 2-3 GB monolithic files.
RAW_COLUMN_TYPES: Dict[str, str] = {
    "NU_INSCRICAO": "VARCHAR",
    "NU_ANO": "INTEGER",
    "TP_FAIXA_ETARIA": "INTEGER",
    "TP_SEXO": "VARCHAR",
    "TP_ESTADO_CIVIL": "INTEGER",
    "TP_COR_RACA": "INTEGER",
    "TP_NACIONALIDADE": "INTEGER",
    "TP_ST_CONCLUSAO": "INTEGER",
    "TP_ANO_CONCLUIU": "INTEGER",
    "TP_ESCOLA": "INTEGER",
    "TP_ENSINO": "INTEGER",
    "IN_TREINEIRO": "INTEGER",
    "SG_UF_PROVA": "VARCHAR",
    "SG_UF_ESC": "VARCHAR",
    "TP_DEPENDENCIA_ADM_ESC": "INTEGER",
    "TP_LOCALIZACAO_ESC": "INTEGER",
    "TP_SIT_FUNC_ESC": "INTEGER",
    "TP_PRESENCA_MT": "INTEGER",
    "TP_LINGUA": "INTEGER",
    "Q001": "VARCHAR", "Q002": "VARCHAR", "Q003": "VARCHAR", "Q004": "VARCHAR",
    "Q005": "INTEGER", "Q006": "VARCHAR", "Q008": "VARCHAR", "Q010": "VARCHAR",
    "Q022": "VARCHAR", "Q024": "VARCHAR", "Q025": "VARCHAR",
    "NU_NOTA_CN": "DOUBLE", "NU_NOTA_CH": "DOUBLE", "NU_NOTA_LC": "DOUBLE",
    "NU_NOTA_MT": "DOUBLE", "NU_NOTA_REDACAO": "DOUBLE",
}


def _csv_columns(path: Path) -> List[str]:
    """Read only the header line of a semicolon-delimited CSV."""
    with path.open("r", encoding="latin-1", errors="replace") as handle:
        header = handle.readline().strip().lstrip("\ufeff")
    return [part.strip() for part in header.split(";")]


class ENEMExtractor:
    """Extracts, filters, samples, harmonizes, and converts ENEM data to Parquet."""

    def __init__(
        self,
        raw_base_dir: str = ".",
        output_dir: str = "data/processed",
        manifests_dir: str = "data/manifests",
        threads: int = 4,
        memory_limit: str = "4GB",
    ) -> None:
        self.raw_base_dir = Path(raw_base_dir)
        self.output_dir = Path(output_dir)
        self.manifests_dir = Path(manifests_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.manifests_dir.mkdir(parents=True, exist_ok=True)
        self.harmonizer = ENEMHarmonizer()
        self.threads = threads
        self.memory_limit = memory_limit

    # ------------------------------------------------------------------
    # path / cache helpers
    # ------------------------------------------------------------------
    def get_raw_csv_path(self, year: int) -> Optional[Path]:
        edition = discover_edition(
            year, raw_dir=self.raw_base_dir, manifests_dir=self.manifests_dir, hash_files=False
        )
        if edition.status == "available" and edition.files:
            return Path(edition.files[0])
        return None

    def _cache_paths(self, year: int, profile: str) -> tuple[Path, Path]:
        return (
            self.output_dir / f"enem_{year}_{profile}.parquet",
            self.output_dir / f"enem_{year}_{profile}.meta.json",
        )

    def _cache_is_valid(
        self,
        parquet_path: Path,
        meta_path: Path,
        year: int,
        profile: str,
        sample_size: int,
    ) -> bool:
        if not parquet_path.exists() or not meta_path.exists():
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        source = self.get_raw_csv_path(year)
        return (
            meta.get("schema_version") == SCHEMA_VERSION
            and meta.get("profile") == profile
            and int(meta.get("sample_size", -1)) == int(sample_size)
            and meta.get("sample_seed") == RANDOM_SEED
            and source is not None
            and meta.get("source_path") == str(source)
            and meta.get("source_size") == source.stat().st_size
            and meta.get("source_mtime") == source.stat().st_mtime
        )

    def _connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect()
        con.execute(f"PRAGMA threads={self.threads}")
        con.execute(f"SET memory_limit='{self.memory_limit}'")
        return con

    # ------------------------------------------------------------------
    # individual editions
    # ------------------------------------------------------------------
    def extract_year(
        self,
        year: int,
        profile: str = "research",
        sample_size: Optional[int] = None,
        force_recompute: bool = False,
        use_synthetic_fallback: bool = False,
    ) -> pd.DataFrame:
        """Extract and harmonize one individual-level ENEM edition.

        Parameters
        ----------
        year:
            Edition year (2018, 2020-2023).
        profile:
            development / research / full. Controls the default sample size.
        sample_size:
            Explicit sample size override. Cached metadata includes it.
        force_recompute:
            Ignore a valid cache.
        use_synthetic_fallback:
            If true and the raw file is absent, generate synthetic data for
            tests/demos. The returned dataframe carries a ``synthetic`` flag
            in metadata; scientific reports must check it.
        """
        if year not in INDIVIDUAL_YEARS:
            raise ValueError(
                f"Year {year} is not an individual-level edition. "
                f"Available: {sorted(INDIVIDUAL_YEARS)}. "
                "2024/2025 are aggregate-only."
            )
        n_samples = int(sample_size if sample_size is not None else PROFILES.get(profile, 50_000))
        parquet_path, meta_path = self._cache_paths(year, profile)

        if not force_recompute and self._cache_is_valid(parquet_path, meta_path, year, profile, n_samples):
            logger.info("Loading cached harmonized dataset from %s...", parquet_path)
            return pd.read_parquet(parquet_path)

        raw_csv = self.get_raw_csv_path(year)
        if raw_csv is None or not raw_csv.exists():
            if not use_synthetic_fallback:
                raise FileNotFoundError(
                    f"Raw microdata for {year} not found. Place the official INEP "
                    f"file at microdados_enem_{year}/DADOS/MICRODADOS_ENEM_{year}.csv "
                    "or use --allow-synthetic for a pipeline smoke test."
                )
            logger.warning("Raw microdata for %s not found; using synthetic fallback.", year)
            df = generate_synthetic_enem_data(n_samples=n_samples, year=year, seed=RANDOM_SEED)
            df.to_parquet(parquet_path, index=False)
            meta_path.write_text(
                json.dumps(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "profile": profile,
                        "sample_size": n_samples,
                        "sample_seed": RANDOM_SEED,
                        "year": year,
                        "synthetic": True,
                        "note": "Synthetic fallback, not suitable for scientific claims.",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            return df

        logger.info(
            "Extracting real ENEM microdata from %s (target n=%s)...",
            raw_csv, f"{n_samples:,}",
        )
        t0 = time.time()
        con = self._connect()
        available = set(_csv_columns(raw_csv))
        required = {"NU_INSCRICAO", "TP_PRESENCA_MT", "IN_TREINEIRO", PRIMARY_TARGET}
        missing_required = required - available
        if missing_required:
            raise ValueError(
                f"Year {year} raw file is missing required columns {sorted(missing_required)}."
            )

        # DuckDB's `columns=` argument requires the complete CSV schema, so we
        # read the file and project only the needed fields in the SELECT. This
        # keeps the materialized result small and avoids maintaining 76 columns.
        select_exprs = []
        for name, dtype in RAW_COLUMN_TYPES.items():
            if name not in available:
                continue
            if name == "NU_INSCRICAO":
                select_exprs.append(f"CAST({name} AS VARCHAR) AS {name}")
            else:
                select_exprs.append(f"TRY_CAST({name} AS {dtype}) AS {name}")

        sample_clause = f"USING SAMPLE {n_samples} (reservoir, {RANDOM_SEED})"
        query = f"""
        WITH raw AS (
            SELECT *
            FROM read_csv(
                '{raw_csv}',
                delim=';',
                header=true,
                encoding='latin-1',
                max_line_size=20971520,
                ignore_errors=true
            )
        ),
        filtered AS (
            SELECT {', '.join(select_exprs)}
            FROM raw
            WHERE TRY_CAST(TP_PRESENCA_MT AS INTEGER) = 1
              AND TRY_CAST(IN_TREINEIRO AS INTEGER) = 0
              AND TRY_CAST({PRIMARY_TARGET} AS DOUBLE) IS NOT NULL
              AND TRY_CAST({PRIMARY_TARGET} AS DOUBLE) > 0
        )
        SELECT * FROM filtered
        {sample_clause}
        """
        try:
            raw_df = con.execute(query).df()
        finally:
            con.close()

        harmonized = self.harmonizer.harmonize_pandas(raw_df, year)
        harmonized.to_parquet(parquet_path, index=False)

        quality = compute_quality_report(harmonized, year)
        (self.output_dir / f"quality_{year}_{profile}.json").write_text(
            json.dumps(quality, indent=2), encoding="utf-8"
        )
        meta = {
            "schema_version": SCHEMA_VERSION,
            "profile": profile,
            "sample_size": n_samples,
            "sample_seed": RANDOM_SEED,
            "year": year,
            "rows": int(len(harmonized)),
            "synthetic": False,
            "source_path": str(raw_csv),
            "source_size": raw_csv.stat().st_size,
            "source_mtime": raw_csv.stat().st_mtime,
            "elapsed_sec": round(time.time() - t0, 3),
            "columns": list(harmonized.columns),
            "features": list(ALL_RAW_FEATURES),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.info(
            "Processed %s records for %s in %.2fs; saved %s.",
            f"{len(harmonized):,}", year, time.time() - t0, parquet_path,
        )
        return harmonized

    def extract_all_years(
        self,
        years: Optional[List[int]] = None,
        profile: str = "research",
        force_recompute: bool = False,
    ) -> Dict[int, pd.DataFrame]:
        years = years or list(INDIVIDUAL_YEARS)
        return {
            year: self.extract_year(year, profile=profile, force_recompute=force_recompute)
            for year in years
        }

    # ------------------------------------------------------------------
    # 2024/2025 aggregate-only editions
    # ------------------------------------------------------------------
    def _ensure_aggregate_files(self, year: int) -> tuple[Path, Path]:
        edition = discover_edition(
            year, raw_dir=self.raw_base_dir, manifests_dir=self.manifests_dir, hash_files=False
        )
        if edition.status == "available_aggregate_only":
            files = [Path(path) for path in edition.files]
            participants = next(path for path in files if path.name.startswith("PARTICIPANTES"))
            results = next(path for path in files if path.name.startswith("RESULTADOS"))
            return participants, results
        if edition.status == "archive_available":
            archive = Path(edition.files[0])
            extract_zip_members(archive, year, raw_dir=self.raw_base_dir)
            return self._ensure_aggregate_files(year)
        raise FileNotFoundError(
            f"2024/2025 aggregate files for {year} are unavailable. "
            "Download the official ZIP and extract PARTICIPANTES/RESULTADOS."
        )

    def extract_aggregate_year(self, year: int, sample_size: int = 50_000) -> Dict[str, Any]:
        """Compute aggregate distributions for a split-file edition.

        This method never joins PARTICIPANTES and RESULTADOS. It returns
        marginal summaries and small, ID-free samples for the dashboard.
        """
        if year not in AGGREGATE_ONLY_YEARS:
            raise ValueError(f"Year {year} is not an aggregate-only edition.")
        participants_path, results_path = self._ensure_aggregate_files(year)
        t0 = time.time()
        con = self._connect()

        participant_cols = set(_csv_columns(participants_path))
        result_cols = set(_csv_columns(results_path))
        participant_select = [
            column for column in [
                "NU_ANO", "TP_FAIXA_ETARIA", "TP_SEXO", "TP_COR_RACA",
                "TP_ST_CONCLUSAO", "TP_ENSINO", "SG_UF_PROVA",
                "Q001", "Q002", "Q003", "Q004", "Q005", "Q006", "Q007",
                "Q008", "Q009", "Q010", "Q011", "Q012", "Q013", "Q014",
                "Q015", "Q016", "Q017", "Q018", "Q019", "Q020", "Q021",
                "Q022", "Q023",
            ] if column in participant_cols
        ]
        result_select = [
            column for column in [
                "NU_ANO", "SG_UF_PROVA", "TP_PRESENCA_MT",
                "NU_NOTA_MT", "NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC",
                "NU_NOTA_REDACAO", "TP_DEPENDENCIA_ADM_ESC",
                "TP_LOCALIZACAO_ESC", "TP_SIT_FUNC_ESC", "SG_UF_ESC",
            ] if column in result_cols
        ]

        participant_df = con.execute(
            f"""
            SELECT {', '.join(participant_select)}
            FROM read_csv('{participants_path}', delim=';', header=true,
                          encoding='latin-1', max_line_size=20971520, ignore_errors=true)
            USING SAMPLE {sample_size} (reservoir, {RANDOM_SEED})
            """
        ).df()
        result_df = con.execute(
            f"""
            SELECT {', '.join(result_select)}
            FROM read_csv('{results_path}', delim=';', header=true,
                          encoding='latin-1', max_line_size=20971520, ignore_errors=true)
            USING SAMPLE {sample_size} (reservoir, {RANDOM_SEED})
            """
        ).df()

        # Aggregate statistics are computed on the full file, not the sample.
        participant_summary: Dict[str, Any] = {}
        for column in [c for c in ["TP_SEXO", "TP_COR_RACA", "SG_UF_PROVA", "Q006", "Q001", "Q002"] if c in participant_cols]:
            rows = con.execute(
                f"""
                SELECT {column} AS value, COUNT(*) AS n
                FROM read_csv('{participants_path}', delim=';', header=true,
                              encoding='latin-1', max_line_size=20971520, ignore_errors=true)
                GROUP BY {column}
                ORDER BY n DESC
                LIMIT 50
                """
            ).fetchall()
            participant_summary[column] = {str(value): int(n) for value, n in rows}

        result_summary: Dict[str, Any] = {}
        for column in [c for c in ["NU_NOTA_MT", "NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_REDACAO"] if c in result_cols]:
            row = con.execute(
                f"""
                SELECT COUNT({column}) AS n,
                       AVG(TRY_CAST({column} AS DOUBLE)) AS mean,
                       STDDEV_SAMP(TRY_CAST({column} AS DOUBLE)) AS std,
                       MIN(TRY_CAST({column} AS DOUBLE)) AS min,
                       MAX(TRY_CAST({column} AS DOUBLE)) AS max,
                       QUANTILE_CONT(TRY_CAST({column} AS DOUBLE), 0.05) AS p05,
                       QUANTILE_CONT(TRY_CAST({column} AS DOUBLE), 0.25) AS p25,
                       QUANTILE_CONT(TRY_CAST({column} AS DOUBLE), 0.50) AS p50,
                       QUANTILE_CONT(TRY_CAST({column} AS DOUBLE), 0.75) AS p75,
                       QUANTILE_CONT(TRY_CAST({column} AS DOUBLE), 0.95) AS p95
                FROM read_csv('{results_path}', delim=';', header=true,
                              encoding='latin-1', max_line_size=20971520, ignore_errors=true)
                WHERE TRY_CAST({column} AS DOUBLE) > 0
                """
            ).fetchone()
            result_summary[column] = {
                key: (round(float(value), 3) if value is not None else None)
                for key, value in zip(
                    ["n", "mean", "std", "min", "max", "p05", "p25", "p50", "p75", "p95"], row
                )
            }

        by_region = {}
        if "SG_UF_PROVA" in result_cols and "NU_NOTA_MT" in result_cols:
            rows = con.execute(
                f"""
                SELECT SG_UF_PROVA AS uf, COUNT(*) AS n,
                       AVG(TRY_CAST(NU_NOTA_MT AS DOUBLE)) AS mean_mt
                FROM read_csv('{results_path}', delim=';', header=true,
                              encoding='latin-1', max_line_size=20971520, ignore_errors=true)
                WHERE TRY_CAST(NU_NOTA_MT AS DOUBLE) > 0
                GROUP BY SG_UF_PROVA
                ORDER BY mean_mt DESC
                """
            ).fetchall()
            by_region = {
                str(uf): {"n": int(n), "mean_mt": round(float(mean_mt), 3)}
                for uf, n, mean_mt in rows
            }

        con.close()
        output = {
            "year": year,
            "linkage": "none",
            "reason": (
                "PARTICIPANTES uses NU_INSCRICAO; RESULTADOS uses NU_SEQUENCIAL. "
                "INEP states the two bases cannot be linked at the individual level."
            ),
            "participants_rows_sampled": int(len(participant_df)),
            "results_rows_sampled": int(len(result_df)),
            "participant_marginals": participant_summary,
            "result_summary": result_summary,
            "result_by_uf": by_region,
            "elapsed_sec": round(time.time() - t0, 3),
        }
        (self.output_dir / f"aggregate_{year}_summary.json").write_text(
            json.dumps(output, indent=2), encoding="utf-8"
        )
        participant_df.to_parquet(self.output_dir / f"aggregate_{year}_participants.parquet", index=False)
        result_df.to_parquet(self.output_dir / f"aggregate_{year}_results.parquet", index=False)
        logger.info("Aggregate analysis for %s complete: %s", year, self.output_dir)
        return output
