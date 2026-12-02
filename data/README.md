# Data Directory

This directory contains generated artifacts, not the raw INEP microdata.

- `processed/enem_<year>_<profile>.parquet` — harmonized modeling extract.
- `processed/enem_<year>_<profile>.meta.json` — schema version, sample size,
  seed, source path/size/mtime, extraction runtime.
- `processed/quality_<year>_<profile>.json` — missingness, group counts, target
  summary.
- `processed/aggregate_<year>_summary.json` — 2024/2025 aggregate-only summaries.
- `processed/aggregate_<year>_participants.parquet` — ID-free participant sample
  for the dashboard.
- `processed/aggregate_<year>_results.parquet` — ID-free results sample.
- `manifests/data_manifest.json` — official source page, local file sizes, and
  SHA-256 digests.

Raw microdata are expected in `microdados_enem_<year>/` next to the repository.
They are not redistributed. See `REPRODUCIBILITY.md`.
