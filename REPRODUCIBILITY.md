# Reproducibility Guide — ExamShift

## 1. Environment

- Python 3.11+ (the development environment used 3.15).
- CPU-only execution; no GPU is required.
- Main dependencies: `numpy`, `pandas`, `polars`, `pyarrow`, `duckdb`,
  `scikit-learn`, `lightgbm`, `xgboost`, `torch`, `streamlit`, `plotly`,
  `pytest`, `pyyaml`.
- Optional: `mlflow` (tracking), `optuna` (tuning backend), `openpyxl`
  (reading official dictionaries).

Install in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

If `optuna`, `mlflow`, or `openpyxl` are missing, the core pipeline still runs;
the corresponding optional features are skipped or fall back.

## 2. Data layout

The project expects the official INEP directories next to the repository:

```text
ExamShift/
├── microdados_enem_2018/DADOS/MICRODADOS_ENEM_2018.csv
├── microdados_enem_2020/DADOS/MICRODADOS_ENEM_2020.csv
├── microdados_enem_2021/DADOS/MICRODADOS_ENEM_2021.csv
├── microdados_enem_2022/DADOS/MICRODADOS_ENEM_2022.csv
├── microdados_enem_2023/DADOS/MICRODADOS_ENEM_2023.csv
├── microdados_enem_2024/DADOS/PARTICIPANTES_2024.csv
├── microdados_enem_2024/DADOS/RESULTADOS_2024.csv
├── microdados_enem_2025/DADOS/PARTICIPANTES_2025.csv
└── microdados_enem_2025/DADOS/RESULTADOS_2025.csv
```

2019 is not available in the local collection. Do not fabricate it.

### Manual import

1. Download the official archive from the INEP open-data page:
   <https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/enem>
2. Place it at `microdados_enem_<YEAR>.zip` or extract the CSV files into the
   layout above.
3. Register/validate it:

```bash
python scripts/download_data.py --year 2024 --archive /path/to/microdados_enem_2024.zip --extract
python scripts/download_data.py --check
```

The script records local SHA-256 digests in `data/manifests/data_manifest.json`.
It does not invent official checksums and does not bypass access controls.

### 2025 ZIP note

The local 2025 archive was checked with `unzip -t` (“No errors detected”). It
contains `PARTICIPANTES_2025.csv` and `RESULTADOS_2025.csv`. The project extracts
only those CSV members. The archive itself is not redistributed.

## 3. Profiles

| Profile | Rows per year | Intended use |
| :--- | ---: | :--- |
| `development` | 10,000 | fast pipeline checks and debugging |
| `research` | 50,000 | main reported experiments |
| `full` | 250,000 | scale check on a machine with enough memory |

Profiles are defined in `configs/base.yaml` and overridden by
`configs/development.yaml`, `configs/research.yaml`, and `configs/full.yaml`.

## 4. Commands

Run the complete research suite:

```bash
python scripts/run_experiments.py --profile research --experiment all
```

Run individual components:

```bash
python scripts/run_experiments.py --profile research --experiment a   # temporal
python scripts/run_experiments.py --profile research --experiment b   # geographic
python scripts/run_experiments.py --profile research --experiment c   # socioeconomic
python scripts/run_experiments.py --profile research --experiment d   # EARF ablation
python scripts/run_experiments.py --profile research --experiment shift
python scripts/run_experiments.py --profile research --experiment aggregate
python scripts/run_experiments.py --profile research --experiment summary
```

Large model batteries can be reduced for a smoke test:

```bash
python scripts/run_experiments.py \
  --profile development \
  --experiment a \
  --models mean,ridge,hist_gb
```

Enable MLflow:

```bash
python scripts/run_experiments.py --profile research --experiment all --mlflow
```

MLflow logs to `mlruns/` using a local file store. The pipeline never requires
a commercial tracking service.

Force re-extraction from raw CSV:

```bash
python scripts/run_experiments.py --profile research --experiment a --force
```

Allow synthetic fallback for an offline pipeline check:

```bash
python scripts/run_experiments.py --profile development --experiment a --allow-synthetic
```

Synthetic runs are labeled `synthetic_fallback` in every report and must not be
used for scientific claims.

## 5. Seeds and splits

- Global seed: 42 (`configs/base.yaml`).
- Data sampling seed: 42.
- Research temporal final protocol: seeds 42, 43, 44.
- Source calibration split: 15% of source rows, stratified by year and income.
- Model tuning: source-only validation; the most recent source year when at
  least two source years are available, otherwise a seeded 80/20 split.
- Target-year rows are never used for fitting, tuning, early stopping, or
  calibration.

## 6. Artifacts

| Artifact | Location |
| :--- | :--- |
| Harmonized extracts | `data/processed/enem_<year>_<profile>.parquet` |
| Extract metadata | `data/processed/enem_<year>_<profile>.meta.json` |
| Quality reports | `data/processed/quality_<year>_<profile>.json` |
| Aggregate 2024/2025 summaries | `data/processed/aggregate_<year>_summary.json` |
| Temporal report | `reports/experiment_a_temporal_<profile>.json` |
| Geographic report | `reports/experiment_b_geographical_<profile>.json` |
| Socioeconomic report | `reports/experiment_c_socioeconomic_<profile>.json` |
| EARF report | `reports/experiment_d_earf_ablation_<profile>.json` |
| Shift report | `reports/shift_analysis_<profile>.json` |
| Aggregate shift report | `reports/aggregate_shift_<profile>.json` |
| Summary | `reports/summary_<profile>.json` |
| Predictions | `reports/predictions/*.parquet` |
| Run log | `reports/run_log_<profile>.jsonl` |
| Data manifest | `data/manifests/data_manifest.json` |

Predictions retain candidate identifiers only for internal verification. The
dashboard does not display them.

## 7. Verification

```bash
python -m pytest tests/ -q
python scripts/verify_reports.py --profile research
python scripts/build_quality_report.py --profile research
```

The verification script recomputes reported MAE, RMSE, and R² from the saved
predictions and checks that temporal protocols are forward-looking. A failed
check exits with a non-zero status.

## 8. Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard reads only generated artifacts. If a report is missing it shows
the command needed to generate it; it never substitutes synthetic numbers.

## 9. Determinism caveats

- PyTorch CPU training is seeded, but some BLAS reductions may vary slightly
  across library versions. Report the package versions from the generated
  environment metadata.
- Tree libraries may use multithreaded reductions; use the same versions and
  thread count for exact reproducibility.
- The reservoir sample is deterministic for a fixed DuckDB version and seed.
- The data manifest records source file sizes and digests; if an official file
  is replaced, the extract cache is invalidated by path, size, or mtime.

## 10. Recorded execution cost (research profile)

- Main research suite wall time: **4,452.5 s** (~74 min) on 8 CPU cores,
  15 GiB RAM, CPU-only PyTorch.
- Corrected EARF rerun: **3,212.6 s** (~54 min).
- Main-suite peak process RSS: **3,189.47 MB** (recorded in
  `reports/run_metadata.json`; a later summary-only process reports a smaller
  RSS for itself).
- The main suite includes 50,000-candidate extracts, 8 baselines × 4 temporal
  protocols, 5 LORO folds, socioeconomic analysis, shift analysis, and
  aggregate 2024/2025 processing. Per-model and per-condition timings are in the
  JSON artifacts.

## 11. Machine-readable provenance

Every report includes:

- `config_fingerprint` (SHA-256 of the resolved YAML);
- `environment` (Python, platform, package versions, git commit);
- `data_source` (`real` or `synthetic_fallback`);
- `peak_rss_mb`;
- per-run seeds, tuning trials, and runtime.

This makes it possible to distinguish “code exists” from “experiment was run.”
