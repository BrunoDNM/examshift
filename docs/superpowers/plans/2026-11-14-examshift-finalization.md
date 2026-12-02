# ExamShift Finalization Implementation Plan

> **For agentic workers:** This plan is executed inline by the current agent. Steps use checkbox (`- [ ]`) syntax for tracking. The user explicitly requested autonomous execution, so the design gate is waived; decisions are recorded in `docs/DECISIONS.md`.

**Goal:** Turn the existing ExamShift prototype into a reproducible, scientifically honest ENEM distribution-shift study with real-data experiments, a validated EARF ablation, a data-driven dashboard, and complete documentation.

**Architecture:** Keep the existing modular Python package. Add a configuration layer, provenance/manifest records, year-aware schema validation, a leakage-safe feature catalog, tuning on source-only validation, explicit temporal/geographic/socioeconomic protocols, multi-seed statistical evaluation, shift detection, and a report-driven Streamlit dashboard. All numbers in docs/dashboard are generated from report artifacts.

**Tech Stack:** Python 3.15 (project floor 3.11), pandas/Polars/DuckDB, scikit-learn, LightGBM, XGBoost, PyTorch CPU, Streamlit/Plotly, pytest, optional MLflow/Optuna.

**Spec:** `README.md`, `METHODOLOGY.md`, and the user's project brief (in conversation).

## Global Constraints

- Primary target: `NU_NOTA_MT`; secondary target: mean of four objective scores.
- Strict pre-exam feature set only; no answer strings, booklet codes, or other exam scores in the primary task.
- Preprocessing, tuning, and calibration are fitted on training/source-validation data only. Target labels are never used for adaptation.
- Any use of unlabeled target covariates is labeled `transductive_unlabeled` and reported separately from `source_only`.
- Multiple seeds, bootstrap confidence intervals, paired tests, and Holm correction for model comparisons.
- 2024/2025 individual records cannot be linked between PARTICIPANTES and RESULTADOS; only aggregate analyses are permitted.
- Do not fabricate results or references. Missing data/experiments are documented as limitations.
- Samples: `development=10_000`, `research=50_000`, `full=250_000` per year (fixed reservoir seed).

---

### Task 1: Audit and baseline lock

**Files:** `reports/`, `tests/`, `pyproject.toml`, `.gitignore`

- [x] Run existing tests (18 passed).
- [x] Inspect raw ENEM editions and confirm real records.
- [x] Identify missing docs and overclaims.
- [x] Init git repository for provenance.

### Task 2: Data provenance and ingestion

**Files:** `configs/*.yaml`, `src/config.py`, `src/ingestion/manifest.py`, `src/ingestion/extractor.py`, `src/ingestion/aggregate.py`, `src/ingestion/quality.py`, `scripts/download_data.py`

- [ ] Add YAML config loading with profile/year/model settings.
- [ ] Add official source manifest, file sizes, local availability, and SHA-256 hashing.
- [ ] Support manual import and extraction of the official 2025 ZIP (read-only aggregate use).
- [ ] Add 2024/2025 aggregate loaders (participants marginals and results marginals; no linkage).
- [ ] Add data quality report (rows, missingness, ranges, duplicates, retention).
- [ ] Add year-specific schema validation with actionable errors.
- [ ] Cache key includes year/profile/sample size/feature schema version.

### Task 3: Harmonization and leakage-safe features

**Files:** `src/harmonization/schema.py`, `src/harmonization/harmonizer.py`, `src/utils/constants.py`, `src/features/catalog.py`, `src/preprocessing/preprocessor.py`, `tests/test_features.py`, `tests/test_harmonization.py`

- [ ] Version the feature schema; record feature availability by year.
- [ ] Add pre-exam school-context features available in 2018-2023 (`TP_DEPENDENCIA_ADM_ESC`, `TP_LOCALIZACAO_ESC`, `TP_SIT_FUNC_ESC`, `SG_UF_ESC`).
- [ ] Keep derived group columns out of the predictor matrix unless explicitly opted in.
- [ ] Fix missing-category handling and unknown-category encoding.
- [ ] Add tests for leakage, year differences, missing values, and unknown categories.

### Task 4: Models, tuning, and uncertainty

**Files:** `src/models/*.py`, `src/models/tuning.py`, `src/robustness/conformal.py`, `src/robustness/earf.py`, `tests/test_models.py`, `tests/test_earf.py`

- [ ] Add source-validation tuning with small model-specific grids and Optuna optional.
- [ ] Record effective hyperparameters and seeds per model.
- [ ] Implement group/marginal/weighted conformal calibration.
- [ ] Refactor EARF into explicit components and two access protocols.
- [ ] Add internal train/validation/calibration split with early stopping.
- [ ] Correct Group-DRO updates and document them.
- [ ] Test conformal coverage, EARF finite predictions, and determinism.

### Task 5: Experiment protocols and statistics

**Files:** `src/experiments/runner.py`, `src/experiments/protocols.py`, `src/experiments/tracking.py`, `src/evaluation/metrics.py`, `src/evaluation/statistics.py`, `scripts/run_experiments.py`, `tests/test_protocols.py`

- [ ] Implement expanding-window temporal protocols (2018→2020, 2018+2020→2021, ..., 2018-2022→2023).
- [ ] Implement LORO and per-UF evaluation.
- [ ] Implement income/parental-education/school/intersectional analysis with minimum group size.
- [ ] Implement EARF ablations with source-only vs transductive-unlabeled conditions and 3 seeds.
- [ ] Add cluster bootstrap CIs, paired Wilcoxon tests, effect sizes, and Holm correction.
- [ ] Save per-row predictions for verification and dashboard analyses.
- [ ] Record runtime, RSS, environment, package versions, and data hashes.
- [ ] Add MLflow logging (optional) and JSONL fallback.

### Task 6: Shift detection and 2024/2025 aggregate analysis

**Files:** `src/shift_detection/detector.py`, `src/experiments/shift.py`, `tests/test_shift.py`

- [ ] Add PSI, Wasserstein, KS, MMD, and domain-classifier AUC.
- [ ] Compute year-pair feature/target shift matrices.
- [ ] Analyze 2024/2025 aggregate score distributions and participant SES marginals.
- [ ] Relate shift magnitude to temporal degradation descriptively.

### Task 7: Dashboard

**Files:** `dashboard/app.py`, `dashboard/assets/style.css`, `dashboard/static_report.html`

- [ ] Rewrite dashboard to load only real report artifacts.
- [ ] Add all required sections with filtering and no hardcoded metrics.
- [ ] Show hypothesis status as observed/inconclusive/not tested.
- [ ] Add provenance, limitations, and data-quality panels.
- [ ] Smoke-test the Streamlit app headlessly.

### Task 8: Tests and verification

**Files:** `tests/*`, `scripts/verify_reports.py`

- [ ] Unit tests for metrics, statistics, conformal, shift, config, schema, protocols.
- [ ] Integration test on a small real sample.
- [ ] Verify all reported MAE/RMSE/R² values can be recomputed from saved predictions.
- [ ] Verify temporal split boundaries and no future-year leakage.
- [ ] Run the full test suite.

### Task 9: Scientific documentation

**Files:** `README.md`, `METHODOLOGY.md`, `LITERATURE_REVIEW.md`, `DATA_DICTIONARY.md`, `EXPERIMENT_LOG.md`, `LIMITATIONS.md`, `RESEARCH_PAPER.md`, `REPRODUCIBILITY.md`, `docs/DECISIONS.md`, `docs/AI_CONTRIBUTIONS.md`, `REFERENCES.bib`

- [ ] Replace overclaims with actual observed results and explicit uncertainty.
- [ ] Document 2019 absence, 2024/2025 non-linkage, and 2025 ZIP provenance.
- [ ] Verify literature references; add DOI/URL metadata.
- [ ] State that EARF is a composite framework unless the ablation supports a genuinely novel claim.
- [ ] Include limitations, negative results, and next steps for publication.

### Task 10: Final experiment runs

- [ ] Development profile smoke run (all protocols).
- [ ] Research profile main run (temporal, geographic, socioeconomic, EARF, shift).
- [ ] Optional full-profile scale check with reduced model set.
- [ ] Regenerate reports, docs tables, and dashboard checks.
- [ ] Final verification and summary report.
