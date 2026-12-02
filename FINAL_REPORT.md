# ExamShift — Final Execution Report

This report documents what was actually implemented, what data were processed,
which experiments ran, and what the measured results were. It is generated from
the repository artifacts; the numeric values below come from the research
profile reports. No value is simulated. The EARF section is updated after the
final EARF rerun; until then it reflects the run recorded in
`reports/experiment_d_earf_ablation_research.json`.

## 1. Components implemented

- Configuration layer (`configs/`, `src/config.py`) with development, research,
  and full profiles, deep `extends` merging, validation, and config fingerprints.
- Data manifest with official source page, local file sizes, SHA-256 digests,
  manual-import support, and ZIP extraction (`src/ingestion/manifest.py`,
  `scripts/download_data.py`).
- DuckDB ingestion with fixed-seed reservoir sampling after eligibility
  filtering, Parquet cache metadata, schema-versioned invalidation, and
  per-edition quality reports (`src/ingestion/extractor.py`, `quality.py`).
- Year-aware harmonization, including the 2018/2020+ coding changes for
  `TP_ESTADO_CIVIL` and `TP_ESCOLA` (`src/harmonization/`).
- Leakage guards for other exam scores, answer strings, answer keys, booklet
  codes, and target-derived columns (`schema.py`).
- Leakage-safe preprocessing fitted on source data only; one-hot for
  linear/neural models, ordinal for trees; unknown-category handling
  (`src/preprocessing/preprocessor.py`).
- Eight baselines: mean, Ridge, Elastic Net, Random Forest,
  HistGradientBoosting, LightGBM, XGBoost, and a small PyTorch MLP with
  source-validation early stopping (`src/models/`).
- Source-only hyperparameter tuning (`src/models/tuning.py`), optional Optuna.
- Four experimental protocols and a shift analysis (`src/experiments/`):
  temporal expanding window, leave-one-region-out, socioeconomic and
  intersectional analysis, EARF ablation, and distribution-shift detection.
- Evaluation: MAE, RMSE, R², median AE, signed error, subgroup metrics,
  worst-group MAE, disparity ratio, group-mean difficulty baseline, cluster
  bootstrap CIs, paired Wilcoxon tests, Holm correction, rank-biserial effect
  size, and conformal coverage (`src/evaluation/`).
- Conformal prediction with marginal, group-conditional, and weighted
  calibration (`src/robustness/conformal.py`).
- EARF composite with explicit source-only and transductive-unlabeled access
  protocols (`src/robustness/earf.py`).
- Streamlit dashboard, static HTML report, Plotly figures, Markdown tables,
  experiment log generator, and report verifier (`dashboard/`, `scripts/`).
- Automated tests: 51 passing, including real-data integration and dashboard
  smoke tests.

## 2. Real data obtained and processed

| Edition | Status | Individual modelling |
| :--- | :--- | :--- |
| 2018 | available | yes |
| 2019 | **missing locally** | no |
| 2020 | available | yes |
| 2021 | available | yes |
| 2022 | available | yes |
| 2023 | available | yes |
| 2024 | available, split files | **no** (no valid individual key) |
| 2025 | available, split files | **no** (no valid individual key) |

Full-file audit counts: 2018 5,513,733 rows; 2020 5,783,109; 2021 3,389,832;
2022 3,476,105; 2023 3,933,955. 2024 RESULTADOS has 3,004,169 valid Mathematics
scores; 2025 has 3,259,443. The research profile uses 50,000 candidates per
individual-level year after filtering.

The 2025 archive was checked with `unzip -t` ("No errors detected") and its
SHA-256 is recorded in `data/manifests/data_manifest.json`. The 2024/2025
`PARTICIPANTES` and `RESULTADOS` files are not linked at the individual level.

## 3. Experiments executed

- **A — Temporal:** 4 forward protocols (2018→2020, 2018+2020→2021,
  2018–2021→2022, 2018–2022→2023), 8 models, 3 seeds for the final protocol.
- **B — Geographic:** leave-one-macroregion-out on 2023, 5 folds, 5 models.
- **C — Socioeconomic:** income, parental education, school type, dependency,
  location, region, state, and four intersectional groupings; 8 models.
- **D — EARF:** 7 conditions × 3 seeds, source-only vs transductive-unlabeled,
  marginal/group/group-weighted conformal.
- **Shift:** 10 year pairs, PSI, Wasserstein, KS/chi-square, MMD, and
  cross-validated domain-classifier AUC.
- **Aggregate 2024/2025:** score distributions and participant marginals only.

## 4. Quantitative results

### 4.1 Temporal generalization

Mean RPD across the research grid was **0.0954** (range 0.0083 to 0.2060);
**100%** of model-protocol RPD values were positive. The mean RPD by test year
for learned models was:

| Test year | Mean RPD | RPD range across models | Best MAE |
| :--- | ---: | ---: | ---: |
| 2020 | 0.168 | 0.0520 | 78.08 (MLP) |
| 2021 | 0.010 | 0.0045 | 71.88 (LightGBM) |
| 2022 | 0.074 | 0.0066 | 77.05 (HistGB) |
| 2023 | 0.123 | 0.0057 | 82.37 (HistGB) |

The largest degradation occurred for 2020 (trained only on 2018), but the
2023 deployment also degraded by about 12%. The 2021 deployment was nearly
stable. The **between-model RPD range was at most 0.052**, far below the
prototype's claimed 53.8% MLP-specific degradation. The MLP was the best model
in 2020 and competitive in 2023; the strong “neural networks collapse” claim is
**not reproduced**.

### 4.2 Geographic leave-one-region-out

| Model | Mean LORO MAE | Between-region SD | Worst region | Best region |
| :--- | ---: | ---: | :--- | :--- |
| Ridge | 83.35 | 2.57 | Centro-Oeste | Norte |
| HistGB | 81.85 | 3.07 | Sudeste | Norte |
| LightGBM | 81.82 | 2.93 | Sudeste | Norte |
| XGBoost | 81.85 | 2.91 | Sudeste | Norte |
| MLP | 82.57 | 2.67 | Sul | Norte |

Regional transfer is reasonably stable (between-region SD ≈ 2.6–3.1 MAE
points), but the worst region differs by model family. Norte is consistently
the easiest held-out region; Sudeste is the hardest for tree models.

### 4.3 Socioeconomic and intersectional analysis

Learned-model income disparity ratios are about **1.15**, parental-education
ratios about **1.22–1.24**, and school-type ratios about **1.15–1.18**. The mean
predictor's ratio is 1.635, but it is retained only as a reference. The worst
raw group is usually `Medium` income or `High` parental education. However,
learned models have **negative excess MAE** relative to the source-trained
group-mean baseline in every reported group (about −9 to −15 MAE points),
meaning they improve on the baseline even where raw MAE is higher. Raw group
differences therefore reflect both model error and greater within-group score
dispersion.

Intersectional worst groups include `High | Norte` (income × region) and
`Medium | Privada` (income × school), with disparity ratios around 1.23–1.38.
These are descriptive; small cells are excluded.

### 4.4 Calibration

For the 2023 temporal protocol, marginal conformal coverage for learned models
was **0.863–0.864** at a nominal 90%, with mean interval widths of about
295–302 points. Group-conditional intervals had overall coverage **0.857–0.861**
and worst income-group coverage deviations of about **0.045–0.050**. With
marginal intervals, income-group coverage ranged from about **0.815** (High) to
**0.890** (Low); group-conditional calibration improved High-group coverage to
about 0.90 but reduced Low-group coverage to about 0.85. Thus group-conditional
calibration changes the direction of the disparity but does not equalize
coverage on the target year. This is expected because temporal exchangeability
fails.

### 4.5 Distribution shift

Domain-classifier AUC was about **0.87–0.89** for 2018 → later editions and
about **0.58–0.67** for adjacent later editions. Mean PSI was at most 0.098;
the 2018 cohort is the most distinct. Target-score standardized shifts ranged
from about −0.12 to +0.20. Shift magnitude alone did not order the RPD values,
consistent with concept shift rather than a single covariate-shift mechanism.

### 4.6 EARF ablation

Final corrected rerun (full source, internal validation/calibration folds,
3 seeds):

| Condition | MAE | Worst-group MAE | PICP90 | MPIW |
| :--- | ---: | ---: | ---: | ---: |
| ERM | 82.574 | 90.676 | 0.8627 | 295.84 |
| Weight only | 82.916 | 90.870 | 0.8629 | 295.52 |
| Group-DRO only | 82.888 | 90.645 | 0.8625 | 295.79 |
| DRO + group conformal | 82.888 | 90.645 | 0.8599 | 294.06 |
| Full, source-only | 82.690 | **90.404** | 0.8598 | 294.80 |
| Full, transductive | 83.455 | 91.988 | 0.8610 | 297.82 |
| Full, weighted conformal | 83.455 | 91.988 | 0.8571 | 295.21 |
| Best temporal baseline (HistGB) | **82.373** | **90.193** | — | — |

The full transductive composite was worse than ERM on average MAE and on
worst-group MAE (+1.312; seed deltas +1.315, +2.384, +0.235). The source-only
full condition reduced worst-group MAE by 0.272 but did not improve average MAE
over ERM, and it was still worse than HistGradientBoosting. Group-DRO alone
changed worst-group MAE by only −0.031. Weighted conformal calibration did not
improve coverage. **H4 is not supported.** The composite is a negative result,
not a novel winning method.

### 4.7 2024/2025 aggregate

Mathematics score means: 2023 research sample **535.0**, 2024 **527.1**, 2025
**520.1**. These are aggregate marginals from separate file structures; they do
not support individual-level SES-score claims.

## 5. Baselines used

Mean predictor, Ridge, Elastic Net, Random Forest, HistGradientBoosting,
LightGBM, XGBoost, and a two-hidden-layer PyTorch MLP. All use the same
leakage-safe predictor set, source-only tuning, and source-calibration split.
EARF conditions are compared with ERM and with the temporal baselines.

## 6. Problems encountered and fixed

1. **2018 code reversal.** `TP_ESCOLA` uses 3=Exterior/4=Privada in 2018 but
   3=Privada/4=Exterior in 2020+. `TP_ESTADO_CIVIL` also changed. Both were
   found in the official dictionaries, harmonized, and tested. Before the fix,
   pooled models misclassified thousands of private-school students.
2. **Unlabeled target use was not disclosed.** The original EARF used test
   covariates for density weights without labeling the protocol. It is now an
   explicit transductive condition and is compared with a source-only condition.
3. **Conformal calibration was not independent of fitting.** The original code
   calibrated on the last 20% of the training set. The pipeline now reserves a
   source-only calibration split before fitting.
4. **RPD used training-set MAE.** The prototype compared test MAE to in-sample
   training MAE, inflating degradation. RPD now uses a held-out source
   calibration split.
5. **Dashboard contained hardcoded claims.** It now reads only JSON/Parquet
   artifacts and shows missing-artifact instructions rather than stale numbers.
6. **2024/2025 are not linkable.** The prior dictionary correctly noted this;
   the pipeline now enforces aggregate-only analysis and tests the linkage flag.
7. **Missing docs.** `LIMITATIONS.md` and `RESEARCH_PAPER.md` were absent; both
   are now included and populated from actual artifacts.
8. **Ridge ill-conditioning warnings.** The one-hot design is collinear; the L2
   penalty keeps the solution defined. This is documented as a numerical
   caveat.
9. **One EARF run took 20 minutes due to a system stall.** The rerun replaces
   that condition; runtimes are recorded per condition.

## 7. Scientific limitations

- 2019 is missing; 2024/2025 cannot support individual-level modelling.
- 50,000-candidate samples, not the full population.
- TRI equating is imperfect; temporal degradation mixes scale drift and
  concept shift.
- Conformal target-year coverage is empirical, not guaranteed.
- Observational associations, not causal effects.
- Coarse group definitions; small intersectional cells excluded.
- Limited hyperparameter grid; model rankings may change with a larger search.
- EARF is a composite of existing methods, not a novel algorithm.

## 8. Evidence of operation

- `reports/experiment_a_temporal_research.json` (1.3 MB) with 4 protocols,
  8 models, tuning trials, CIs, subgroup metrics, and conformal results.
- `reports/experiment_b_geographical_research.json` with 5 folds and per-UF
  metrics.
- `reports/experiment_c_socioeconomic_research.json` with group and
  intersectional metrics.
- `reports/experiment_d_earf_ablation_research.json` with 7 conditions × 3
  seeds and paired comparisons.
- `reports/shift_analysis_research.json` with 10 year pairs.
- `reports/predictions/*.parquet` (94 MB temporal research predictions, plus
  geographic and EARF predictions) used by `scripts/verify_reports.py`.
- `reports/summary_research.json`, `reports/run_log_research.jsonl`,
  `reports/run_metadata.json` (wall time and peak RSS), and
  `data/manifests/data_manifest.json`.
- 51 passing tests (`python -m pytest tests/ -q`).
- `scripts/verify_reports.py --profile research` recomputes all 32 temporal
  model-run metrics from saved predictions and checks all 7 EARF conditions;
  verification result: **PASS**.
- Dashboard smoke test: all 9 sections render without exception in Streamlit's
  `AppTest`, including the research profile.
- Figures and Markdown tables in `reports/figures/` and `reports/tables/`.

## 9. Next steps for a scientific submission

1. Obtain 2019 and rerun the expanding-window protocol.
2. Request a legally linkable 2024/2025 release, or restrict claims to
   aggregate ecological analysis.
3. Pre-register the primary metric, subgroup definitions, and decision rules.
4. Add a semi-synthetic benchmark with a known shift mechanism to separate
   covariate shift from concept shift.
5. If proposing a new method, compare it with Group-DRO, importance weighting,
   and conformal baselines under identical access protocols.
6. Replicate on a second national assessment to test external validity.
