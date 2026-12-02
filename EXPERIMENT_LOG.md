# Experiment Execution Log — ExamShift

This file is generated from the actual JSON artifacts by `scripts/build_experiment_log.py`. It contains no simulated values.

## 1. Environment and configuration

- **Profile:** `research`
- **Config fingerprint:** `954655886bd9aac0`
- **Data source:** `real`
- **Generated at (UTC):** `2026-11-14T18:24:04Z`
- **Python:** `3.15.0 (3.15.0-1.fc45.aarch64, Oct  9 2026, 00:00:00) [GCC 16.2.1 20260819 (Red Hat 16.2.1-2)]`
- **Platform:** `Linux-7.2.12-402.asahi.fc45.aarch64+16k-aarch64-with-glibc2.44`
- **CPU count:** `8`
- **Git commit:** `5dd27588981205b8a8a163cbb990c1dedf38b8d6`
- **Packages:** `duckdb=2.0.0`, `lightgbm=4.7.0`, `numpy=2.5.4`, `pandas=3.1.1`, `plotly=7.1.0`, `polars=2.1.0`, `pyarrow=26.0.1`, `scipy=1.18.1`, `sklearn=1.9.1`, `streamlit=1.67.0`, `torch=2.15.0+cpu`, `xgboost=3.4.1`
- **Main research suite wall time:** 4,452.5 s (~74 min); corrected EARF rerun: 3,212.6 s (~54 min).
- **Main-suite peak process RSS:** 3,189.47 MB (also in `reports/run_metadata.json`). Per-model train/inference times and per-condition EARF runtimes are in the JSON artifacts.
- **Hardware:** 8 CPU cores, 15 GiB RAM, CPU-only PyTorch; no GPU used.

## 2. Dataset extent

|   Year |   Rows |   Math mean |   Math std |
|-------:|-------:|------------:|-----------:|
|   2018 |  50000 |     533.052 |    102.654 |
|   2020 |  50000 |     519.896 |    117.773 |
|   2021 |  50000 |     534.61  |    111.645 |
|   2022 |  50000 |     542.024 |    117.586 |
|   2023 |  50000 |     535.012 |    126.794 |

## 3. Experiment A — temporal generalization

| Protocol   |   Test year | Model         |   Test MAE |   MAE SD |      R2 |    RPD |   Worst income MAE |   PICP90 |
|:-----------|------------:|:--------------|-----------:|---------:|--------:|-------:|-------------------:|---------:|
| T2020      |        2020 | mean          |    99.117  |   0      | -0.0125 | 0.1882 |            145.357 |   0.8216 |
| T2020      |        2020 | ridge         |    83.023  |   0      |  0.2538 | 0.206  |             93.454 |   0.8289 |
| T2020      |        2020 | elastic_net   |    79.449  |   0      |  0.3211 | 0.154  |             94.274 |   0.8516 |
| T2020      |        2020 | random_forest |    80.493  |   0      |  0.3073 | 0.1631 |             89.435 |   0.8538 |
| T2020      |        2020 | hist_gb       |    78.847  |   0      |  0.3332 | 0.1656 |             87.356 |   0.8583 |
| T2020      |        2020 | lightgbm      |    78.802  |   0      |  0.3344 | 0.1653 |             87.26  |   0.8552 |
| T2020      |        2020 | xgboost       |    78.965  |   0      |  0.3314 | 0.1631 |             87.341 |   0.8564 |
| T2020      |        2020 | tabular_mlp   |    78.076  |   0      |  0.3429 | 0.1573 |             88.334 |   0.8667 |
| T2021      |        2021 | mean          |    92.145  |   0      | -0.0056 | 0.0249 |            139.952 |   0.9058 |
| T2021      |        2021 | ridge         |    73.366  |   0      |  0.328  | 0.011  |             87.114 |   0.8953 |
| T2021      |        2021 | elastic_net   |    73.37   |   0      |  0.3283 | 0.0111 |             87.14  |   0.8954 |
| T2021      |        2021 | random_forest |    73.379  |   0      |  0.3261 | 0.0096 |             86.055 |   0.8931 |
| T2021      |        2021 | hist_gb       |    72.073  |   0      |  0.3484 | 0.0095 |             84.57  |   0.8926 |
| T2021      |        2021 | lightgbm      |    71.88   |   0      |  0.3514 | 0.0099 |             84.427 |   0.8929 |
| T2021      |        2021 | xgboost       |    72.206  |   0      |  0.3471 | 0.0083 |             84.757 |   0.893  |
| T2021      |        2021 | tabular_mlp   |    72.122  |   0      |  0.3456 | 0.0128 |             84.834 |   0.8917 |
| T2022      |        2022 | mean          |    96.44   |   0      | -0.0121 | 0.0649 |            149.576 |   0.8866 |
| T2022      |        2022 | ridge         |    78.256  |   0      |  0.3102 | 0.0704 |             91.765 |   0.875  |
| T2022      |        2022 | elastic_net   |    78.263  |   0      |  0.3102 | 0.0705 |             91.844 |   0.8745 |
| T2022      |        2022 | random_forest |    78.423  |   0      |  0.3087 | 0.0726 |             90.655 |   0.8766 |
| T2022      |        2022 | hist_gb       |    77.046  |   0      |  0.3314 | 0.0754 |             89.268 |   0.8736 |
| T2022      |        2022 | lightgbm      |    77.072  |   0      |  0.3312 | 0.0754 |             89.22  |   0.873  |
| T2022      |        2022 | xgboost       |    77.414  |   0      |  0.3268 | 0.0748 |             89.76  |   0.8736 |
| T2022      |        2022 | tabular_mlp   |    77.451  |   0      |  0.3253 | 0.077  |             91.218 |   0.8725 |
| T2023      |        2023 | mean          |   106.262  |   0      | -0.0005 | 0.1485 |            158.329 |   0.8392 |
| T2023      |        2023 | ridge         |    83.657  |   0      |  0.3475 | 0.1197 |             92.03  |   0.8644 |
| T2023      |        2023 | elastic_net   |    83.685  |   0      |  0.3474 | 0.12   |             92.008 |   0.8641 |
| T2023      |        2023 | random_forest |    84.1197 |   0.0045 |  0.3444 | 0.125  |             92.26  |   0.8643 |
| T2023      |        2023 | hist_gb       |    82.3733 |   0.0337 |  0.3698 | 0.1241 |             90.193 |   0.8642 |
| T2023      |        2023 | lightgbm      |    82.488  |   0      |  0.3683 | 0.1254 |             90.268 |   0.8636 |
| T2023      |        2023 | xgboost       |    82.743  |   0      |  0.3644 | 0.1238 |             90.661 |   0.8642 |
| T2023      |        2023 | tabular_mlp   |    82.6787 |   0.2409 |  0.3641 | 0.1249 |             90.589 |   0.8631 |

- Mean RPD: `0.0954`; positive fraction: `1.0`; range: `0.0083` to `0.206`.
- Between-model RPD range by protocol: `{'T2020': 0.052, 'T2021': 0.0166, 'T2022': 0.0121, 'T2023': 0.0288}`.

## 4. Experiment B — geographic leave-one-region-out

| Held-out region   | Model       |   n test |    MAE |     R2 |   PICP90 |
|:------------------|:------------|---------:|-------:|-------:|---------:|
| Norte             | ridge       |     5522 | 79.048 | 0.2404 |   0.9303 |
| Norte             | hist_gb     |     5522 | 76.588 | 0.281  |   0.9301 |
| Norte             | lightgbm    |     5522 | 76.824 | 0.2787 |   0.9314 |
| Norte             | xgboost     |     5522 | 76.881 | 0.277  |   0.9292 |
| Norte             | tabular_mlp |     5522 | 78.124 | 0.2596 |   0.9317 |
| Nordeste          | ridge       |    18448 | 82.845 | 0.3008 |   0.9021 |
| Nordeste          | hist_gb     |    18448 | 81.697 | 0.3209 |   0.9015 |
| Nordeste          | lightgbm    |    18448 | 81.547 | 0.322  |   0.9007 |
| Nordeste          | xgboost     |    18448 | 81.598 | 0.322  |   0.9001 |
| Nordeste          | tabular_mlp |    18448 | 82.02  | 0.3177 |   0.9048 |
| Sudeste           | ridge       |    16580 | 84.847 | 0.3227 |   0.8895 |
| Sudeste           | hist_gb     |    16580 | 83.794 | 0.3386 |   0.8869 |
| Sudeste           | lightgbm    |    16580 | 83.692 | 0.3397 |   0.8853 |
| Sudeste           | xgboost     |    16580 | 83.644 | 0.341  |   0.8861 |
| Sudeste           | tabular_mlp |    16580 | 84.143 | 0.3322 |   0.8856 |
| Sul               | ridge       |     5370 | 84.847 | 0.305  |   0.8946 |
| Sul               | hist_gb     |     5370 | 83.514 | 0.325  |   0.8948 |
| Sul               | lightgbm    |     5370 | 83.555 | 0.3263 |   0.8952 |
| Sul               | xgboost     |     5370 | 83.568 | 0.3272 |   0.8987 |
| Sul               | tabular_mlp |     5370 | 84.528 | 0.3138 |   0.8961 |
| Centro-Oeste      | ridge       |     4080 | 85.148 | 0.3383 |   0.8931 |
| Centro-Oeste      | hist_gb     |     4080 | 83.677 | 0.3656 |   0.8963 |
| Centro-Oeste      | lightgbm    |     4080 | 83.499 | 0.3667 |   0.9017 |
| Centro-Oeste      | xgboost     |     4080 | 83.547 | 0.3659 |   0.9007 |
| Centro-Oeste      | tabular_mlp |     4080 | 84.053 | 0.3508 |   0.8961 |

## 5. Experiment C — socioeconomic analysis

| Model         | Grouping           | Worst group   |   Worst-group MAE |   Disparity ratio |         KW p |
|:--------------|:-------------------|:--------------|------------------:|------------------:|-------------:|
| mean          | INCOME_TIER        | High          |           158.329 |             1.635 | 0            |
| mean          | PARENTAL_EDU_TIER  | High          |           126.492 |             1.311 | 2.72688e-247 |
| mean          | NO_REGIAO          | Sudeste       |           108.715 |             1.065 | 0.0824439    |
| mean          | NO_ESCOLA          | Privada       |           135.285 |             1.411 | 1.88617e-202 |
| mean          | NO_DEPENDENCIA_ESC | Privada       |           135.636 |             1.426 | 2.38833e-180 |
| mean          | NO_LOCALIZACAO_ESC | Urbana        |           108.783 |             1.036 | 2.03044e-06  |
| mean          | UF_PROVA           | DF            |           112.159 |             1.19  | 8.36486e-05  |
| ridge         | INCOME_TIER        | Medium        |            92.03  |             1.16  | 3.48077e-79  |
| ridge         | PARENTAL_EDU_TIER  | High          |            92.256 |             1.235 | 2.28444e-90  |
| ridge         | NO_REGIAO          | Sul           |            85.819 |             1.116 | 1.35524e-15  |
| ridge         | NO_ESCOLA          | Privada       |            91.934 |             1.169 | 1.33706e-42  |
| ridge         | NO_DEPENDENCIA_ESC | Privada       |            91.456 |             1.158 | 7.29265e-17  |
| ridge         | NO_LOCALIZACAO_ESC | Urbana        |            83.813 |             1.05  | 0.541704     |
| ridge         | UF_PROVA           | SC            |            88.021 |             1.227 | 2.31489e-16  |
| elastic_net   | INCOME_TIER        | Medium        |            92.008 |             1.16  | 3.52229e-79  |
| elastic_net   | PARENTAL_EDU_TIER  | High          |            92.303 |             1.236 | 1.03189e-90  |
| elastic_net   | NO_REGIAO          | Sul           |            85.806 |             1.115 | 2.38916e-15  |
| elastic_net   | NO_ESCOLA          | Privada       |            91.918 |             1.169 | 8.33491e-43  |
| elastic_net   | NO_DEPENDENCIA_ESC | Privada       |            91.439 |             1.149 | 6.58671e-17  |
| elastic_net   | NO_LOCALIZACAO_ESC | Urbana        |            83.813 |             1.05  | 0.562164     |
| elastic_net   | UF_PROVA           | SC            |            87.974 |             1.226 | 4.8952e-16   |
| random_forest | INCOME_TIER        | Medium        |            92.26  |             1.152 | 5.53104e-68  |
| random_forest | PARENTAL_EDU_TIER  | High          |            92.295 |             1.221 | 3.10864e-76  |
| random_forest | NO_REGIAO          | Sudeste       |            85.499 |             1.086 | 1.76591e-07  |
| random_forest | NO_ESCOLA          | Privada       |            92.829 |             1.151 | 4.03426e-22  |
| random_forest | NO_DEPENDENCIA_ESC | Federal       |            96.454 |             1.189 | 2.91791e-21  |
| random_forest | NO_LOCALIZACAO_ESC | Rural         |            85.549 |             1.025 | 0.000307119  |
| random_forest | UF_PROVA           | MT            |            88.267 |             1.15  | 1.04978e-06  |
| hist_gb       | INCOME_TIER        | Medium        |            90.193 |             1.15  | 3.87478e-66  |
| hist_gb       | PARENTAL_EDU_TIER  | High          |            90.069 |             1.215 | 5.59994e-73  |
| hist_gb       | NO_REGIAO          | Sul           |            83.974 |             1.101 | 1.05901e-10  |
| hist_gb       | NO_ESCOLA          | Privada       |            90.804 |             1.15  | 4.08365e-24  |
| hist_gb       | NO_DEPENDENCIA_ESC | Privada       |            90.202 |             1.129 | 1.29583e-15  |
| hist_gb       | NO_LOCALIZACAO_ESC | Urbana        |            83.596 |             1.023 | 0.000886285  |
| hist_gb       | UF_PROVA           | CE            |            86.118 |             1.186 | 4.41265e-10  |
| lightgbm      | INCOME_TIER        | Medium        |            90.268 |             1.148 | 3.94177e-65  |
| lightgbm      | PARENTAL_EDU_TIER  | High          |            90.242 |             1.214 | 2.12282e-72  |
| lightgbm      | NO_REGIAO          | Sul           |            84.158 |             1.099 | 2.29247e-10  |
| lightgbm      | NO_ESCOLA          | Privada       |            91.02  |             1.151 | 1.81241e-24  |
| lightgbm      | NO_DEPENDENCIA_ESC | Privada       |            90.412 |             1.131 | 3.9218e-16   |
| lightgbm      | NO_LOCALIZACAO_ESC | Urbana        |            83.735 |             1.023 | 0.00129285   |
| lightgbm      | UF_PROVA           | MT            |            86.142 |             1.18  | 7.00161e-10  |
| xgboost       | INCOME_TIER        | Medium        |            90.661 |             1.15  | 2.13703e-67  |
| xgboost       | PARENTAL_EDU_TIER  | High          |            90.636 |             1.221 | 2.31533e-76  |
| xgboost       | NO_REGIAO          | Sul           |            84.361 |             1.102 | 1.28687e-11  |
| xgboost       | NO_ESCOLA          | Privada       |            91.301 |             1.154 | 7.31144e-26  |
| xgboost       | NO_DEPENDENCIA_ESC | Privada       |            90.743 |             1.139 | 1.56328e-17  |
| xgboost       | NO_LOCALIZACAO_ESC | Urbana        |            83.895 |             1.021 | 0.00242838   |
| xgboost       | UF_PROVA           | CE            |            86.563 |             1.178 | 7.49054e-11  |
| tabular_mlp   | INCOME_TIER        | Medium        |            90.589 |             1.156 | 8.75657e-77  |
| tabular_mlp   | PARENTAL_EDU_TIER  | High          |            90.904 |             1.236 | 7.7141e-90   |
| tabular_mlp   | NO_REGIAO          | Sul           |            84.946 |             1.114 | 7.59915e-15  |
| tabular_mlp   | NO_ESCOLA          | Privada       |            93.478 |             1.178 | 1.40738e-35  |
| tabular_mlp   | NO_DEPENDENCIA_ESC | Privada       |            93.143 |             1.173 | 6.16847e-30  |
| tabular_mlp   | NO_LOCALIZACAO_ESC | Urbana        |            84.812 |             1.041 | 2.85464e-11  |
| tabular_mlp   | UF_PROVA           | SC            |            86.312 |             1.195 | 9.34247e-14  |

## 6. Experiment D — EARF ablation

| Condition               | Access    | Conformal      |    MAE |   MAE SD |     R2 |   Worst-group MAE |   PICP90 |   MPIW |
|:------------------------|:----------|:---------------|-------:|---------:|-------:|------------------:|---------:|-------:|
| erm                     | none      | marginal       | 82.574 |    0.637 | 0.3641 |            90.676 |   0.8627 | 295.84 |
| weight_only             | unlabeled | marginal       | 82.916 |    0.096 | 0.3614 |            90.87  |   0.8629 | 295.52 |
| dro_only                | none      | marginal       | 82.888 |    0.433 | 0.3609 |            90.645 |   0.8625 | 295.79 |
| dro_group_conformal     | none      | group          | 82.888 |    0.433 | 0.3609 |            90.645 |   0.8599 | 294.06 |
| full_source_only        | none      | group          | 82.69  |    0.246 | 0.362  |            90.404 |   0.8598 | 294.8  |
| full_transductive       | unlabeled | group          | 83.455 |    0.242 | 0.3531 |            91.988 |   0.861  | 297.82 |
| full_weighted_conformal | unlabeled | group_weighted | 83.455 |    0.242 | 0.3531 |            91.988 |   0.8571 | 295.21 |

- Worst-group MAE deltas vs ERM: `{'weight_only': 0.194, 'dro_only': -0.031, 'dro_group_conformal': -0.031, 'full_source_only': -0.272, 'full_transductive': 1.312, 'full_weighted_conformal': 1.312}`.
- Full-transductive seed deltas: `{'42': 1.315, '43': 2.384, '44': 0.235}`; all negative: `False`.

## 7. Distribution shift

| Pair       |   Mean PSI |   Max PSI |      MMD |   Domain AUC |   Target standardized shift |
|:-----------|-----------:|----------:|---------:|-------------:|----------------------------:|
| 2018->2020 |     0.0672 |    1.0442 | 0.02644  |       0.885  |                     -0.1212 |
| 2018->2021 |     0.0931 |    1.0599 | 0.02803  |       0.8685 |                      0.011  |
| 2018->2022 |     0.0983 |    1.0658 | 0.031598 |       0.8764 |                      0.0749 |
| 2018->2023 |     0.0942 |    1.0647 | 0.030254 |       0.8902 |                      0.0342 |
| 2020->2021 |     0.0203 |    0.0452 | 0.047178 |       0.6478 |                      0.1453 |
| 2020->2022 |     0.0247 |    0.0752 | 0.048935 |       0.6528 |                      0.2017 |
| 2020->2023 |     0.0199 |    0.0662 | 0.047774 |       0.6711 |                      0.1658 |
| 2021->2022 |     0.006  |    0.0325 | 0.023688 |       0.5943 |                      0.0609 |
| 2021->2023 |     0.0089 |    0.0514 | 0.023739 |       0.6276 |                      0.0231 |
| 2022->2023 |     0.0056 |    0.0334 | 0.02185  |       0.5824 |                     -0.0427 |

## 8. 2024/2025 aggregate analysis

```json
{
  "note": "2024/2025 score distributions and participant marginals are computed from separate official files. They are not linked to individual SES or to each other, so no individual-level model evaluation is possible.",
  "score_means": {
    "2023_sample": 535.012,
    "2024": 527.112,
    "2025": 520.124
  }
}
```

## 9. Hypothesis statuses (as stored)

### H1_temporal_degradation

- Status: **observed**
- mean_rpd: `0.0954`
- positive_rpd_fraction: `1.0`
- min_rpd: `0.0083`
- max_rpd: `0.206`
- evidence: `Experiment A; expanding-window forward evaluation.`

### H3_model_divergence

- Status: **inconclusive**
- max_between_model_rpd_range: `0.052`
- between_model_rpd_range_by_protocol: `{'T2020': 0.052, 'T2021': 0.0166, 'T2022': 0.0121, 'T2023': 0.0288}`
- model_rpd_ranges_across_years: `{'mean': 0.1633, 'ridge': 0.195, 'elastic_net': 0.1429, 'random_forest': 0.1535, 'hist_gb': 0.1561, 'lightgbm': 0.1554, 'xgboost': 0.1548, 'tabular_mlp': 0.1445}`
- Note: H3 is operationalized as a between-model RPD range above 0.10 within a protocol. A value below that threshold means the models do not diverge substantially, even if a particular pair differs. The earlier prototype's strong claim that the MLP degrades much more than linear models is not reproduced in this run.

### H2_subgroup_disparity

- Status: **observed**
- max_disparity_ratio_learned: `1.236`
- mean_disparity_ratio_learned: `1.146`
- max_disparity_ratio_all_models: `1.635`
- Note: Disparity ratios are descriptive and depend on group definitions. The mean-predictor reference is excluded from the learned-model summary.

### H4_earf

- Status: **not_supported**
- delta_worst_group_mae: `1.312`
- full_seed_worst_group_deltas: `{'42': 1.315, '43': 2.384, '44': 0.235}`
- full_seed_deltas_all_negative: `False`
- erm_mae: `82.574`
- full_transductive_mae: `83.455`
- dro_only_mae: `82.888`
- Note: A negative delta means the condition reduced worst-group MAE vs ERM. Support requires the mean delta and every seed delta to be negative; the paired confidence intervals are reported separately.

## 10. Limitations recorded with the run

- 2019 is absent from the local collection.
- 2024 and 2025 cannot be linked at the individual level.
- Temporal test years are not exchangeable with source calibration data.
- Observational associations are not causal effects.

## 11. Verification

Run `python scripts/verify_reports.py --profile research`.
