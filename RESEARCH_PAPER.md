# ExamShift: Temporal, Geographic, and Socioeconomic Distribution Shift in Brazilian ENEM Microdata

**Status:** manuscript draft generated from executed experiments. Numeric results
are inserted from the JSON artifacts after the final research run; no simulated
number is reported.

## Abstract

Machine-learning models trained on educational microdata are often evaluated on
random splits that mix years and populations. We study a harder deployment
question: whether models trained on historical Brazilian ENEM cohorts remain
accurate and subgroup-robust when evaluated forward on later editions, on
unseen macroregions, and across socioeconomic strata. Using official INEP
microdata from 2018 and 2020–2023 (50,000 candidates per year), strict pre-exam
feature sets, and leakage-safe source-only tuning, we compare eight baselines
and an experimental composite robustness framework (EARF). Mean relative
performance degradation was +9.5% across the grid and all model-protocol values
were positive, but the between-model range was small (at most 0.052). Learned
models had subgroup disparity ratios around 1.15–1.24 and outperformed a
source-trained group-mean baseline in every group, so raw group differences mix
model error and score dispersion. Empirical 90% conformal coverage on 2023 was
about 86%, and group-conditional calibration did not equalize coverage. The
EARF composite did not reliably improve worst-group error over ERM. Results are
observational and do not identify causal effects of socioeconomic variables.

## 1. Introduction

Educational assessment data are non-stationary. Cohorts change, curricula and
test construction change, and exogenous shocks such as the COVID-19 pandemic
disrupt instruction. A model that predicts a score well on a random holdout from
the same year may fail when deployed on the next year. The failure can be
unequal: groups with different socioeconomic resources may experience different
error distributions.

This paper asks:

> Can models trained on historical educational data maintain predictive
> accuracy, calibration, and subgroup robustness when deployed across different
> years, geographical regions, and socioeconomic populations?

We make four contributions:

1. A reproducible, leakage-audited pipeline for multi-edition ENEM microdata,
   including the 2018/2020+ coding changes and the 2024/2025 non-linkable
   releases.
2. A strictly forward temporal benchmark and a geographic leave-one-region-out
   benchmark.
3. A socioeconomic analysis that separates model error from intrinsic
   within-group score difficulty using a source-trained group-mean baseline.
4. A component-level ablation of a composite robustness framework (EARF), with
   source-only and transductive-unlabeled access protocols reported separately.

We do not claim a new algorithm. The composite is built from existing methods;
the question is whether the combination helps in this setting.

## 2. Related work

**Group robustness.** Hashimoto et al. (2018) show that ERM can amplify
representation disparity. Duchi and Namkoong (2021) develop distributionally
robust optimization for uniform performance, and Sagawa et al. (2020) introduce
Group-DRO with exponentiated-gradient environment weights. Their results also
show that regularization is essential; DRO alone can overfit.

**Covariate shift.** Shimodaira (2000) corrects covariate shift by weighting the
likelihood with the density ratio. Sugiyama et al. (2007) and Bickel et al.
(2009) develop direct density-ratio estimation. These methods assume that the
conditional \(P(Y\mid X)\) is unchanged; educational concept shift can violate
that assumption.

**Conformal uncertainty.** Split conformal prediction (Vovk et al., 2005;
Shafer & Vovk, 2008) gives finite-sample marginal coverage under exchangeability.
Romano et al. (2019) extend conformal prediction to heteroscedastic regression;
Tibshirani et al. (2019) handle covariate shift with likelihood ratios; and
Angelopoulos and Bates (2021) emphasize the limits of conditional guarantees.
Temporal deployment violates exchangeability, so target-year coverage is
empirical, not guaranteed.

**Domain generalization.** Invariant Risk Minimization (Arjovsky et al., 2019),
Risk Extrapolation (Krueger et al., 2021), and WILDS (Koh et al., 2021) study
out-of-distribution generalization, mostly on vision, text, or molecular data.
National educational assessments are under-represented, and their domains
(years, regions, socioeconomic strata) have a different structure.

## 3. Data

### 3.1 Editions and scope

Individual-level modelling uses 2018, 2020, 2021, 2022, and 2023. The local
collection does not contain 2019. The 2024 and 2025 releases separate
`PARTICIPANTES` and `RESULTADOS`; INEP states that the identifiers cannot link
the files, so those editions are used only for aggregate score and marginal
analyses.

### 3.2 Target and predictors

The primary target is the Mathematics score (`NU_NOTA_MT`). Predictors are
pre-exam demographic, school-context (2018–2023), and socioeconomic
questionnaire fields. Other exam scores, answer strings, answer keys, booklet
codes, and derived group columns are excluded from the primary predictor set.
The secondary target (mean of the four objective scores) is defined for future
work.

### 3.3 Harmonization

The official dictionaries were inspected before modelling. Two 2018/2020+ code
changes were found and harmonized: `TP_ESTADO_CIVIL` (0 = single in 2018 vs
0 = unknown in 2020+) and `TP_ESCOLA` (3 = exterior, 4 = private in 2018;
3 = private, 4 = exterior in 2020+). The mappings and tests are in
`src/utils/constants.py` and `tests/test_features.py`.

## 4. Methods

### 4.1 Preprocessing and leakage controls

The preprocessor is fitted on source training data only. Numeric fields use
median imputation; categorical fields use one-hot encoding for linear/neural
models and deterministic ordinal encoding for trees. Unknown categories are
ignored or mapped to an explicit `Unknown` token. The target year is never used
for fitting, tuning, early stopping, or calibration.

### 4.2 Models

We compare a mean predictor, Ridge, Elastic Net, Random Forest,
HistGradientBoosting, LightGBM, XGBoost, and a small PyTorch MLP with BatchNorm,
dropout, and source-validation early stopping.

### 4.3 Tuning

Hyperparameters are selected on a source-only validation split: the most recent
source year when at least two source years are available, otherwise a seeded
80/20 split. A separate 15% source-calibration split is reserved before fitting.
The final model is refit on the model-fitting set.

### 4.4 Temporal protocol

Expanding-window forward evaluation:

| Protocol | Train years | Test year |
| :--- | :--- | :--- |
| T2020 | 2018 | 2020 |
| T2021 | 2018, 2020 | 2021 |
| T2022 | 2018, 2020, 2021 | 2022 |
| T2023 | 2018, 2020, 2021, 2022 | 2023 |

Relative performance degradation is measured against the held-out source
calibration MAE, not the training-set fit:

\[
\mathrm{RPD} = \frac{\mathrm{MAE}_{\text{target}} - \mathrm{MAE}_{\text{source cal}}}
{\mathrm{MAE}_{\text{source cal}}}.
\]

### 4.5 Geographic protocol

Leave-one-macroregion-out on the 2023 cohort. State identifiers are excluded
from the predictor matrix. Per-state MAE is reported for held-out states with
sufficient observations.

### 4.6 Socioeconomic protocol

Using the final temporal predictions, we compute per-group MAE, RMSE, R²,
worst-group MAE, disparity ratios, Kruskal–Wallis tests, conformal coverage,
and a source-trained group-mean baseline. Excess MAE over the group-mean
baseline separates model error from intrinsic score dispersion.

### 4.7 EARF formulation

For minibatch losses \(\ell_i\), optional density weights \(w_i\), and
environments \(g(i)\), the training objective is

\[
\mathcal{L} = \sum_k q_k \hat{R}_k(\theta)
+ \lambda_{\text{var}}\operatorname{Var}_k(\hat{R}_k)
+ \lambda_{\text{reg}}\|\theta\|_2^2,
\]

with environment weights updated by exponentiated gradient ascent at the end of
each epoch. Conformal calibration is performed on a source-only held-out split.
EARF is tested in source-only and transductive-unlabeled access conditions. The
latter uses unlabeled target covariates to estimate density ratios but never
target labels.

### 4.8 Statistical evaluation

We report MAE, RMSE, R², per-seed variability, cluster-bootstrap intervals by
state, paired Wilcoxon tests with Holm correction, and matched-pairs
rank-biserial effect sizes. Conformal coverage is reported overall and by group.

## 5. Results

<!-- AUTO_RESULTS_START -->
### Temporal generalization table


| Protocol   |   Test year | Model         |      MAE |   MAE SD |      R2 |    RPD |   Worst income MAE |   PICP90 |
|:-----------|------------:|:--------------|---------:|---------:|--------:|-------:|-------------------:|---------:|
| T2020      |        2020 | mean          |  99.117  |   0      | -0.0125 | 0.1882 |            145.357 |   0.8216 |
| T2020      |        2020 | ridge         |  83.023  |   0      |  0.2538 | 0.206  |             93.454 |   0.8289 |
| T2020      |        2020 | elastic_net   |  79.449  |   0      |  0.3211 | 0.154  |             94.274 |   0.8516 |
| T2020      |        2020 | random_forest |  80.493  |   0      |  0.3073 | 0.1631 |             89.435 |   0.8538 |
| T2020      |        2020 | hist_gb       |  78.847  |   0      |  0.3332 | 0.1656 |             87.356 |   0.8583 |
| T2020      |        2020 | lightgbm      |  78.802  |   0      |  0.3344 | 0.1653 |             87.26  |   0.8552 |
| T2020      |        2020 | xgboost       |  78.965  |   0      |  0.3314 | 0.1631 |             87.341 |   0.8564 |
| T2020      |        2020 | tabular_mlp   |  78.076  |   0      |  0.3429 | 0.1573 |             88.334 |   0.8667 |
| T2021      |        2021 | mean          |  92.145  |   0      | -0.0056 | 0.0249 |            139.952 |   0.9058 |
| T2021      |        2021 | ridge         |  73.366  |   0      |  0.328  | 0.011  |             87.114 |   0.8953 |
| T2021      |        2021 | elastic_net   |  73.37   |   0      |  0.3283 | 0.0111 |             87.14  |   0.8954 |
| T2021      |        2021 | random_forest |  73.379  |   0      |  0.3261 | 0.0096 |             86.055 |   0.8931 |
| T2021      |        2021 | hist_gb       |  72.073  |   0      |  0.3484 | 0.0095 |             84.57  |   0.8926 |
| T2021      |        2021 | lightgbm      |  71.88   |   0      |  0.3514 | 0.0099 |             84.427 |   0.8929 |
| T2021      |        2021 | xgboost       |  72.206  |   0      |  0.3471 | 0.0083 |             84.757 |   0.893  |
| T2021      |        2021 | tabular_mlp   |  72.122  |   0      |  0.3456 | 0.0128 |             84.834 |   0.8917 |
| T2022      |        2022 | mean          |  96.44   |   0      | -0.0121 | 0.0649 |            149.576 |   0.8866 |
| T2022      |        2022 | ridge         |  78.256  |   0      |  0.3102 | 0.0704 |             91.765 |   0.875  |
| T2022      |        2022 | elastic_net   |  78.263  |   0      |  0.3102 | 0.0705 |             91.844 |   0.8745 |
| T2022      |        2022 | random_forest |  78.423  |   0      |  0.3087 | 0.0726 |             90.655 |   0.8766 |
| T2022      |        2022 | hist_gb       |  77.046  |   0      |  0.3314 | 0.0754 |             89.268 |   0.8736 |
| T2022      |        2022 | lightgbm      |  77.072  |   0      |  0.3312 | 0.0754 |             89.22  |   0.873  |
| T2022      |        2022 | xgboost       |  77.414  |   0      |  0.3268 | 0.0748 |             89.76  |   0.8736 |
| T2022      |        2022 | tabular_mlp   |  77.451  |   0      |  0.3253 | 0.077  |             91.218 |   0.8725 |
| T2023      |        2023 | mean          | 106.262  |   0      | -0.0005 | 0.1485 |            158.329 |   0.8392 |
| T2023      |        2023 | ridge         |  83.657  |   0      |  0.3475 | 0.1197 |             92.03  |   0.8644 |
| T2023      |        2023 | elastic_net   |  83.685  |   0      |  0.3474 | 0.12   |             92.008 |   0.8641 |
| T2023      |        2023 | random_forest |  84.1197 |   0.0045 |  0.3444 | 0.125  |             92.26  |   0.8643 |
| T2023      |        2023 | hist_gb       |  82.3733 |   0.0337 |  0.3698 | 0.1241 |             90.193 |   0.8642 |
| T2023      |        2023 | lightgbm      |  82.488  |   0      |  0.3683 | 0.1254 |             90.268 |   0.8636 |
| T2023      |        2023 | xgboost       |  82.743  |   0      |  0.3644 | 0.1238 |             90.661 |   0.8642 |
| T2023      |        2023 | tabular_mlp   |  82.6787 |   0.2409 |  0.3641 | 0.1249 |             90.589 |   0.8631 |

### Geographic generalization table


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

### Socioeconomic group table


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

### Calibration table


| Protocol   | Model         |   Marginal PICP |   Marginal MPIW |   Worst-group coverage error |
|:-----------|:--------------|----------------:|----------------:|-----------------------------:|
| T2020      | mean          |          0.8216 |          313.68 |                       0.1317 |
| T2020      | ridge         |          0.8289 |          278.2  |                       0.1451 |
| T2020      | elastic_net   |          0.8516 |          278.06 |                       0.1386 |
| T2020      | random_forest |          0.8538 |          279.48 |                       0.0769 |
| T2020      | hist_gb       |          0.8583 |          276.14 |                       0.0784 |
| T2020      | lightgbm      |          0.8552 |          274.49 |                       0.0735 |
| T2020      | xgboost       |          0.8564 |          275.85 |                       0.0768 |
| T2020      | tabular_mlp   |          0.8667 |          278.59 |                       0.0712 |
| T2021      | mean          |          0.9058 |          348.87 |                       0.0291 |
| T2021      | ridge         |          0.8953 |          293.56 |                       0.0147 |
| T2021      | elastic_net   |          0.8954 |          293.61 |                       0.0156 |
| T2021      | random_forest |          0.8931 |          292.56 |                       0.0114 |
| T2021      | hist_gb       |          0.8926 |          287.83 |                       0.0122 |
| T2021      | lightgbm      |          0.8929 |          286.95 |                       0.0132 |
| T2021      | xgboost       |          0.893  |          287.65 |                       0.0134 |
| T2021      | tabular_mlp   |          0.8917 |          287.88 |                       0.0071 |
| T2022      | mean          |          0.8866 |          344.21 |                       0.0364 |
| T2022      | ridge         |          0.875  |          295.68 |                       0.028  |
| T2022      | elastic_net   |          0.8745 |          295.48 |                       0.0275 |
| T2022      | random_forest |          0.8766 |          295.29 |                       0.0307 |
| T2022      | hist_gb       |          0.8736 |          289.86 |                       0.0312 |
| T2022      | lightgbm      |          0.873  |          289.23 |                       0.0312 |
| T2022      | xgboost       |          0.8736 |          290.98 |                       0.0293 |
| T2022      | tabular_mlp   |          0.8725 |          289.61 |                       0.0314 |
| T2023      | mean          |          0.8392 |          346.79 |                       0.0906 |
| T2023      | ridge         |          0.8644 |          302.04 |                       0.0448 |
| T2023      | elastic_net   |          0.8641 |          301.77 |                       0.0456 |
| T2023      | random_forest |          0.8643 |          300.25 |                       0.0488 |
| T2023      | hist_gb       |          0.8642 |          295.58 |                       0.0494 |
| T2023      | lightgbm      |          0.8636 |          295.1  |                       0.0486 |
| T2023      | xgboost       |          0.8642 |          296.31 |                       0.0504 |
| T2023      | tabular_mlp   |          0.8631 |          295.68 |                       0.0456 |

### EARF ablation table


| Condition               | Access    | Conformal      |    MAE |   MAE SD |   Worst-group MAE |   PICP90 |   MPIW |
|:------------------------|:----------|:---------------|-------:|---------:|------------------:|---------:|-------:|
| erm                     | none      | marginal       | 82.574 |    0.637 |            90.676 |   0.8627 | 295.84 |
| weight_only             | unlabeled | marginal       | 82.916 |    0.096 |            90.87  |   0.8629 | 295.52 |
| dro_only                | none      | marginal       | 82.888 |    0.433 |            90.645 |   0.8625 | 295.79 |
| dro_group_conformal     | none      | group          | 82.888 |    0.433 |            90.645 |   0.8599 | 294.06 |
| full_source_only        | none      | group          | 82.69  |    0.246 |            90.404 |   0.8598 | 294.8  |
| full_transductive       | unlabeled | group          | 83.455 |    0.242 |            91.988 |   0.861  | 297.82 |
| full_weighted_conformal | unlabeled | group_weighted | 83.455 |    0.242 |            91.988 |   0.8571 | 295.21 |

### Distribution-shift table


| Pair       |   Mean PSI |   Max PSI |   Domain AUC |   Target standardized shift |
|:-----------|-----------:|----------:|-------------:|----------------------------:|
| 2018->2020 |     0.0672 |    1.0442 |       0.885  |                     -0.1212 |
| 2018->2021 |     0.0931 |    1.0599 |       0.8685 |                      0.011  |
| 2018->2022 |     0.0983 |    1.0658 |       0.8764 |                      0.0749 |
| 2018->2023 |     0.0942 |    1.0647 |       0.8902 |                      0.0342 |
| 2020->2021 |     0.0203 |    0.0452 |       0.6478 |                      0.1453 |
| 2020->2022 |     0.0247 |    0.0752 |       0.6528 |                      0.2017 |
| 2020->2023 |     0.0199 |    0.0662 |       0.6711 |                      0.1658 |
| 2021->2022 |     0.006  |    0.0325 |       0.5943 |                      0.0609 |
| 2021->2023 |     0.0089 |    0.0514 |       0.6276 |                      0.0231 |
| 2022->2023 |     0.0056 |    0.0334 |       0.5824 |                     -0.0427 |
<!-- AUTO_RESULTS_END -->

The final tables are inserted by `scripts/build_paper_results.py` after the
research run. The narrative below is written against those artifacts; no
number is asserted before it is read from a generated report.

### 5.1 Temporal generalization

Mean RPD across the grid was **0.0954** (range 0.0083 to 0.206); every
model-protocol value was positive. The mechanical H1 status is **observed**.
Between-model RPD ranges were 0.0520 (2020), 0.0045 (2021), 0.0066 (2022), and
0.0057 (2023). Under the pre-specified 0.10 threshold, H3 is **inconclusive**:
the model families do not diverge substantially. The earlier prototype's claim
that the MLP degrades far more than linear models is not reproduced. The MLP
was the best model in the 2020 protocol (MAE 78.08) and competitive in 2023
(MAE 82.68).

### 5.2 Geographic generalization

Leave-one-region-out mean MAE ranged from 81.82 (LightGBM) to 83.35 (Ridge),
with between-region standard deviations of 2.57–3.07 MAE points. Norte was the
easiest held-out region for every model; Sudeste was the hardest for the tree
ensembles, Centro-Oeste for Ridge, and Sul for the MLP. The regional spread is
modest relative to the temporal degradation.

### 5.3 Socioeconomic and intersectional error

The maximum disparity ratio among learned models was **1.236** (parental
education), followed by income (1.16) and school type (1.18); the mean
predictor's ratio was 1.635 and is retained only as a reference. H2 is
**observed** under the descriptive criterion. Crucially, every learned model had
negative excess MAE relative to the source-trained group-mean baseline (about
−9 to −15 points), so raw group differences mix model error with greater
within-group score dispersion. Intersectional worst groups included
`High | Norte` (income × region) and `Medium | Privada` (income × school), with
ratios around 1.23–1.38.

### 5.4 Calibration

For the 2023 temporal protocol, marginal conformal coverage for learned models
was **0.863–0.864** at a nominal 90%, with mean interval widths of 295–302
points. Group-conditional intervals had overall coverage 0.857–0.861 and
worst income-group coverage deviations of 0.045–0.050. With marginal intervals,
income-group coverage ranged from about 0.815 (High) to 0.890 (Low);
group-conditional calibration improved High-group coverage to about 0.90 but
reduced Low-group coverage to about 0.85. The calibration therefore changes the
direction of the disparity without equalizing coverage. Because temporal
exchangeability fails, these are empirical coverage rates, not finite-sample
guarantees.

### 5.5 EARF ablation

On the 2023 target, ERM had MAE **82.574** and worst-group MAE **90.676**. The
full transductive composite had MAE **83.455** and worst-group MAE **91.988**
(delta +1.312; seed deltas +1.315, +2.384, +0.235). The source-only full
condition had MAE 82.690 and worst-group 90.404; Group-DRO alone had MAE 82.888
and worst-group 90.645; density weighting alone had MAE 82.916 and worst-group
90.870. The best temporal baseline, HistGradientBoosting, had MAE 82.373 and
worst-group 90.193. Weighted conformal calibration did not improve coverage
(0.857 vs 0.861 for group-conditional). The mechanical H4 status is
**not_supported**. The combination of density weighting, Group-DRO, and the
variance penalty did not improve worst-group error; the result is a negative
finding for the composite, not evidence for a novel method.

## 6. Discussion

The study separates three questions that are often conflated:

1. **Is the model accurate on average?** MAE and R² answer this.
2. **Does accuracy survive deployment?** Forward RPD and LORO answer this.
3. **Is the error distributed unequally?** Per-group metrics and worst-group
   MAE answer this, with the group-mean baseline separating difficulty from
   model error.

A model can be best on average and worst for a subgroup; a subgroup can have a
higher MAE because its scores are more dispersed. Reporting both the raw MAE
and the excess over a group-mean baseline makes that distinction visible.

The pattern of results may support some hypotheses and not others. In
particular, a composite robustness framework is not guaranteed to beat its
components. If the ablation shows mixed or negative results, the correct
conclusion is that the combination is not supported in this setting, not that
the experiment failed.

## 7. Limitations

- 2019 is missing from the local collection.
- 2024/2025 cannot be linked at the individual level.
- The analysis uses a 50,000-candidate sample per year, not the full population.
- TRI scale equating is imperfect; temporal degradation mixes scale drift and
  genuine change in \(P(Y\mid X)\).
- Conformal coverage on a future year is empirical, not guaranteed.
- Socioeconomic results are observational and not causal.
- Hyperparameter tuning uses a small grid; a larger search could change model
  rankings.
- Group definitions are coarse; small intersectional cells are excluded.
- EARF is a composite of existing methods; the study does not claim algorithmic
  novelty.

## 8. Conclusion

ExamShift provides a reproducible evaluation of how predictive models behave
when educational data shift across years, regions, and socioeconomic groups. It
contributes a leakage-audited benchmark, a difficulty-adjusted subgroup
analysis, and a transparent ablation of a composite robustness framework. The
next steps are to add 2019, obtain legally linkable recent editions, pre-register
a confirmatory analysis, and test external validity on a second assessment.

## Reproducibility

Code, configurations, tests, and reporting scripts are in the repository.
Reports record the configuration fingerprint, package versions, seeds, tuning
trials, data provenance, and per-row predictions. `scripts/verify_reports.py`
recomputes the reported metrics. Raw microdata are not redistributed.

## References

See `REFERENCES.bib`. Key references include Hashimoto et al. (2018), Duchi and
Namkoong (2021), Sagawa et al. (2020), Shimodaira (2000), Gretton et al. (2012),
Vovk et al. (2005), Tibshirani et al. (2019), Romano et al. (2019), Arjovsky et
al. (2019), and Koh et al. (2021).
