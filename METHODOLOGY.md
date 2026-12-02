# Methodology — ExamShift

## 1. Problem statement

Let \(X\) be the pre-exam information available for a candidate and
\(Y = \text{NU\_NOTA\_MT}\) the Mathematics score on the ENEM TRI scale.
A model \(f_\theta\) is trained on source years \(\mathcal{S}\) and deployed on
a target year, region, or socioeconomic population \(\mathcal{T}\).

The research question is:

> Can models trained on historical educational microdata maintain predictive
> accuracy, calibration, and subgroup robustness when the deployment population
> differs from the training population?

This is a study of **distribution shift**, not a claim that socioeconomic
variables cause scores. All subgroup results are descriptive associations.

## 2. Hypotheses

**H1 — Temporal degradation.** Forward evaluation on later editions produces
positive relative performance degradation (RPD) for at least some models and
years. RPD is defined relative to a held-out source calibration split, not to
the training-set fit:

\[
\mathrm{RPD}_{s \to t}
= \frac{\mathrm{MAE}_t(f_{\theta_s}) - \mathrm{MAE}_{s,\mathrm{cal}}(f_{\theta_s})}
       {\mathrm{MAE}_{s,\mathrm{cal}}(f_{\theta_s})}.
\]

**H2 — Heterogeneous subgroup error.** Error distributions differ across
income, parental-education, school, and regional groups. This is measured with
per-group MAE, worst-group MAE, the worst/best disparity ratio, and a
group-mean difficulty baseline. A group can have a higher MAE because its
scores are intrinsically more dispersed; `excess_mae` subtracts the error of a
source-trained group-mean predictor to separate those phenomena.

**H3 — Model divergence.** Model families do not necessarily degrade in the
same way. We compare the range of RPD across model families and years.

**H4 — Adaptive robustness.** A composite framework (EARF) may reduce
worst-group error relative to ERM. The hypothesis is tested against the
observed direction, paired uncertainty intervals, and ablation conditions; a
negative result is reported as such. For the mechanical status, H4 requires a
negative mean worst-group delta and a negative delta in every seed.

For H3, the mechanical criterion is a **between-model RPD range above 0.10
within a protocol**. This prevents a large across-year range for one model from
being mistaken for divergence between model families.

These are propositions under test. The dashboard labels them as
`observed`, `inconclusive`, `not_observed`, or `not_supported`; it does not
describe them as confirmed causal findings.

## 3. Data and harmonization

### 3.1 Editions

- Individual-level modelling: 2018, 2020, 2021, 2022, 2023.
- 2019 is absent from the local collection.
- 2024 and 2025: separate `PARTICIPANTES` and `RESULTADOS` files. INEP states
  that `NU_SEQUENCIAL` and `NU_INSCRICAO` cannot link the bases. These editions
  are used only for aggregate score and marginal analyses.
- The official 2025 ZIP was already present locally; its integrity was checked
  with `unzip -t` and its SHA-256 is recorded in the data manifest.

### 3.2 Harmonization

`ENEMHarmonizer` performs:

1. string normalization and type casting;
2. year-specific code harmonization for `TP_ESTADO_CIVIL` and `TP_ESCOLA`
   (the 2018 and 2020+ dictionaries use different codes; see
   `DATA_DICTIONARY.md`);
3. derivation of macroregion, income tier, parental-education tier, race,
   school type, school dependency, and school location;
4. secondary-target construction;
5. filtering to valid primary targets;
6. schema validation and quality-report generation.

### 3.3 Sampling

A fixed reservoir sample is drawn after the eligibility filter
(`TP_PRESENCA_MT=1`, `IN_TREINEIRO=0`, `NU_NOTA_MT>0`) with seed 42.
Profiles: 10,000 (`development`), 50,000 (`research`), 250,000 (`full`)
candidates per individual-level year. Cached Parquet metadata records the
schema version, sample size, seed, source path, source size, and source mtime.

## 4. Prediction task and leakage controls

### 4.1 Primary task

Predict `NU_NOTA_MT` from pre-exam demographic, school-context, and
socioeconomic questionnaire fields. The secondary task (mean of the four
objective scores) is defined for future work.

### 4.2 Forbidden information

- other exam scores: CN, CH, LC, essay, competencies;
- answer strings and answer keys;
- booklet codes;
- post-exam status fields;
- any derived group column or target-derived feature.

The guard `assert_no_data_leakage` / `assert_valid_predictors` runs before
preprocessing. It treats other exam scores as leakage for the primary task,
not merely as “additional features.”

### 4.3 Availability at prediction time

All retained predictors are collected at registration or in the
socioeconomic questionnaire before the exam. `TP_ANO_CONCLUIU` is a
year-relative index. School-context fields describe the school the candidate
attended; they are pre-exam attributes in the monolithic releases.

## 5. Preprocessing

- Numeric: median imputation fitted on the training split; optional
  standardization for linear and neural models.
- Categorical: one-hot encoding with `handle_unknown="ignore"` for linear and
  neural models; deterministic ordinal encoding for tree models.
- Missing categories are mapped to an explicit `Unknown` token; empty strings
  and the literal `"nan"` are normalized.
- The preprocessor is fitted on source training data only. Target-year data are
  transformed with the fitted encoder; unknown categories are ignored.
- LORO models exclude `SG_UF_PROVA` and `SG_UF_ESC` from the predictor matrix
  so that the held-out region is genuinely unseen.

## 6. Models and tuning

### 6.1 Baselines

- `mean`: training mean;
- `ridge`: L2 linear regression;
- `elastic_net`: L1+L2 linear regression;
- `random_forest`: random forest;
- `hist_gb`: scikit-learn histogram gradient boosting;
- `lightgbm`, `xgboost`: gradient-boosted trees;
- `tabular_mlp`: two-hidden-layer PyTorch MLP with BatchNorm, dropout, and
  source-validation early stopping.

### 6.2 Source-only tuning

For each temporal protocol, the source years are split into:

1. a **model-fitting set** (85% of source rows, stratified by year and income);
2. a **conformal-calibration set** (15%, never used for fitting or tuning).

Within the model-fitting set, hyperparameters are selected on a source-only
validation split: the most recent source year when at least two source years
are available, otherwise a seeded 80/20 split. The target year is never used.
The selected model is then refit on the full model-fitting set. Tuning uses a
small deterministic grid by default; Optuna is supported as an optional
backend. Every candidate and validation MAE is stored in the report.

### 6.3 Seeds

The final expanding-window protocol (2018–2022 → 2023) uses three seeds
(42, 43, 44) in the research profile. Earlier protocols use one seed for
compute control. EARF conditions use the same three seeds. Per-seed metrics
and mean/standard deviation are reported.

## 7. Experimental protocols

### 7.1 Experiment A — temporal generalization

Expanding-window forward evaluation:

| Protocol | Train years | Test year |
| :--- | :--- | :--- |
| T2020 | 2018 | 2020 |
| T2021 | 2018, 2020 | 2021 |
| T2022 | 2018, 2020, 2021 | 2022 |
| T2023 | 2018, 2020, 2021, 2022 | 2023 |

No future year enters feature selection, preprocessing, tuning, or calibration.

### 7.2 Experiment B — geographic generalization

Leave-one-macroregion-out on the 2023 cohort: train on four regions, test on
the fifth. State identifiers are excluded from the predictor matrix. Per-state
MAE is reported for held-out states with at least 50 observations. Regional
error variability is summarized as the standard deviation of fold MAEs.

### 7.3 Experiment C — socioeconomic analysis

Using the final temporal predictions (2018–2022 → 2023), we compute per-group
metrics for income, parental education, school type, school dependency,
location, state, and selected intersections. Intersections require at least
100 observations. For each group we report:

- model MAE, RMSE, and R²;
- worst-group MAE and disparity ratio;
- Kruskal–Wallis test of absolute-error distributions;
- group-mean baseline MAE and excess MAE;
- conformal coverage and interval width.

### 7.4 Experiment D — EARF ablation

EARF conditions:

| Condition | Optimization | Target access | Conformal |
| :--- | :--- | :--- | :--- |
| `erm` | ERM | source-only | marginal |
| `weight_only` | density-weighted ERM | unlabeled target | marginal |
| `dro_only` | Group-DRO | source-only | marginal |
| `dro_group_conformal` | Group-DRO | source-only | group |
| `full_source_only` | DRO + variance penalty | source-only | group |
| `full_transductive` | DRO + variance + density weights | unlabeled target | group |
| `full_weighted_conformal` | full + weighted conformal | unlabeled target | group-weighted |

The transductive conditions use **unlabeled** target covariates to estimate
\(p_T(x)/p_S(x)\); target labels are never used. The source-only conditions
never see target covariates. Results from the two access protocols are
reported separately.

## 8. EARF formulation

For a minibatch, let \(\ell_i = (f_\theta(x_i)-y_i)^2\), let
\(w_i\) be an optional density-ratio weight, and let \(g(i)\) be the
socioeconomic environment. The training loss is

\[
\mathcal{L}
= \sum_{k=1}^{K} q_k \hat{R}_k(\theta)
+ \lambda_{\mathrm{var}} \operatorname{Var}_k(\hat{R}_k)
+ \lambda_{\mathrm{reg}} \|\theta\|_2^2,
\]

where

\[
\hat{R}_k(\theta)
= \frac{1}{|S_k|} \sum_{i \in S_k} w_i \ell_i.
\]

The environment weights \(q\) are updated at the end of each epoch with
exponentiated gradient ascent:

\[
q_k^{(t+1)}
= \frac{q_k^{(t)} \exp(\eta \hat{R}_k(\theta^{(t)}))}
       {\sum_j q_j^{(t)} \exp(\eta \hat{R}_j(\theta^{(t)}))}.
\]

EARF reserves its own internal validation and calibration folds from the full
source training set, so it can use more source rows than the external-split
temporal baselines. A source-validation fold is used for early stopping; a
separate source-calibration fold is used for conformal residuals. The network is
a small two-hidden-layer MLP. The effective training sample and the access
protocol are recorded for every condition.

This is a **composite** of known methods (density weighting, Group-DRO, a
variance penalty, and conformal calibration). The contribution under test is
the empirical decomposition of which components help in this educational
shift setting, not a claim that the combination is a new algorithm.

## 9. Uncertainty and calibration

Split conformal prediction uses absolute residuals on the source-calibration
split:

\[
\hat{C}(x) = [\hat{y}(x) - \hat{q}_{1-\alpha},\; \hat{y}(x) + \hat{q}_{1-\alpha}],
\]

with the finite-sample rank correction
\(\lceil (n+1)(1-\alpha)\rceil/n\). Group-conditional quantiles are computed
when a group has at least 10 calibration observations. Weighted conformal
calibration uses density-ratio weights on the source calibration residuals.

Because temporal deployment is not exchangeable with the source calibration
set, target-year coverage is **empirical**, not a finite-sample guarantee.
Coverage is reported overall and by group, together with interval width.
Classification calibration metrics (ECE, Brier score) are not applied to this
regression task.

## 10. Statistical evaluation

- MAE, RMSE, R², median absolute error, and mean signed error.
- Cluster bootstrap by state for test-MAE confidence intervals.
- Paired Wilcoxon signed-rank tests on absolute errors for model comparisons,
  with Holm–Bonferroni correction within each protocol.
- Matched-pairs rank-biserial effect size.
- Paired cluster-bootstrap intervals for EARF-minus-ERM MAE differences.
- Kruskal–Wallis tests for group error differences.
- Per-seed mean and standard deviation.
- Descriptive shift statistics: PSI, Wasserstein distance, KS test, chi-square
  test for categorical variables, RBF-kernel MMD, and a cross-validated domain
  classifier AUC.

No test-year labels are used for model selection, early stopping, or choosing
which condition to report as the winner.

## 11. Reproducibility

Every experiment writes:

- a JSON report with configuration fingerprint, environment, seeds, metrics,
  tuning trials, and data provenance;
- a predictions Parquet with row-level `y_true`, `y_pred`, intervals, and
  evaluation groups (identifiers are retained only for verification and are
  not displayed);
- an entry in `reports/run_log_{profile}.jsonl` (and optionally MLflow);
- a data-quality JSON per extracted year;
- a data manifest with local file sizes and SHA-256 digests.

`scripts/verify_reports.py` recomputes reported MAE/RMSE/R² from the saved
predictions.

## 12. What this methodology does not establish

- It does not identify causal effects of income, parental education, or school
  type on achievement.
- It does not establish that a model is fair in a normative sense; disparity
  ratios are descriptive.
- It does not guarantee conformal coverage under temporal concept shift.
- It does not cover 2019 (missing) or individual-level 2024/2025 (not
  linkable).
- It does not claim that EARF is superior; the ablation may support a negative
  or mixed conclusion.
