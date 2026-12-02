# Limitations — ExamShift

This document separates limitations that are inherent to the data, limitations
of the experimental design, and limitations of the current implementation.

## 1. Data limitations

### 1.1 Missing 2019 edition

The local collection does not contain the 2019 microdata. The expanding-window
protocol therefore jumps from 2018 to 2020. This is a documented gap, not an
imputed year. A complete reproduction should obtain 2019 from INEP and re-run
the temporal protocols.

### 1.2 2024 and 2025 cannot be linked at the individual level

The 2024/2025 releases separate `PARTICIPANTES` (registration and socioeconomic
questionnaire) from `RESULTADOS` (scores and school context). INEP states that
`NU_SEQUENCIAL` and `NU_INSCRICAO` are distinct and cannot be used to relate
the files. ExamShift therefore performs only aggregate analyses for these
editions. It does not attempt order-based linkage, probabilistic matching, or
re-identification.

Consequences:

- no individual-level model evaluation for 2024/2025;
- no SES-score individual association for those years;
- aggregate comparisons are ecological and cannot support individual-level
  claims.

### 1.3 Sampling

The main research results use a fixed reservoir sample of 50,000 candidates
per year, not the full population. The sample is large enough for stable MAE
estimates but may miss rare subgroups. The `full` profile raises the sample to
250,000; it is still not the complete population. Sampling uncertainty is
partially captured by bootstrap intervals, but not by repeatedly redrawing the
sample.

### 1.4 Coding changes

Two coding changes were found in the official dictionaries and harmonized:

- `TP_ESTADO_CIVIL` (2018 vs 2020+);
- `TP_ESCOLA` (2018: 3=Exterior, 4=Privada; 2020+: 3=Privada, 4=Exterior).

Other fields may have undocumented coding or skip-pattern changes. The
harmonizer records missingness and the data-quality report exposes it. Residual
risk remains, especially for `TP_ENSINO`, whose missingness differs sharply
across editions.

### 1.5 Psychometric scale comparability

ENEM scores are on a TRI scale that is equated across editions, but equating is
not perfect. Changes in the candidate population, test composition, and
post-pandemic learning disruption can alter the conditional distribution
\(P(Y\mid X)\). The project measures predictive degradation; it does not
identify how much is due to scale drift versus genuine change in the
score-generating process.

### 1.6 Observational data

Socioeconomic and school variables are observational. The analysis does not
identify causal effects. “Worst-group MAE” is a predictive diagnostic, not a
normative fairness verdict.

## 2. Design limitations

### 2.1 Exchangeability and conformal coverage

Split conformal prediction has a finite-sample marginal guarantee under
exchangeability. Temporal deployment violates exchangeability. Target-year
coverage is therefore **empirical**, not guaranteed. Group-conditional
calibration improves subgroup coverage on the source distribution but does not
restore a target-year guarantee. Weighted conformal calibration relies on a
covariate-shift assumption that may fail under concept shift.

### 2.2 Hyperparameter tuning

Tuning uses a small deterministic grid (with optional Optuna) and a source-only
validation split. A larger search could change the ranking of models. The
target year is never used for tuning, which is methodologically correct but
means the reported models are not optimised for the target year.

### 2.3 Multiple comparisons

Many models, years, and subgroup metrics are reported. Pairwise temporal tests
use Holm correction within a protocol, but the broader analysis is exploratory.
The hypothesis statuses in the dashboard are descriptive summaries, not
pre-registered confirmatory tests.

### 2.4 Geographic protocol

Leave-one-region-out removes region identifiers from the predictor matrix to
make the held-out region genuinely unseen. This also removes information that
could legitimately be available at deployment if the model were trained with
all regions. The protocol measures transfer under a particular covariate
support, not the best achievable regional model.

### 2.5 Group definitions

Income, parental education, school type, and region are coarse groupings.
Within-group heterogeneity is substantial. Intersectional cells are only
reported when they meet a minimum size (default 100), which can hide small and
potentially vulnerable groups.

### 2.6 Model families

The baselines are standard and deliberately modest. The MLP is small and
CPU-friendly. Results may not generalize to larger architectures, foundation
models, or target-specific feature engineering.

### 2.7 No causal or policy evaluation

The project does not estimate the effect of a policy, school intervention, or
income transfer. It does not support claims that a socioeconomic variable
“determines” a score.

## 3. EARF-specific limitations

- EARF is a composite of existing methods: density weighting, Group-DRO, a
  subgroup-variance penalty, and conformal calibration. It is not claimed to be
  algorithmically novel.
- The transductive conditions use unlabeled target covariates. This is a
  different access protocol from source-only deployment and is reported
  separately.
- The density-ratio estimator is a logistic discriminator with clipping. It can
  be unstable when the covariate distributions overlap poorly.
- The Group-DRO update uses income groups only in the current runs. Other
  environment definitions (region, school type, intersections) are not part of
  the main ablation.
- The variance penalty is computed on minibatch group losses and can be noisy.
- The ablation may show that the full composite is worse than a component. That
  is a valid result and must not be hidden by selecting a favorable condition
  on the target year.

## 4. Implementation limitations

- CPU-only training; no GPU is required, but large neural models are out of
  scope.
- The code uses a fixed 15% source-calibration split for conformal prediction;
  a different split could change interval widths.
- Bootstrap intervals resample rows or states; they do not refit the model.
- Ridge regression occasionally emitted an ill-conditioned-design warning on the
  one-hot matrix. The design is collinear (some categories are rare or constant),
  but the L2 penalty keeps the solution defined. Report the warning; do not treat
  it as a convergence failure.
- The dashboard is a reporting layer, not a training environment.
- MLflow and Optuna are optional; if unavailable, the pipeline uses JSONL
  logging and a deterministic grid.
- The 2025 ZIP extraction depends on a local archive whose provenance is
  recorded in the manifest. The raw archive is not redistributed.

## 5. What would strengthen the study

1. Obtain 2019 and add it to the expanding-window protocol.
2. Obtain a legally linkable 2024/2025 release, or restrict claims to aggregate
   ecological analysis.
3. Pre-register the primary metric, subgroup definitions, and decision rules
   before a confirmatory run.
4. Replicate on another national assessment or on a different psychometric
   scale.
5. Add a proper semi-synthetic benchmark where the shift mechanism is known,
   to separate covariate shift from concept shift.
6. If proposing a new algorithm, compare it with Group-DRO, importance
   weighting, and conformal baselines under identical access protocols and
   report negative results.
