# Methodological Decisions and Rationale

This file records decisions that a reader or future contributor should not
have to infer from code. It is not a claim that every decision is optimal; it
documents the trade-off taken.

## Data

1. **2019 is not imputed.** The local collection lacks the 2019 edition. The
   temporal protocols jump from 2018 to 2020. Imputing a missing national
   cohort would fabricate data.
2. **2024/2025 are aggregate-only.** INEP states that `NU_SEQUENCIAL` and
   `NU_INSCRICAO` are distinct. No order-based, probabilistic, or hash-based
   linkage is attempted. Doing so would risk re-identification and invalid
   individual-level inference.
3. **2018 coding is harmonized explicitly.** `TP_ESTADO_CIVIL` and `TP_ESCOLA`
   use different codes in 2018 and 2020+. The mappings are in
   `src/utils/constants.py` and tested. Without them, a pooled model would
   silently learn wrong categories.
4. **The 2025 ZIP is used only after integrity checking.** `unzip -t` reported
   no errors. The local SHA-256 is recorded in the manifest. The archive is not
   redistributed.
5. **Sampling is fixed-seed reservoir sampling after eligibility filtering.** A
   sample drawn before filtering would under-represent present candidates.
6. **School-context features are included for 2018–2023.** They are pre-exam
   school attributes and are methodologically permissible. They are absent from
   the 2024/2025 participant files.

## Leakage and evaluation

7. **Other exam scores are leakage for the primary task.** CN, CH, LC, essay,
   competencies, answer strings, answer keys, and booklet codes are forbidden.
   The secondary target (mean of objective scores) is a separate future task.
8. **Derived group columns are not predictors.** Income tier, region, school
   labels, and similar columns are evaluation groups only.
9. **RPD is relative to a held-out source-calibration split**, not to the
   training-set fit. Training-set MAE is an over-optimistic baseline and makes
   degradation look larger. This is a deliberate change from the initial
   prototype.
10. **A 15% source-calibration split is reserved before fitting/tuning.** This
    keeps conformal calibration independent of the final model fit. The target
    year is never used.
11. **Tuning uses the most recent source year as validation** when at least two
    source years are available; otherwise a seeded 80/20 split. This mirrors
    forward deployment without touching the target year.
12. **LORO removes state identifiers from the predictor matrix.** Otherwise the
    held-out region is represented by an unseen category or an arbitrary
    ordinal code, and the protocol no longer tests geographic transfer.
13. **Group-mean baselines separate difficulty from model error.** A group with
    a wider score distribution will have a higher MAE even for a good model.
    `excess_mae` subtracts the source-trained group-mean baseline.
14. **Conformal target-year coverage is empirical.** Temporal exchangeability
    fails; the project does not claim a finite-sample guarantee on the target
    year.

## Models and statistics

15. **The model set is deliberately standard.** Mean, Ridge, Elastic Net,
    Random Forest, HistGradientBoosting, LightGBM, XGBoost, and a small MLP.
    The goal is comparison, not architectural novelty.
16. **The final temporal protocol uses three seeds; earlier protocols use one.**
    This balances compute cost against the need to report seed variability for
    the most recent deployment.
17. **H3 is operationalized as a between-model RPD range above 0.10 within a
    protocol.** The original prototype's claim that the MLP degrades much more
    than linear models is not treated as established. If the between-model range
    is small, H3 is reported as inconclusive even if individual model pairs
    differ. The metric is computed before the final summary is written.
18. **H4 requires both a negative mean worst-group delta and negative deltas in
    every seed.** A single favorable seed is not sufficient.
19. **H2 is summarized over learned models, with the mean predictor kept only
    as a reference.** The mean predictor's disparity reflects group score
    dispersion, not model bias.
20. **Pairwise tests use Holm correction within a protocol.** The broader
    analysis remains exploratory; dashboard statuses are not confirmatory.
21. **Bootstrap intervals resample states (clusters) where possible.** Rows
    within a state are not independent; a row bootstrap would understate
    uncertainty.
22. **Test-year labels never select the reported winner.** All conditions are
    reported, including those that fail.

## EARF

20. **EARF is framed as a composite framework, not a novel algorithm.** The
    components are existing methods. The contribution under test is the
    component-level ablation in this educational shift setting.
21. **Source-only and transductive-unlabeled access are separate protocols.**
    The transductive conditions use unlabeled target covariates for density
    ratios; the source-only conditions do not. Mixing them would make the
    comparison uninterpretable.
22. **The full composite is not assumed to win.** The development run showed
    mixed/negative results. The research run reports the observed direction,
    confidence intervals, and failed conditions.
23. **The variance penalty uses minibatch group losses.** This is noisy; it is
    an experimental component, not a theoretically optimal estimator.

## Documentation and dashboard

24. **All dashboard numbers come from JSON/Parquet artifacts.** No hardcoded
    result is displayed. Missing artifacts show the command needed to generate
    them.
25. **Hypothesis statuses are mechanical.** `observed` means the pre-specified
    descriptive pattern appeared; it is not a causal claim or a confirmatory
    test.
26. **No candidate identifiers are displayed.** Identifiers are retained only
    for internal verification.
27. **AI-generated code and researcher decisions are recorded separately** in
    `docs/AI_CONTRIBUTIONS.md`.
