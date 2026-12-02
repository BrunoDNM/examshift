# Contributions and Provenance

The user requested an autonomous research-and-development effort and explicitly
asked that the work not stop at a plan. This file separates the human
researcher's decisions from the AI agent's implementation work and records what
is, and is not, claimed as an original intellectual contribution.

## Researcher (human) contributions

- Defined the scientific question: temporal, geographic, and socioeconomic
  robustness of ML models on ENEM microdata.
- Specified the four hypotheses (H1–H4), the primary prediction task
  (Mathematics score), the baseline families, the three shift experiments, and
  the EARF investigation.
- Required strict leakage controls, multiple seeds, statistical testing,
  calibration analysis, a dashboard, automated tests, and honest reporting of
  negative results.
- Required full documentation, reproducibility, and a clear separation between
  observed results, hypotheses, and limitations.
- Granted autonomy to audit, refactor, and correct the existing prototype.

## AI agent contributions

- Audited the existing prototype and found: missing `RESEARCH_PAPER.md` and
  `LIMITATIONS.md`; reports only at the development profile; hardcoded dashboard
  claims; unlabeled transductive use of target covariates in EARF; no
  source-only comparison; and an undocumented 2018/2020 coding change.
- Built the configuration layer, data manifest, 2024/2025 aggregate loaders,
  data-quality reports, year-specific schema validation, and leakage-safe
  feature catalogue.
- Identified and fixed the 2018 `TP_ESTADO_CIVIL` and `TP_ESCOLA` coding
  reversals using the official INEP dictionaries.
- Implemented source-only tuning, source-calibration splits, cluster bootstrap
  intervals, Holm correction, paired tests, weighted conformal calibration, and
  the EARF ablation with explicit access protocols.
- Executed the real-data experiments and generated the reports, predictions,
  figures, dashboard, and verification scripts.
- Wrote the documentation, including the negative/mixed findings where the
  evidence did not support a hypothesis.

## Original intellectual contributions

The project does **not** claim a new algorithm. The following are the
substantive contributions of this version:

1. A reproducible, leakage-audited benchmark for multi-year ENEM distribution
   shift, including explicit harmonization of edition-specific codes.
2. A temporal/geographic/socioeconomic evaluation that separates model error
   from intrinsic group difficulty using source-trained group-mean baselines.
3. A component-level ablation of a composite robustness framework under two
   clearly labeled access protocols (source-only vs transductive-unlabeled).
4. An honest empirical conclusion about whether the composite helps, including
   conditions where it does not.
5. A literature-gap analysis that identifies what would be required for a
   genuinely novel methodological contribution.

Any future claim of algorithmic novelty would require a new formulation and a
comparison against the existing Group-DRO, importance-weighting, and conformal
baselines under identical protocols. The current evidence does not support such
a claim.

## Provenance

- Initial prototype: imported as commit `53d1979` before the audit.
- Subsequent changes: tracked in git with descriptive commit messages.
- Experiments: see `reports/run_log_<profile>.jsonl`, report JSON files, and
  `EXPERIMENT_LOG.md`.
- Data: official INEP public microdata; local SHA-256 digests in
  `data/manifests/data_manifest.json`.
- Synthetic data are used only in unit tests and explicit pipeline smoke tests;
  reports label synthetic fallback runs.
