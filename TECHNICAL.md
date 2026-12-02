# Research and reproduction

The target is `NU_NOTA_MT` (mathematics score). Predictors are pre-exam covariates. The primary split expands forward from the oldest available edition, with source-only fitting, tuning and calibration. Geographic and socioeconomic studies are separate protocols. INEP editions 2018 and 2020–2023 are individual-level. The available records lack 2019, and the split 2024/2025 releases contribute aggregate comparisons only.

See the [methodology](METHODOLOGY.md), [variable dictionary](DATA_DICTIONARY.md), [decision record](docs/DECISIONS.md), [literature](LITERATURE_REVIEW.md), and [references](REFERENCES.bib). Baselines span mean, Ridge, Elastic Net, tree ensembles and a tabular MLP. EARF combines density weighting, group training and conformal calibration in an ablation. Evaluation uses MAE in score points, relative performance degradation (RPD) against held-out source MAE, and interval coverage. See the methodology for bootstrap, paired testing and multiplicity adjustments.

The [temporal JSON](reports/experiment_a_temporal_research.json) reports mean RPD about 9.5% and a maximum within-protocol model spread near 0.052. The MLP was competitive in 2020. The [EARF JSON](reports/experiment_d_earf_ablation_research.json) and [final report](FINAL_REPORT.md) document the unconfirmed worst-group improvement, including the Group-DRO-only and source-only variants. Subgroup error, within-group dispersion and changing calibration are discussed in the [limitations](LIMITATIONS.md). The [manuscript](RESEARCH_PAPER.md) and [actual run record](EXPERIMENT_LOG.md) preserve detail. [Interactive RPD plot](reports/figures/temporal_rpd_research.html).

## Obtain data and run

Install the distribution as described in the README and run the following scripts from the project root. The package exposes the existing `src` imports used by the scripts and dashboard.

Follow the [data layout](data/README.md) and [reproducibility guide](REPRODUCIBILITY.md). Download the appropriate official editions from [INEP](https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/enem), extract or register them with the downloader, and run from the project root. The `development` and `research` profiles use 10,000 and 50,000 candidates per edition. The main temporal analysis uses seeds 42–44. The `full` profile is a separate scale configuration.

```sh
python scripts/download_data.py --check
python -m pytest -q
python scripts/run_experiments.py --profile research --experiment all
python scripts/verify_reports.py --profile research
```

This release includes aggregate reports, figures, validation summaries and the official-file checksum manifest. Individual extracts, candidate predictions and raw logs stay local. Prediction-based verification and data-dependent tests need regenerated local artifacts. A synthetic fallback exists for explicit pipeline testing and yields a different evidence record. See the [MIT code license](LICENSE) and INEP for the source data.
