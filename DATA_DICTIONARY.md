# Data Dictionary and Harmonization Specification — ENEM 2018–2025

This document records the variables used by ExamShift, the years in which they
are available, the coding changes found in the official INEP dictionaries, and
the transformations applied by `src/harmonization/harmonizer.py`.

## 1. Data availability in the local collection

| Edition | Local status | Structure | Individual-level modelling | Notes |
| :--- | :--- | :--- | :--- | :--- |
| 2018 | available | monolithic CSV | yes | 76 columns; Q001–Q027 |
| 2019 | **missing** | — | no | not present locally; documented gap |
| 2020 | available | monolithic CSV | yes | Q001–Q025 |
| 2021 | available | monolithic CSV | yes | Q001–Q025 |
| 2022 | available | monolithic CSV | yes | Q001–Q025 |
| 2023 | available | monolithic CSV | yes | Q001–Q025 |
| 2024 | available | PARTICIPANTES + RESULTADOS | **no** | files are not individually linkable |
| 2025 | available | PARTICIPANTES + RESULTADOS | **no** | extracted from the official local ZIP |

Full-file row counts observed during the local audit (before filtering):

| Edition | Rows read | Candidates with `NU_NOTA_MT > 0` |
| :--- | ---: | ---: |
| 2018 | 5,513,733 | 3,905,085 present at the Mathematics test |
| 2020 | 5,783,109 | 2,597,440 present |
| 2021 | 3,389,832 | 2,245,844 present |
| 2022 | 3,476,105 | 2,355,395 present |
| 2023 | 3,933,955 | 2,692,427 present |
| 2024 | — | 3,004,169 valid Mathematics scores in RESULTADOS |
| 2025 | — | 3,259,443 valid Mathematics scores in RESULTADOS |

The modelling extracts use a fixed reservoir sample per profile:
`development=10,000`, `research=50,000`, `full=250,000` candidates per year.
The sample is drawn after filtering for `TP_PRESENCA_MT=1`,
`IN_TREINEIRO=0`, and a positive `NU_NOTA_MT`.

## 2. Targets

| Name | Definition | Use |
| :--- | :--- | :--- |
| `NU_NOTA_MT` | Mathematics score on the TRI scale | primary target |
| `NU_NOTA_OBJ_AVG` | mean of CN, CH, LC, and MT objective scores | secondary target |

The primary task never uses CN, CH, LC, or essay scores as predictors. The
secondary task is defined for future work; the completed runs in this
repository report the primary target unless explicitly stated.

## 3. Pre-exam predictors

All predictors are collected at registration or in the socioeconomic
questionnaire before the exam. The list is enforced by
`PREDICTOR_FEATURES` and `assert_valid_predictors`.

### 3.1 Demographics

| Variable | Description | Harmonized treatment |
| :--- | :--- | :--- |
| `TP_FAIXA_ETARIA` | age bracket (1 = <17 … 20 = >70) | numeric/ordinal |
| `TP_SEXO` | sex (`M`/`F`) | categorical |
| `TP_ESTADO_CIVIL` | marital status | **year-specific recoding**, see §4 |
| `TP_COR_RACA` | self-declared race/colour (0–5) | categorical |
| `TP_NACIONALIDADE` | nationality (1–4) | categorical |
| `TP_ST_CONCLUSAO` | high-school completion status (1–4) | categorical |
| `TP_ANO_CONCLUIU` | years-since-completion index | numeric/ordinal |
| `TP_ESCOLA` | high-school school type | **year-specific recoding**, see §4 |
| `TP_ENSINO` | regular / special / EJA | categorical |
| `SG_UF_PROVA` | state where the exam was taken | categorical; excluded in LORO |
| `TP_LINGUA` | foreign-language option (0/1) | categorical |

### 3.2 School context (2018–2023 only)

| Variable | Description | Harmonized label |
| :--- | :--- | :--- |
| `TP_DEPENDENCIA_ADM_ESC` | 1 Federal, 2 Estadual, 3 Municipal, 4 Privada | `NO_DEPENDENCIA_ESC` |
| `TP_LOCALIZACAO_ESC` | 1 Urbana, 2 Rural | `NO_LOCALIZACAO_ESC` |
| `TP_SIT_FUNC_ESC` | 1 Em atividade, 2 Paralisada, 3 Extinta, 4 Outra | `NO_SIT_FUNC_ESC` |
| `SG_UF_ESC` | state of the high school | categorical; excluded in LORO |

These fields are absent from the 2024/2025 `PARTICIPANTES` files. They exist in
`RESULTADOS`, but the two files cannot be joined at the individual level.

### 3.3 Socioeconomic questionnaire

| Variable | Description | Tiers used for analysis |
| :--- | :--- | :--- |
| `Q001` | father/male guardian schooling A–H | `PARENTAL_EDU_TIER` |
| `Q002` | mother/female guardian schooling A–H | `PARENTAL_EDU_TIER` |
| `Q003` | father/male guardian occupation A–F | categorical |
| `Q004` | mother/female guardian occupation A–F | categorical |
| `Q005` | number of household residents | numeric |
| `Q006` | monthly household income A–Q | `INCOME_TIER` |
| `Q008` | bathrooms A–E | categorical |
| `Q010` | automobiles A–E | categorical |
| `Q022` | mobile phones A–E | categorical |
| `Q024` | computers A–E | categorical (2018–2023 only) |
| `Q025` | internet at home A/B | categorical (2018–2023 only) |

`Q024` and `Q025` are not present in the 2024/2025 participant files. They are
not required for the 2018–2023 model.

### 3.4 Derived analysis groups (not predictors)

| Variable | Derivation |
| :--- | :--- |
| `NO_REGIAO` | `SG_UF_PROVA` mapped to Norte, Nordeste, Sudeste, Sul, Centro-Oeste |
| `INCOME_TIER` | Q006: A–D → Low; E–I → Medium; J–Q → High |
| `PARENTAL_EDU_TIER` | highest of Q001/Q002: A–C → Low; D–E → Medium; F–G → High; H → Unknown |
| `NO_ESCOLA` | harmonized `TP_ESCOLA` label |
| `NO_DEPENDENCIA_ESC` | label for `TP_DEPENDENCIA_ADM_ESC` |
| `NO_LOCALIZACAO_ESC` | label for `TP_LOCALIZACAO_ESC` |
| `UF_PROVA` | copy of `SG_UF_PROVA` used for cluster bootstrap and per-state analysis |

These columns are used for evaluation only. `assert_valid_predictors` raises an
error if any of them enters the predictor matrix.

## 4. Coding changes discovered across editions

The official dictionaries were inspected before modelling. Two raw codes
changed between 2018 and 2020 and would silently corrupt a pooled model if
left untreated.

### 4.1 Marital status (`TP_ESTADO_CIVIL`)

| Raw code | 2018 meaning | 2020+ meaning | Harmonized code |
| ---: | :--- | :--- | ---: |
| 0 | Solteiro(a) | Não informado | 0 = unknown; 2018 raw 0 → 1 |
| 1 | Casado(a)/mora com companheiro(a) | Solteiro(a) | 2 = married; 2018 raw 1 → 2 |
| 2 | Divorciado(a)/separado(a) | Casado(a)/mora com companheiro(a) | 3 = divorced; 2018 raw 2 → 3 |
| 3 | Viúvo(a) | Divorciado(a)/separado(a) | 4 = widowed; 2018 raw 3 → 4 |
| 4 | — | Viúvo(a) | 4 = widowed |

Harmonized codes: `0=unknown, 1=single, 2=married, 3=divorced, 4=widowed`.
The mapping is implemented in `ESTADO_CIVIL_2018_TO_HARMONIZED` and tested.

### 4.2 School type (`TP_ESCOLA`)

| Raw code | 2018 meaning | 2020+ meaning | Harmonized code |
| ---: | :--- | :--- | ---: |
| 1 | Não respondeu | Não respondeu | 1 = not informed |
| 2 | Pública | Pública | 2 = public |
| 3 | **Exterior** | **Privada** | 2018 raw 3 → 4; 2020+ raw 3 → 3 |
| 4 | **Privada** | **Exterior** | 2018 raw 4 → 3; 2020+ raw 4 → 4 |

Harmonized codes: `1=not informed, 2=public, 3=private, 4=exterior`.
The mapping is implemented in `SCHOOL_TYPE_2018_TO_HARMONIZED` and tested.

### 4.3 Other observed differences

- 2018 contains Q001–Q027; 2020–2023 contain Q001–Q025. The model uses only the
  common Q001–Q025 fields.
- `TP_ENSINO` has a different missingness pattern across editions (about 31%
  missing in 2018 vs 64% in 2020). Missing is encoded as an explicit
  `Unknown` category; this is a real survey skip-pattern change and is
  visible in the distribution-shift report.
- `TP_ANO_CONCLUIU` is year-relative (1 = previous year). It is treated as an
  ordinal "years since completion" index, not as a calendar year.
- 2024 uses `NU_SEQUENCIAL` in RESULTADOS and `NU_INSCRICAO` in PARTICIPANTES.
  INEP states that the two identifiers are distinct and cannot be used to link
  the bases. ExamShift does not attempt any linkage, order-based or otherwise.

## 5. Leakage exclusions

The following columns are forbidden in the primary predictor set:

- `TX_RESPOSTAS_CN`, `TX_RESPOSTAS_CH`, `TX_RESPOSTAS_LC`, `TX_RESPOSTAS_MT`
- `TX_GABARITO_CN`, `TX_GABARITO_CH`, `TX_GABARITO_LC`, `TX_GABARITO_MT`
- `CO_PROVA_CN`, `CO_PROVA_CH`, `CO_PROVA_LC`, `CO_PROVA_MT`
- `NU_NOTA_CN`, `NU_NOTA_CH`, `NU_NOTA_LC`, `NU_NOTA_REDACAO`
- `NU_NOTA_COMP1`–`NU_NOTA_COMP5`, `TP_STATUS_REDACAO`
- `NU_NOTA_MT`, `NU_NOTA_OBJ_AVG`
- any derived group column

The guard is `src/harmonization/schema.py::assert_no_data_leakage` plus
`assert_valid_predictors`. It is exercised by the test suite.

## 6. 2024/2025 aggregate analysis

For 2024 and 2025, the project computes:

- score means, standard deviations, quantiles, and presence counts from
  `RESULTADOS`;
- state-level score means;
- marginal distributions of participant sex, race, state, income (`Q006`),
  and parental education (`Q001`, `Q002`) from `PARTICIPANTES`.

It does **not** compute individual-level predictions or join the two files.
The output is stored in `data/processed/aggregate_{year}_summary.json` and
`reports/aggregate_shift_{profile}.json`.

## 7. Reproducibility and privacy

- Candidate identifiers are kept only where needed to de-duplicate or to join
  prediction rows back to their source record during verification. They are
  never displayed in the dashboard or included in aggregate tables.
- Raw microdata are not redistributed. The manifest records the official page,
  local file sizes, and SHA-256 digests of local artifacts.
- Group counts below the configured minimum (default 100) are not used for
  worst-group metrics, reducing the risk of unstable small-cell estimates.
