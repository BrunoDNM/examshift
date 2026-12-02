"""Constants, mappings, and configuration defaults for ExamShift."""

from typing import Dict, List

SCHEMA_VERSION = "2.0"

# Brazilian UF to Macroregion Mapping
UF_TO_REGION: Dict[str, str] = {
    # Norte
    "AC": "Norte", "AP": "Norte", "AM": "Norte", "PA": "Norte",
    "RO": "Norte", "RR": "Norte", "TO": "Norte",
    # Nordeste
    "AL": "Nordeste", "BA": "Nordeste", "CE": "Nordeste", "MA": "Nordeste",
    "PB": "Nordeste", "PE": "Nordeste", "PI": "Nordeste", "RN": "Nordeste", "SE": "Nordeste",
    # Sudeste
    "ES": "Sudeste", "MG": "Sudeste", "RJ": "Sudeste", "SP": "Sudeste",
    # Sul
    "PR": "Sul", "RS": "Sul", "SC": "Sul",
    # Centro-Oeste
    "DF": "Centro-Oeste", "GO": "Centro-Oeste", "MT": "Centro-Oeste", "MS": "Centro-Oeste",
}

REGIONS: List[str] = ["Norte", "Nordeste", "Sudeste", "Sul", "Centro-Oeste"]

# Socioeconomic Income Tiers (Q006 mapping)
# A: Nenhuma renda
# B: Até R$ 998,00 (1 SM)
# C: De R$ 998,01 até R$ 1.497,00 (1.5 SM)
# D: De R$ 1.497,01 até R$ 1.996,00 (2 SM)
# E: De R$ 1.996,01 até R$ 2.495,00 (2.5 SM)
# F: De R$ 2.495,01 até R$ 2.994,00 (3 SM)
# G: De R$ 2.994,01 até R$ 3.992,00 (4 SM)
# H: De R$ 3.992,01 até R$ 4.990,00 (5 SM)
# I: De R$ 4.990,01 até R$ 5.988,00 (6 SM)
# J: De R$ 5.988,01 até R$ 6.986,00 (7 SM)
# K: De R$ 6.986,01 até R$ 7.984,00 (8 SM)
# L: De R$ 7.984,01 até R$ 8.982,00 (9 SM)
# M: De R$ 8.982,01 até R$ 9.980,00 (10 SM)
# N: De R$ 9.980,01 até R$ 11.976,00 (12 SM)
# O: De R$ 11.976,01 até R$ 14.970,00 (15 SM)
# P: De R$ 14.970,01 até R$ 19.960,00 (20 SM)
# Q: Mais de R$ 19.960,00 (>20 SM)
INCOME_TIERS: Dict[str, str] = {
    "A": "Low", "B": "Low", "C": "Low", "D": "Low",
    "E": "Medium", "F": "Medium", "G": "Medium", "H": "Medium", "I": "Medium",
    "J": "High", "K": "High", "L": "High", "M": "High", "N": "High", "O": "High", "P": "High", "Q": "High",
}

# Parental Education Tiers (Q001, Q002)
# A: Nunca estudou
# B: Não completou a 4ª série/5º ano
# C: Completou a 4ª série/5º ano, mas não a 8ª/9º ano
# D: Completou o Fundamental, mas não o Médio
# E: Completou o Médio, mas não a Faculdade
# F: Completou a Faculdade, mas não a Pós-graduação
# G: Completou a Pós-graduação
# H: Não sabe
PARENTAL_EDU_TIERS: Dict[str, str] = {
    "A": "Low", "B": "Low", "C": "Low",
    "D": "Medium", "E": "Medium",
    "F": "High", "G": "High",
    "H": "Unknown",
}

# Race/Ethnicity (TP_COR_RACA)
RACE_MAPPING: Dict[int, str] = {
    0: "Não declarado",
    1: "Branca",
    2: "Preta",
    3: "Parda",
    4: "Amarela",
    5: "Indígena",
}

# Marital status. The raw coding changed between 2018 and 2020:
# 2018: 0=Solteiro, 1=Casado, 2=Divorciado, 3=Viúvo
# 2020+: 0=Não informado, 1=Solteiro, 2=Casado, 3=Divorciado, 4=Viúvo
ESTADO_CIVIL_MAPPING: Dict[int, str] = {
    0: "Não informado",
    1: "Solteiro",
    2: "Casado",
    3: "Divorciado",
    4: "Viúvo",
}
ESTADO_CIVIL_2018_TO_HARMONIZED: Dict[int, int] = {
    0: 1, 1: 2, 2: 3, 3: 4,
}

# School Type (TP_ESCOLA). The raw coding also changed:
# 2018: 1=Não respondeu, 2=Pública, 3=Exterior, 4=Privada
# 2020+: 1=Não respondeu, 2=Pública, 3=Privada, 4=Exterior
SCHOOL_TYPE_MAPPING: Dict[int, str] = {
    1: "Não informado",
    2: "Pública",
    3: "Privada",
    4: "Exterior",
}
SCHOOL_TYPE_2018_TO_HARMONIZED: Dict[int, int] = {
    1: 1, 2: 2, 3: 4, 4: 3,
}

# School context fields available in the monolithic 2018-2023 microdata.
SCHOOL_DEPENDENCY_MAPPING: Dict[int, str] = {
    1: "Federal",
    2: "Estadual",
    3: "Municipal",
    4: "Privada",
}
SCHOOL_LOCATION_MAPPING: Dict[int, str] = {
    1: "Urbana",
    2: "Rural",
}
SCHOOL_STATUS_MAPPING: Dict[int, str] = {
    1: "Em atividade",
    2: "Paralisada",
    3: "Extinta",
    4: "Outra",
}

# Target Columns
PRIMARY_TARGET: str = "NU_NOTA_MT"
SECONDARY_TARGET: str = "NU_NOTA_OBJ_AVG"

# Pre-exam Demographic Predictor Columns
DEMOGRAPHIC_FEATURES: List[str] = [
    "TP_FAIXA_ETARIA",
    "TP_SEXO",
    "TP_ESTADO_CIVIL",
    "TP_COR_RACA",
    "TP_NACIONALIDADE",
    "TP_ST_CONCLUSAO",
    "TP_ANO_CONCLUIU",
    "TP_ESCOLA",
    "TP_ENSINO",
    "SG_UF_PROVA",
    "TP_LINGUA",
]

# Pre-exam school-context fields. These are present in the monolithic
# 2018-2023 files. They are absent from the 2024/2025 PARTICIPANTES files,
# which is one reason those editions cannot support the same individual model.
SCHOOL_CONTEXT_FEATURES: List[str] = [
    "TP_DEPENDENCIA_ADM_ESC",
    "TP_LOCALIZACAO_ESC",
    "TP_SIT_FUNC_ESC",
    "SG_UF_ESC",
]

# Pre-exam Socioeconomic Questionnaire Features
QUESTIONNAIRE_FEATURES: List[str] = [
    "Q001", "Q002", "Q003", "Q004", "Q005",
    "Q006", "Q008", "Q010", "Q022", "Q024", "Q025",
]

ALL_RAW_FEATURES: List[str] = (
    DEMOGRAPHIC_FEATURES + SCHOOL_CONTEXT_FEATURES + QUESTIONNAIRE_FEATURES
)

# Explicit predictor set: raw pre-exam fields only. Derived subgroup columns
# are used for evaluation, not as model inputs.
PREDICTOR_FEATURES: List[str] = list(ALL_RAW_FEATURES)

# Categorical features needing encoding. High-cardinality state codes are
# one-hot encoded for linear models and ordinally encoded for trees.
CATEGORICAL_FEATURES: List[str] = [
    "TP_SEXO", "SG_UF_PROVA", "SG_UF_ESC",
    "TP_COR_RACA", "TP_NACIONALIDADE", "TP_ST_CONCLUSAO",
    "TP_ESCOLA", "TP_ENSINO", "TP_LINGUA",
    "TP_DEPENDENCIA_ADM_ESC", "TP_LOCALIZACAO_ESC", "TP_SIT_FUNC_ESC",
    "Q001", "Q002", "Q003", "Q004", "Q006",
    "Q008", "Q010", "Q022", "Q024", "Q025",
]

NUMERICAL_FEATURES: List[str] = [
    "TP_FAIXA_ETARIA", "TP_ESTADO_CIVIL", "TP_ANO_CONCLUIU", "Q005",
]

# Derived columns used only for subgroup analysis / dashboard.
GROUP_COLUMNS: List[str] = [
    "NO_REGIAO", "INCOME_TIER", "PARENTAL_EDU_TIER", "NO_ESCOLA",
    "NO_DEPENDENCIA_ESC", "NO_LOCALIZACAO_ESC", "UF_PROVA",
]

# Backwards-compatible alias used by older code paths.
ALL_FEATURES: List[str] = ALL_RAW_FEATURES

# Random Seed for Reproducibility
RANDOM_SEED: int = 42

# Operational Profiles (sample size per year)
PROFILES: Dict[str, int] = {
    "development": 10_000,
    "research": 50_000,
    "full": 250_000,
}
