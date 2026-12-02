"""Synthetic ENEM dataset generator for unit testing, pipeline validation, and offline verification."""

from typing import Optional
import numpy as np
import pandas as pd
import polars as pl
from src.utils.constants import (
    UF_TO_REGION,
    RANDOM_SEED,
    PRIMARY_TARGET,
    SECONDARY_TARGET,
)
from src.harmonization.harmonizer import ENEMHarmonizer


def generate_synthetic_enem_data(
    n_samples: int = 5_000,
    year: int = 2023,
    seed: int = RANDOM_SEED,
    inject_shift: bool = True
) -> pd.DataFrame:
    """Generates synthetic ENEM records mimicking true marginal distributions, correlations, and shift.

    Args:
        n_samples: Number of candidate records to generate.
        year: ENEM edition year.
        seed: Random seed for reproducibility.
        inject_shift: Whether to inject realistic temporal/regional shifts.
    """
    rng = np.random.RandomState(seed + year)

    # 1. Demographics
    ufs = list(UF_TO_REGION.keys())
    # Population weighting across UFs (SP, MG, RJ, BA have higher population)
    weights = [
        0.01, 0.01, 0.03, 0.05, 0.01, 0.01, 0.01,  # Norte
        0.02, 0.08, 0.06, 0.04, 0.02, 0.05, 0.02, 0.02, 0.01,  # Nordeste
        0.02, 0.10, 0.08, 0.22,  # Sudeste (SP=22%)
        0.05, 0.05, 0.03,  # Sul
        0.02, 0.03, 0.02, 0.01   # Centro-Oeste
    ]
    weights = np.array(weights) / np.sum(weights)

    sg_uf = rng.choice(ufs, size=n_samples, p=weights)
    tp_sexo = rng.choice(["M", "F"], size=n_samples, p=[0.42, 0.58])
    p_faixa = np.array([
        0.10, 0.35, 0.20, 0.10, 0.06, 0.04, 0.03, 0.02, 0.02, 0.01,
        0.01, 0.01, 0.01, 0.01, 0.005, 0.005, 0.004, 0.003, 0.002, 0.001
    ])
    p_faixa /= p_faixa.sum()
    tp_faixa_etaria = rng.choice(np.arange(1, 21), size=n_samples, p=p_faixa)
    if year <= 2018:
        # 2018 raw coding: 0=Solteiro, 1=Casado, 2=Divorciado, 3=Viúvo.
        p_civil = np.array([0.82, 0.10, 0.05, 0.03])
        p_civil /= p_civil.sum()
        tp_estado_civil = rng.choice([0, 1, 2, 3], size=n_samples, p=p_civil)
    else:
        p_civil = np.array([0.05, 0.82, 0.10, 0.02, 0.01])
        p_civil /= p_civil.sum()
        tp_estado_civil = rng.choice([0, 1, 2, 3, 4], size=n_samples, p=p_civil)
    p_raca = np.array([0.02, 0.35, 0.13, 0.47, 0.02, 0.01])
    p_raca /= p_raca.sum()
    tp_cor_raca = rng.choice([0, 1, 2, 3, 4, 5], size=n_samples, p=p_raca)
    p_nac = np.array([0.985, 0.01, 0.002, 0.003])
    p_nac /= p_nac.sum()
    tp_nacionalidade = rng.choice([1, 2, 3, 4], size=n_samples, p=p_nac)
    p_conc = np.array([0.45, 0.40, 0.10, 0.05])
    p_conc /= p_conc.sum()
    tp_st_conclusao = rng.choice([1, 2, 3, 4], size=n_samples, p=p_conc)
    tp_ano_concluiu = np.where(tp_st_conclusao == 1, rng.randint(1, 15, size=n_samples), 0)
    if year <= 2018:
        # 2018 raw coding: 1=Não respondeu, 2=Pública, 3=Exterior, 4=Privada.
        tp_escola = rng.choice([1, 2, 3, 4], size=n_samples, p=[0.20, 0.65, 0.02, 0.13])
        is_private = tp_escola == 4
    else:
        # 2020+ raw coding: 1=Não respondeu, 2=Pública, 3=Privada, 4=Exterior.
        tp_escola = rng.choice([1, 2, 3, 4], size=n_samples, p=[0.20, 0.65, 0.13, 0.02])
        is_private = tp_escola == 3
    tp_ensino = rng.choice([1, 2, 3], size=n_samples, p=[0.92, 0.01, 0.07])
    tp_lingua = rng.choice([0, 1], size=n_samples, p=[0.48, 0.52])
    tp_dependencia = rng.choice([1, 2, 3, 4], size=n_samples, p=[0.04, 0.47, 0.30, 0.19])
    tp_localizacao = rng.choice([1, 2], size=n_samples, p=[0.88, 0.12])
    tp_sit_func = rng.choice([1, 2, 3, 4], size=n_samples, p=[0.94, 0.02, 0.02, 0.02])
    sg_uf_esc = np.where(rng.rand(n_samples) < 0.92, sg_uf, rng.choice(ufs, size=n_samples))

    # 2. Socioeconomic Questionnaire
    q001_opts = ["A", "B", "C", "D", "E", "F", "G", "H"]
    q001_p = [0.05, 0.18, 0.14, 0.12, 0.28, 0.09, 0.05, 0.09]
    q001 = rng.choice(q001_opts, size=n_samples, p=q001_p)
    q002 = rng.choice(q001_opts, size=n_samples, p=[0.03, 0.14, 0.13, 0.12, 0.33, 0.12, 0.07, 0.06])

    q006_opts = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q"]
    q006_p = [
        0.05, 0.26, 0.24, 0.11, 0.09, 0.06, 0.05, 0.04, 0.03,
        0.02, 0.015, 0.01, 0.008, 0.006, 0.004, 0.004, 0.003
    ]
    q006 = rng.choice(q006_opts, size=n_samples, p=q006_p)

    q003 = rng.choice(["A", "B", "C", "D", "E", "F"], size=n_samples)
    q004 = rng.choice(["A", "B", "C", "D", "E", "F"], size=n_samples)
    q005 = rng.randint(1, 8, size=n_samples)

    q008 = rng.choice(["A", "B", "C", "D", "E"], size=n_samples, p=[0.02, 0.70, 0.20, 0.06, 0.02])
    q010 = rng.choice(["A", "B", "C", "D", "E"], size=n_samples, p=[0.45, 0.40, 0.12, 0.02, 0.01])
    q022 = rng.choice(["A", "B", "C", "D", "E"], size=n_samples, p=[0.01, 0.25, 0.40, 0.24, 0.10])
    q024 = rng.choice(["A", "B", "C", "D", "E"], size=n_samples, p=[0.35, 0.45, 0.15, 0.04, 0.01])
    q025 = rng.choice(["A", "B"], size=n_samples, p=[0.12, 0.88])

    # 3. Simulate Math and Objective Scores with realistic associations and shifts
    ses_score = (
        (np.array([ord(x) - ord("A") for x in q006]) / 16.0) * 0.40
        + (np.array([ord(x) - ord("A") for x in q002]) / 7.0) * 0.25
        + is_private.astype(float) * 0.20
        + (q025 == "B").astype(float) * 0.15
    )

    base_mt = 400.0 + 260.0 * ses_score + rng.normal(0, 75.0, size=n_samples)

    if inject_shift:
        if year == 2020:
            base_mt = base_mt - 20.0 - 15.0 * (1.0 - ses_score) + rng.normal(0, 15.0, size=n_samples)
        elif year == 2021:
            base_mt = base_mt - 10.0 + rng.normal(0, 10.0, size=n_samples)
        elif year == 2022:
            base_mt = base_mt + 5.0
        elif year == 2023:
            base_mt = base_mt + 2.0

    region_effects = {
        "SP": 25.0, "MG": 20.0, "RJ": 15.0, "RS": 15.0, "SC": 20.0, "PR": 15.0,
        "BA": -15.0, "MA": -25.0, "PI": -20.0, "AM": -25.0, "PA": -25.0
    }
    for uf_code, effect in region_effects.items():
        base_mt[sg_uf == uf_code] += effect

    nu_nota_mt = np.clip(np.round(base_mt, 1), 320.0, 980.0)
    nu_nota_cn = np.clip(np.round(base_mt + rng.normal(0, 40.0, size=n_samples), 1), 320.0, 950.0)
    nu_nota_ch = np.clip(np.round(base_mt + rng.normal(10.0, 45.0, size=n_samples), 1), 320.0, 950.0)
    nu_nota_lc = np.clip(np.round(base_mt + rng.normal(5.0, 40.0, size=n_samples), 1), 320.0, 950.0)
    nu_nota_redacao = np.clip(np.round(rng.choice(np.arange(200, 1020, 40), size=n_samples)), 0.0, 1000.0)

    base_id = int(f"{year % 100:02d}0000000000")
    nu_inscricao = [str(base_id + i) for i in range(n_samples)]

    df = pd.DataFrame({
        "NU_INSCRICAO": nu_inscricao,
        "NU_ANO": year,
        "TP_FAIXA_ETARIA": tp_faixa_etaria,
        "TP_SEXO": tp_sexo,
        "TP_ESTADO_CIVIL": tp_estado_civil,
        "TP_COR_RACA": tp_cor_raca,
        "TP_NACIONALIDADE": tp_nacionalidade,
        "TP_ST_CONCLUSAO": tp_st_conclusao,
        "TP_ANO_CONCLUIU": tp_ano_concluiu,
        "TP_ESCOLA": tp_escola,
        "TP_ENSINO": tp_ensino,
        "SG_UF_PROVA": sg_uf,
        "SG_UF_ESC": sg_uf_esc,
        "TP_DEPENDENCIA_ADM_ESC": tp_dependencia,
        "TP_LOCALIZACAO_ESC": tp_localizacao,
        "TP_SIT_FUNC_ESC": tp_sit_func,
        "TP_LINGUA": tp_lingua,
        "Q001": q001,
        "Q002": q002,
        "Q003": q003,
        "Q004": q004,
        "Q005": q005,
        "Q006": q006,
        "Q008": q008,
        "Q010": q010,
        "Q022": q022,
        "Q024": q024,
        "Q025": q025,
        "NU_NOTA_CN": nu_nota_cn,
        "NU_NOTA_CH": nu_nota_ch,
        "NU_NOTA_LC": nu_nota_lc,
        "NU_NOTA_MT": nu_nota_mt,
        "NU_NOTA_REDACAO": nu_nota_redacao,
    })

    harmonizer = ENEMHarmonizer()
    return harmonizer.harmonize_pandas(df, year)
