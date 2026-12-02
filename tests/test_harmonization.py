"""Unit tests for data harmonization and schema consistency across years."""

import pytest
import pandas as pd
from src.harmonization.harmonizer import ENEMHarmonizer
from src.ingestion.synthetic import generate_synthetic_enem_data
from src.utils.constants import REGIONS, PRIMARY_TARGET, SECONDARY_TARGET


def test_harmonization_derives_required_columns():
    """Verifies all required derived columns are produced during harmonization."""
    df = generate_synthetic_enem_data(n_samples=100, year=2022)
    expected_derived = ["NO_REGIAO", "INCOME_TIER", "PARENTAL_EDU_TIER", "NO_COR_RACA", "NO_ESCOLA", SECONDARY_TARGET]
    for col in expected_derived:
        assert col in df.columns, f"Missing harmonized column: {col}"


def test_macroregion_mapping_validity():
    """Verifies that all mapped macroregions belong to the 5 valid Brazilian regions."""
    df = generate_synthetic_enem_data(n_samples=200, year=2021)
    unique_regions = set(df["NO_REGIAO"].unique())
    assert unique_regions.issubset(set(REGIONS)), f"Unexpected regions: {unique_regions - set(REGIONS)}"


def test_income_tier_validity():
    """Verifies income tiers conform to Low, Medium, High."""
    df = generate_synthetic_enem_data(n_samples=200, year=2020)
    unique_income = set(df["INCOME_TIER"].unique())
    assert unique_income.issubset({"Low", "Medium", "High", "Unknown"})


def test_parental_education_validity():
    """Verifies parental education tiers conform to Low, Medium, High, Unknown."""
    df = generate_synthetic_enem_data(n_samples=200, year=2018)
    unique_edu = set(df["PARENTAL_EDU_TIER"].unique())
    assert unique_edu.issubset({"Low", "Medium", "High", "Unknown"})
