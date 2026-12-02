"""Tests for configuration loading and validation."""

from pathlib import Path

import pytest
import yaml

from src.config import config_fingerprint, load_config


def test_profile_loading_and_sample_size():
    config = load_config("configs/research.yaml")
    assert config["profile"] == "research"
    assert config["sample_size"] == 50_000
    assert config["temporal"]["protocols"]


def test_extends_merges_base_values():
    config = load_config("configs/development.yaml")
    assert config["data"]["individual_years"] == [2018, 2020, 2021, 2022, 2023]
    assert config["earf"]["seeds"] == [42]
    assert config["project"]["target"] == "NU_NOTA_MT"


def test_fingerprint_is_stable():
    first = config_fingerprint(load_config("configs/base.yaml"))
    second = config_fingerprint(load_config("configs/base.yaml"))
    assert first == second
    assert len(first) == 16


def test_invalid_forward_protocol_is_rejected(tmp_path: Path):
    config = load_config("configs/base.yaml")
    config["temporal"]["protocols"] = [
        {"name": "bad", "train_years": [2022], "test_year": 2021}
    ]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="forward-looking"):
        load_config(path)


def test_missing_seed_list_is_rejected(tmp_path: Path):
    config = load_config("configs/base.yaml")
    config["earf"]["seeds"] = []
    path = tmp_path / "bad_seeds.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="at least one seed"):
        load_config(path)
