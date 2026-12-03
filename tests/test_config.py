"""Tests for config loading (YAML) and CLI."""

from __future__ import annotations

from pathlib import Path

from topoflow.utils.config import load_config


def test_load_yaml_config():
    config_path = Path(__file__).parent.parent / "config" / "example.yaml"
    config = load_config(str(config_path))
    assert config.model.model_type == "gcn"
    assert config.model.hidden_dim == 64
    assert config.training.epochs == 50
    assert config.search.k == 5
    assert config.llm.model == "openai/your-model"
    assert config.seed == 42


def test_load_config_none_returns_defaults():
    config = load_config(None)
    assert config.model.model_type == "gcn"
    assert config.search.k == 5


def test_config_yaml_roundtrip_values():
    config_path = Path(__file__).parent.parent / "config" / "example.yaml"
    config = load_config(str(config_path))
    assert config.training.lr == 0.001
    assert config.training.weight_decay == 0.0001
    assert config.llm.temperature == 0.0
    assert config.llm.max_tokens == 2000
    assert config.llm.reasoning_effort == "low"
