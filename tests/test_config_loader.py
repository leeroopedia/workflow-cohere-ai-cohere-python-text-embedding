"""Tests for configuration loading."""

import tempfile
from pathlib import Path

import pytest
import yaml

from src.utils.config_loader import config_to_embedding_config, load_config


class TestLoadConfig:
    def test_load_valid_config(self, tmp_path: Path) -> None:
        config_data = {
            "model": {"name": "embed-english-v3.0"},
            "input": {"input_type": "search_query"},
        }
        config_file = tmp_path / "test.yaml"
        config_file.write_text(yaml.dump(config_data))

        result = load_config(str(config_file))
        assert result["model"]["name"] == "embed-english-v3.0"

    def test_load_missing_file(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path.yaml")


class TestConfigToEmbeddingConfig:
    def test_full_config(self) -> None:
        raw = {
            "model": {"name": "embed-multilingual-v3.0"},
            "input": {"input_type": "clustering", "truncate": "START"},
            "embedding": {"types": ["int8", "float"]},
            "batching": {"enabled": False, "max_workers": 16},
        }
        config = config_to_embedding_config(raw)
        assert config.model == "embed-multilingual-v3.0"
        assert config.input_type == "clustering"
        assert config.truncate == "START"
        assert config.embedding_types == ["int8", "float"]
        assert config.batching is False
        assert config.max_workers == 16

    def test_empty_config_uses_defaults(self) -> None:
        config = config_to_embedding_config({})
        assert config.model == "embed-english-v3.0"
        assert config.input_type == "search_document"
        assert config.batching is True
