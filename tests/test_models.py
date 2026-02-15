"""Tests for embedding data models."""

import pytest

from src.embedding.models import EmbeddingConfig, EmbeddingResult, EmbedJobConfig


class TestEmbeddingConfig:
    def test_default_values(self) -> None:
        config = EmbeddingConfig()
        assert config.model == "embed-english-v3.0"
        assert config.input_type == "search_document"
        assert config.embedding_types == ["float"]
        assert config.truncate == "END"
        assert config.batching is True
        assert config.max_workers == 64

    def test_custom_values(self) -> None:
        config = EmbeddingConfig(
            model="embed-multilingual-v3.0",
            input_type="search_query",
            embedding_types=["int8", "binary"],
            truncate="START",
            batching=False,
            max_workers=8,
        )
        assert config.model == "embed-multilingual-v3.0"
        assert config.input_type == "search_query"
        assert config.embedding_types == ["int8", "binary"]
        assert config.truncate == "START"
        assert config.batching is False
        assert config.max_workers == 8


class TestEmbeddingResult:
    def test_float_result(self) -> None:
        result = EmbeddingResult(
            embeddings=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            texts=["hello", "world"],
            response_id="test-id",
            response_type="embeddings_floats",
        )
        assert len(result.embeddings) == 2
        assert len(result.texts) == 2
        assert result.response_type == "embeddings_floats"

    def test_typed_result(self) -> None:
        result = EmbeddingResult(
            embeddings={"float": [[0.1, 0.2]], "int8": [[1, 2]]},
            texts=["hello"],
            response_id="test-id",
            response_type="embeddings_by_type",
        )
        assert "float" in result.embeddings
        assert "int8" in result.embeddings


class TestEmbedJobConfig:
    def test_default_values(self) -> None:
        config = EmbedJobConfig()
        assert config.model == "embed-english-v3.0"
        assert config.dataset_id == ""
        assert config.input_type == "search_document"
        assert config.poll_interval == 2.0
        assert config.timeout is None

    def test_custom_values(self) -> None:
        config = EmbedJobConfig(
            model="embed-multilingual-v3.0",
            dataset_id="ds-123",
            input_type="clustering",
            name="my-job",
            timeout=300.0,
        )
        assert config.dataset_id == "ds-123"
        assert config.name == "my-job"
        assert config.timeout == 300.0
