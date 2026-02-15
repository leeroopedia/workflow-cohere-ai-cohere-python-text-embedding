"""Embedding module - core embedding functionality."""

from .client import EmbeddingClient
from .models import EmbeddingConfig, EmbeddingResult

__all__ = ["EmbeddingClient", "EmbeddingConfig", "EmbeddingResult"]
