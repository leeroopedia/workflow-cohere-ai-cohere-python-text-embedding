#!/usr/bin/env python3
"""
Basic embedding example.

Demonstrates how to generate text embeddings using the Cohere Embed API
with the default configuration (float embeddings, search_document input type).

Prerequisites:
    export CO_API_KEY="your-cohere-api-key"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embedding import EmbeddingClient, EmbeddingConfig


def main() -> None:
    # Sample texts to embed
    texts = [
        "The quick brown fox jumps over the lazy dog",
        "Machine learning models can process natural language",
        "Cohere provides powerful embedding models for semantic search",
        "Vector databases store high-dimensional embeddings for retrieval",
    ]

    # Initialize the client (reads CO_API_KEY from environment)
    client = EmbeddingClient()

    # Generate embeddings with default settings
    result = client.embed(texts)

    # Display results
    print(f"Model: embed-english-v3.0 (default)")
    print(f"Response ID: {result.response_id}")
    print(f"Response type: {result.response_type}")
    print(f"Number of embeddings: {len(result.embeddings)}")
    print(f"Embedding dimension: {len(result.embeddings[0])}")
    print()

    for i, (text, embedding) in enumerate(zip(result.texts, result.embeddings)):
        print(f"[{i}] {text[:60]}...")
        print(f"    Vector (first 5 dims): {embedding[:5]}")
        print()

    if result.meta:
        print(f"Metadata: {result.meta}")

    client.close()


if __name__ == "__main__":
    main()
