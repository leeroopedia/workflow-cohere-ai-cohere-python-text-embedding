#!/usr/bin/env python3
"""
Multiple embedding types example.

Demonstrates requesting multiple embedding formats (float, int8, binary)
in a single API call, which is useful for comparing storage vs accuracy
trade-offs.

Prerequisites:
    export CO_API_KEY="your-cohere-api-key"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embedding import EmbeddingClient, EmbeddingConfig


def main() -> None:
    texts = [
        "Cohere embeddings support multiple output formats",
        "Quantized embeddings reduce storage requirements",
    ]

    client = EmbeddingClient()

    # Request multiple embedding types in one call
    config = EmbeddingConfig(
        embedding_types=["float", "int8", "binary"],
        input_type="search_document",
    )

    result = client.embed(texts, config)

    print(f"Response type: {result.response_type}")
    print(f"Available embedding types: {list(result.embeddings.keys())}")
    print()

    for emb_type, vectors in result.embeddings.items():
        sample = vectors[0][:5]  # First 5 dimensions of the first text
        print(f"  {emb_type}:")
        print(f"    Count: {len(vectors)} vectors")
        print(f"    Sample (first 5 dims): {sample}")
        print()

    client.close()


if __name__ == "__main__":
    main()
