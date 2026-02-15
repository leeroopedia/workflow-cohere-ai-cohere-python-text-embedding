#!/usr/bin/env python3
"""
Semantic search example using embeddings.

Demonstrates the full workflow of:
1. Embedding documents with input_type="search_document"
2. Embedding a query with input_type="search_query"
3. Computing cosine similarity to find the most relevant documents

Prerequisites:
    export CO_API_KEY="your-cohere-api-key"
    pip install numpy
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embedding import EmbeddingClient, EmbeddingConfig


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a query vector and document vectors."""
    a_norm = a / np.linalg.norm(a)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.dot(b_norm, a_norm)


def main() -> None:
    # Document corpus
    documents = [
        "Python is a high-level programming language known for its simplicity",
        "Machine learning algorithms learn patterns from training data",
        "Neural networks are inspired by the structure of the human brain",
        "Cohere's embed API converts text into dense vector representations",
        "Vector databases like Pinecone and Weaviate store embeddings for fast retrieval",
        "Natural language processing enables computers to understand human language",
        "Transfer learning allows models to leverage knowledge from pre-training",
        "Semantic search finds results based on meaning rather than keyword matching",
    ]

    query = "How do I convert text to vectors for search?"

    client = EmbeddingClient()

    # Step 1: Embed documents
    doc_config = EmbeddingConfig(input_type="search_document")
    doc_result = client.embed(documents, doc_config)

    # Step 2: Embed the query
    query_config = EmbeddingConfig(input_type="search_query")
    query_result = client.embed([query], query_config)

    # Step 3: Compute similarity
    doc_embeddings = np.array(doc_result.embeddings)
    query_embedding = np.array(query_result.embeddings[0])

    similarities = cosine_similarity(query_embedding, doc_embeddings)

    # Rank by relevance
    ranked_indices = np.argsort(similarities)[::-1]

    print(f"Query: {query}")
    print(f"\nTop results (ranked by cosine similarity):\n")

    for rank, idx in enumerate(ranked_indices):
        print(f"  {rank + 1}. [{similarities[idx]:.4f}] {documents[idx]}")

    client.close()


if __name__ == "__main__":
    main()
