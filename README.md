# Cohere Text Embedding

> Generate dense vector embeddings from text using the Cohere Embed API, with automatic batching for large-scale operations.

## Overview

### What is this?

This workflow converts text into numerical vector representations (embeddings) using Cohere's embedding models. These vectors capture the semantic meaning of text, so similar texts produce similar vectors. This is the foundation for building semantic search, recommendation systems, and text classification pipelines.

### Why use this?

Without embeddings, search and retrieval rely on exact keyword matching, which misses synonyms, paraphrases, and conceptual relationships. This workflow provides a production-ready interface to the Cohere Embed API that handles the complexities of batching (splitting large inputs into chunks of 96), concurrent processing, and response merging automatically.

### When to use this?

Use this workflow when you need to:
- Convert a corpus of documents into vectors for indexing in a vector database
- Generate query embeddings for semantic search at retrieval time
- Create text representations for clustering or classification tasks
- Process large batches of text (the SDK handles batching automatically)

**Example use cases:**
- Indexing thousands of documents into Pinecone, Weaviate, or Qdrant for semantic search
- Building a retrieval-augmented generation (RAG) pipeline
- Clustering customer support tickets by topic
- Classifying text by computing similarity to labeled examples

---

## Quick Start

### Prerequisites

- Python 3.10+
- A [Cohere API key](https://dashboard.cohere.com/api-keys)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-cohere-ai-cohere-python-text-embedding.git
cd workflow-cohere-ai-cohere-python-text-embedding
pip install -r requirements.txt
```

### Set your API key

```bash
export CO_API_KEY="your-cohere-api-key"
```

### Basic Usage

```bash
# Embed inline texts
python scripts/embed_texts.py --texts "Hello world" "Semantic search is powerful"

# Embed texts from a file (one per line)
python scripts/embed_texts.py --input-file documents.txt --output output/embeddings.json

# Embed with a specific model and input type
python scripts/embed_texts.py --texts "What is machine learning?" --input-type search_query --model embed-english-v3.0
```

---

## Project Structure

```
workflow-cohere-ai-cohere-python-text-embedding/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default embedding configuration
├── src/
│   ├── __init__.py
│   ├── embedding/
│   │   ├── __init__.py
│   │   ├── client.py             # Core embedding client (wraps Cohere SDK)
│   │   └── models.py             # Data models for config and results
│   └── utils/
│       ├── __init__.py
│       ├── config_loader.py      # YAML config loading and parsing
│       └── output.py             # Save embeddings to JSON or NumPy
├── scripts/
│   ├── embed_texts.py            # Main entry point for text embedding
│   └── create_embed_job.py       # Async embed job for large datasets
├── examples/
│   ├── basic_embedding.py        # Simple embedding generation
│   ├── search_embeddings.py      # Semantic search with cosine similarity
│   └── multiple_embedding_types.py  # Float, int8, and binary formats
└── tests/
    ├── __init__.py
    ├── test_models.py            # Unit tests for data models
    └── test_config_loader.py     # Unit tests for config loading
```

**Why this structure?** This is an API client / inference workflow, so the code is organized around the core embedding client (`src/embedding/`), supporting utilities (`src/utils/`), and runnable entry points (`scripts/`). The `examples/` directory provides progressively complex usage patterns. Configuration is separated into `config/` so it can be version-controlled independently of code.

---

## Configuration

The workflow can be configured via a YAML file or CLI arguments. CLI arguments override config file values.

### Config File

```yaml
# config/default.yaml
model:
  name: "embed-english-v3.0"

input:
  input_type: "search_document"
  truncate: "END"

embedding:
  types:
    - "float"

batching:
  enabled: true
  max_workers: 64
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.name` | Cohere embedding model ID | `embed-english-v3.0` |
| `input.input_type` | Purpose of embeddings: `search_document`, `search_query`, `classification`, `clustering` | `search_document` |
| `input.truncate` | How to handle long texts: `NONE`, `START`, `END` | `END` |
| `embedding.types` | Output formats: `float`, `int8`, `uint8`, `binary`, `ubinary` | `["float"]` |
| `batching.enabled` | Auto-split texts into batches of 96 | `true` |
| `batching.max_workers` | Thread pool size for concurrent batching | `64` |

### Available Models

| Model | Dimensions | Description |
|-------|-----------|-------------|
| `embed-english-v3.0` | 1024 | English text, full precision |
| `embed-multilingual-v3.0` | 1024 | 100+ languages, full precision |
| `embed-english-light-v3.0` | 384 | English text, smaller/faster |
| `embed-multilingual-light-v3.0` | 384 | 100+ languages, smaller/faster |

---

## Detailed Usage

### Step-by-Step Guide

The embedding workflow follows these steps:

1. **Initialize the client** — Create a `Client` with your API key. A thread pool (default 64 threads) is set up for concurrent batch processing.

2. **Prepare input texts** — Assemble a list of strings. Use `input_type="search_document"` when indexing and `input_type="search_query"` when querying. Mismatched types degrade retrieval quality.

3. **Select model and embedding type** — Choose a model based on your language needs and dimensionality budget. Request multiple embedding types (e.g., `float` + `int8`) in one call to compare formats.

4. **Call the embed method** — The SDK automatically splits texts into batches of 96, runs them concurrently, and merges results. No manual batch management needed.

5. **Process the response** — Extract embeddings from the result. Float responses give `List[List[float]]`; typed responses give a dict mapping type names to their vectors.

6. **(Optional) Async embed jobs** — For very large datasets, upload a dataset to Cohere and launch an async embed job that processes it server-side.

### Programmatic Usage

```python
from src.embedding import EmbeddingClient, EmbeddingConfig

# Initialize
client = EmbeddingClient(api_key="your-key")

# Embed documents
config = EmbeddingConfig(
    model="embed-english-v3.0",
    input_type="search_document",
    embedding_types=["float"],
)
result = client.embed(["Document text here", "Another document"], config)

# Access results
print(result.embeddings)     # List of float vectors
print(result.texts)          # Original texts
print(result.meta)           # Token usage and billing info
```

### Advanced Options

```bash
# Save as NumPy array
python scripts/embed_texts.py --texts "hello" "world" --format numpy --output output/vectors.npy

# Use quantized embeddings for reduced storage
python scripts/embed_texts.py --texts "hello" --embedding-types int8 ubinary

# Use multilingual model
python scripts/embed_texts.py --texts "Bonjour le monde" --model embed-multilingual-v3.0

# Create an async embed job for large datasets
python scripts/create_embed_job.py --dataset-id "your-dataset-id" --model embed-english-v3.0
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on all function signatures.

---

## References

- [Cohere Python SDK](https://github.com/cohere-ai/cohere-python) — The official SDK this workflow wraps
- [Cohere Embed API Reference](https://docs.cohere.com/reference/embed) — API documentation
- [Cohere Embedding Models](https://docs.cohere.com/docs/cohere-embed) — Model details and best practices

---

## License

MIT
