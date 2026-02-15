"""Data models for embedding configuration and results."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional


# Valid input types for the Cohere embed API
InputType = Literal["search_document", "search_query", "classification", "clustering", "image"]

# Valid embedding output types
EmbeddingType = Literal["float", "int8", "uint8", "binary", "ubinary"]

# Valid truncation strategies
TruncateStrategy = Literal["NONE", "START", "END"]


@dataclass
class EmbeddingConfig:
    """Configuration for an embedding request.

    Attributes:
        model: The Cohere embedding model to use.
        input_type: How the model should treat the input text.
        embedding_types: Which numeric representations to return.
        truncate: How to handle texts exceeding the model's context length.
        batching: Whether to enable automatic batching (batch size = 96).
        max_workers: Number of threads for concurrent batch processing.
    """

    model: str = "embed-english-v3.0"
    input_type: InputType = "search_document"
    embedding_types: List[EmbeddingType] = field(default_factory=lambda: ["float"])
    truncate: TruncateStrategy = "END"
    batching: bool = True
    max_workers: int = 64


@dataclass
class EmbeddingResult:
    """Container for embedding results.

    Attributes:
        embeddings: The embedding vectors. For float type, this is a list of
            float lists. For typed responses, this is a dict mapping type names
            to their embedding lists.
        texts: The original texts that were embedded.
        response_id: Unique identifier for the API response.
        meta: Metadata including billing and token usage information.
        response_type: Whether the response contains float embeddings or
            typed embeddings ("embeddings_floats" or "embeddings_by_type").
    """

    embeddings: Any  # List[List[float]] or dict of typed embeddings
    texts: List[str]
    response_id: str
    meta: Optional[Dict[str, Any]] = None
    response_type: str = "embeddings_floats"


@dataclass
class EmbedJobConfig:
    """Configuration for an async embed job.

    Attributes:
        model: The embedding model to use.
        dataset_id: ID of a pre-uploaded dataset of type 'embed-input'.
        input_type: How the model should treat the input text.
        name: Optional name for the embed job.
        embedding_types: Which numeric representations to return.
        truncate: How to handle texts exceeding the model's context length.
        poll_interval: Seconds between status polls when waiting.
        timeout: Maximum seconds to wait for completion (None for no limit).
    """

    model: str = "embed-english-v3.0"
    dataset_id: str = ""
    input_type: InputType = "search_document"
    name: Optional[str] = None
    embedding_types: Optional[List[EmbeddingType]] = None
    truncate: Optional[str] = None
    poll_interval: float = 2.0
    timeout: Optional[float] = None
