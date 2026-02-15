"""Core embedding client wrapping the Cohere SDK.

This module provides a high-level interface for generating text embeddings
using the Cohere Embed API. It handles client initialization, embedding
generation with automatic batching, response parsing, and async embed jobs.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

import cohere

from .models import EmbedJobConfig, EmbeddingConfig, EmbeddingResult

logger = logging.getLogger(__name__)

# Cohere SDK batch size (fixed at 96 items per batch)
EMBED_BATCH_SIZE = 96


class EmbeddingClient:
    """High-level client for Cohere text embeddings.

    Wraps the Cohere Python SDK to provide a streamlined interface for
    generating embeddings with automatic batching, multiple embedding types,
    and async embed job support.

    Args:
        api_key: Cohere API key. If None, reads from CO_API_KEY or
            COHERE_API_KEY environment variables.
        max_workers: Number of threads for concurrent batch processing.
            Defaults to 64.
        timeout: Request timeout in seconds. Defaults to None (no timeout).

    Example:
        >>> client = EmbeddingClient(api_key="your-api-key")
        >>> result = client.embed(["Hello world", "Goodbye world"])
        >>> print(len(result.embeddings))
        2
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        max_workers: int = 64,
        timeout: Optional[float] = None,
    ) -> None:
        self._executor = ThreadPoolExecutor(max_workers)
        self._client = cohere.Client(
            api_key=api_key,
            timeout=timeout,
            thread_pool_executor=self._executor,
        )
        logger.info(
            "Initialized Cohere embedding client (max_workers=%d)", max_workers
        )

    def embed(
        self,
        texts: Sequence[str],
        config: Optional[EmbeddingConfig] = None,
    ) -> EmbeddingResult:
        """Generate embeddings for a list of texts.

        The Cohere SDK automatically splits texts into batches of 96,
        sends them concurrently using a thread pool, and merges the
        results into a single response.

        Args:
            texts: The text strings to embed.
            config: Embedding configuration. Uses defaults if not provided.

        Returns:
            An EmbeddingResult containing the embedding vectors, original
            texts, response ID, and metadata.

        Raises:
            cohere.errors.CohereApiError: If the API request fails.
            ValueError: If texts is empty.
        """
        if not texts:
            raise ValueError("texts must be a non-empty sequence of strings")

        if config is None:
            config = EmbeddingConfig()

        logger.info(
            "Embedding %d texts with model=%s, input_type=%s, types=%s",
            len(texts),
            config.model,
            config.input_type,
            config.embedding_types,
        )

        response = self._client.embed(
            texts=list(texts),
            model=config.model,
            input_type=config.input_type,
            embedding_types=config.embedding_types,
            truncate=config.truncate,
            batching=config.batching,
        )

        return self._parse_response(response)

    def create_embed_job(
        self,
        config: EmbedJobConfig,
    ) -> Dict[str, Any]:
        """Create an async embed job for large-scale dataset embedding.

        This method launches an asynchronous embed job that processes a
        pre-uploaded dataset. Use this for very large datasets that would
        be impractical to embed synchronously.

        Args:
            config: Configuration for the embed job, including the
                dataset_id of a pre-uploaded dataset of type 'embed-input'.

        Returns:
            A dict with job information including 'job_id' and 'status'.

        Raises:
            cohere.errors.CohereApiError: If the API request fails.
            ValueError: If dataset_id is not set.
        """
        if not config.dataset_id:
            raise ValueError("dataset_id must be set in EmbedJobConfig")

        logger.info(
            "Creating embed job for dataset=%s, model=%s",
            config.dataset_id,
            config.model,
        )

        kwargs: Dict[str, Any] = {
            "model": config.model,
            "dataset_id": config.dataset_id,
            "input_type": config.input_type,
        }
        if config.name is not None:
            kwargs["name"] = config.name
        if config.embedding_types is not None:
            kwargs["embedding_types"] = config.embedding_types
        if config.truncate is not None:
            kwargs["truncate"] = config.truncate

        job_response = self._client.embed_jobs.create(**kwargs)

        logger.info("Embed job created: %s", job_response.job_id)
        return {
            "job_id": job_response.job_id,
            "status": "processing",
        }

    def wait_for_embed_job(
        self,
        job_response: Any,
        timeout: Optional[float] = None,
        interval: float = 2.0,
    ) -> Dict[str, Any]:
        """Wait for an embed job to complete.

        Polls the job status at the specified interval until it reaches
        a terminal state (complete or failed).

        Args:
            job_response: The response from create_embed_job or the raw
                Cohere CreateEmbedJobResponse.
            timeout: Maximum seconds to wait. None for no limit.
            interval: Seconds between status polls.

        Returns:
            A dict with the completed job information.

        Raises:
            TimeoutError: If the job does not complete within the timeout.
            Exception: If the job fails.
        """
        logger.info("Waiting for embed job to complete...")
        result = self._client.wait(
            job_response,
            timeout=timeout,
            interval=interval,
        )
        logger.info("Embed job completed: status=%s", result.status)
        return {
            "job_id": result.meta.job_id if hasattr(result, "meta") else None,
            "status": str(result.status),
            "output_dataset_id": (
                result.output.id if hasattr(result, "output") and result.output else None
            ),
        }

    def _parse_response(self, response: Any) -> EmbeddingResult:
        """Parse a Cohere EmbedResponse into an EmbeddingResult.

        Args:
            response: The raw Cohere EmbedResponse (either
                EmbeddingsFloatsEmbedResponse or EmbeddingsByTypeEmbedResponse).

        Returns:
            A structured EmbeddingResult.
        """
        meta_dict = None
        if response.meta is not None:
            meta_dict = {}
            if hasattr(response.meta, "billed_units") and response.meta.billed_units:
                meta_dict["billed_units"] = {
                    k: v
                    for k, v in vars(response.meta.billed_units).items()
                    if v is not None
                }
            if hasattr(response.meta, "tokens") and response.meta.tokens:
                meta_dict["tokens"] = {
                    k: v
                    for k, v in vars(response.meta.tokens).items()
                    if v is not None
                }

        if response.response_type == "embeddings_floats":
            return EmbeddingResult(
                embeddings=response.embeddings,
                texts=response.texts,
                response_id=response.id,
                meta=meta_dict,
                response_type="embeddings_floats",
            )
        else:
            # EmbeddingsByTypeEmbedResponse
            typed_embeddings: Dict[str, List] = {}
            emb = response.embeddings
            for attr in ("float_", "int8", "uint8", "binary", "ubinary"):
                val = getattr(emb, attr, None)
                if val is not None:
                    # Normalize "float_" back to "float" for user-facing output
                    key = "float" if attr == "float_" else attr
                    typed_embeddings[key] = val

            return EmbeddingResult(
                embeddings=typed_embeddings,
                texts=response.texts or [],
                response_id=response.id,
                meta=meta_dict,
                response_type="embeddings_by_type",
            )

    def close(self) -> None:
        """Shut down the thread pool executor."""
        self._executor.shutdown(wait=False)
        logger.info("Embedding client closed")

    def __enter__(self) -> "EmbeddingClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
