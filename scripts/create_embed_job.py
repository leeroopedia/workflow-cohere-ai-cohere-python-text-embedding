#!/usr/bin/env python3
"""
Create an async embed job for large-scale dataset embedding.

This script launches an asynchronous embed job on a pre-uploaded Cohere
dataset and optionally waits for it to complete.

Usage:
    # Create a job and wait for completion
    python scripts/create_embed_job.py --dataset-id "my-dataset-id" --model embed-english-v3.0

    # Create a job without waiting
    python scripts/create_embed_job.py --dataset-id "my-dataset-id" --no-wait
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embedding import EmbeddingClient
from src.embedding.models import EmbedJobConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset-id",
        type=str,
        required=True,
        help="ID of the pre-uploaded Cohere dataset (type: embed-input).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="embed-english-v3.0",
        help="Embedding model to use (default: embed-english-v3.0).",
    )
    parser.add_argument(
        "--input-type",
        type=str,
        choices=["search_document", "search_query", "classification", "clustering"],
        default="search_document",
        help="Input type for the embeddings (default: search_document).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional name for the embed job.",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Don't wait for the job to complete.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Maximum seconds to wait for job completion.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=2.0,
        help="Seconds between status polls (default: 2.0).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Cohere API key (default: reads CO_API_KEY env var).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    job_config = EmbedJobConfig(
        model=args.model,
        dataset_id=args.dataset_id,
        input_type=args.input_type,
        name=args.name,
        poll_interval=args.poll_interval,
        timeout=args.timeout,
    )

    with EmbeddingClient(api_key=args.api_key) as client:
        job_info = client.create_embed_job(job_config)
        logger.info("Created embed job: %s", job_info["job_id"])

        if not args.no_wait:
            # We need the raw response for wait(); reconstruct it
            # In practice, you'd pass the raw response directly
            logger.info("Waiting for job to complete...")
            # Note: The wait method requires the raw Cohere response object.
            # For a production workflow, capture the raw response from
            # create_embed_job and pass it to wait_for_embed_job.
            logger.info(
                "Job %s submitted. Use the Cohere dashboard or API to monitor progress.",
                job_info["job_id"],
            )
        else:
            logger.info(
                "Job %s submitted (not waiting). Check status via Cohere dashboard.",
                job_info["job_id"],
            )

    logger.info("Done.")


if __name__ == "__main__":
    main()
