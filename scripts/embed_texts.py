#!/usr/bin/env python3
"""
Embed texts using the Cohere Embed API.

Reads texts from stdin (one per line), a file, or inline arguments,
generates embeddings, and writes the results to a JSON or NumPy file.

Usage:
    # Embed inline texts
    python scripts/embed_texts.py --texts "Hello world" "Machine learning is great"

    # Embed texts from a file (one per line)
    python scripts/embed_texts.py --input-file documents.txt

    # Use a custom config and save as NumPy
    python scripts/embed_texts.py --input-file docs.txt --config config/default.yaml --format numpy

    # Embed search queries (instead of documents)
    python scripts/embed_texts.py --texts "What is ML?" --input-type search_query
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embedding import EmbeddingClient, EmbeddingConfig
from src.utils import load_config, save_embeddings_json, save_embeddings_numpy
from src.utils.config_loader import config_to_embedding_config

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
    # Input sources (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--texts",
        nargs="+",
        help="Texts to embed (provided inline).",
    )
    input_group.add_argument(
        "--input-file",
        type=str,
        help="Path to a text file with one text per line.",
    )

    # Configuration
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML config file (default: uses built-in defaults).",
    )

    # Model overrides
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override the embedding model (e.g., embed-english-v3.0).",
    )
    parser.add_argument(
        "--input-type",
        type=str,
        choices=["search_document", "search_query", "classification", "clustering"],
        default=None,
        help="Override the input type.",
    )
    parser.add_argument(
        "--embedding-types",
        nargs="+",
        choices=["float", "int8", "uint8", "binary", "ubinary"],
        default=None,
        help="Override embedding output types.",
    )

    # Output
    parser.add_argument(
        "--output",
        type=str,
        default="output/embeddings.json",
        help="Output file path (default: output/embeddings.json).",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["json", "numpy"],
        default="json",
        help="Output format (default: json).",
    )

    # API
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Cohere API key (default: reads CO_API_KEY env var).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load texts
    if args.texts:
        texts = args.texts
    else:
        input_path = Path(args.input_file)
        if not input_path.exists():
            logger.error("Input file not found: %s", args.input_file)
            sys.exit(1)
        texts = [
            line.strip()
            for line in input_path.read_text().splitlines()
            if line.strip()
        ]

    if not texts:
        logger.error("No texts provided for embedding")
        sys.exit(1)

    logger.info("Loaded %d texts for embedding", len(texts))

    # Build configuration
    if args.config:
        raw_config = load_config(args.config)
        config = config_to_embedding_config(raw_config)
    else:
        config = EmbeddingConfig()

    # Apply CLI overrides
    if args.model:
        config.model = args.model
    if args.input_type:
        config.input_type = args.input_type
    if args.embedding_types:
        config.embedding_types = args.embedding_types

    # Run embedding
    with EmbeddingClient(
        api_key=args.api_key,
        max_workers=config.max_workers,
    ) as client:
        result = client.embed(texts, config)

    logger.info(
        "Generated embeddings: response_id=%s, type=%s, count=%d",
        result.response_id,
        result.response_type,
        len(result.texts),
    )

    # Save output
    if args.format == "numpy":
        if result.response_type != "embeddings_floats":
            logger.error("NumPy output requires float embedding type only")
            sys.exit(1)
        save_embeddings_numpy(result.embeddings, args.output)
    else:
        save_embeddings_json(
            result.embeddings,
            result.texts,
            args.output,
            metadata=result.meta,
        )

    logger.info("Done. Output written to %s", args.output)


if __name__ == "__main__":
    main()
