"""Configuration loader for YAML config files."""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

from ..embedding.models import EmbeddingConfig

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load and validate a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A dict containing the parsed configuration.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        config = yaml.safe_load(f)

    logger.info("Loaded configuration from %s", config_path)
    return config


def config_to_embedding_config(raw: Dict[str, Any]) -> EmbeddingConfig:
    """Convert a raw YAML config dict to an EmbeddingConfig.

    Args:
        raw: The parsed YAML configuration dictionary.

    Returns:
        An EmbeddingConfig populated from the YAML values.
    """
    model_section = raw.get("model", {})
    input_section = raw.get("input", {})
    embedding_section = raw.get("embedding", {})
    batching_section = raw.get("batching", {})

    return EmbeddingConfig(
        model=model_section.get("name", "embed-english-v3.0"),
        input_type=input_section.get("input_type", "search_document"),
        embedding_types=embedding_section.get("types", ["float"]),
        truncate=input_section.get("truncate", "END"),
        batching=batching_section.get("enabled", True),
        max_workers=batching_section.get("max_workers", 64),
    )
