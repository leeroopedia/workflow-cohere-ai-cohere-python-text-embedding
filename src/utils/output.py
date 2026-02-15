"""Output utilities for saving embedding results."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


def save_embeddings_json(
    embeddings: Any,
    texts: List[str],
    output_path: str,
    metadata: Dict[str, Any] | None = None,
) -> None:
    """Save embeddings and texts to a JSON file.

    Args:
        embeddings: The embedding vectors (list of float lists or dict of typed embeddings).
        texts: The original texts corresponding to each embedding.
        output_path: Path to write the JSON output file.
        metadata: Optional metadata to include in the output.
    """
    output = {
        "texts": texts,
        "embeddings": embeddings,
    }
    if metadata:
        output["metadata"] = metadata

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("Saved %d embeddings to %s", len(texts), output_path)


def save_embeddings_numpy(
    embeddings: List[List[float]],
    output_path: str,
) -> None:
    """Save float embeddings as a NumPy .npy file.

    Args:
        embeddings: A list of float embedding vectors.
        output_path: Path to write the .npy file.

    Raises:
        ImportError: If numpy is not installed.
    """
    import numpy as np

    arr = np.array(embeddings, dtype=np.float32)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    np.save(path, arr)
    logger.info("Saved embeddings array with shape %s to %s", arr.shape, output_path)
