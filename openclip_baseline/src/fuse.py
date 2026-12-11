"""Average normalized image embeddings into one query vector."""

import numpy as np


def fuse_embeddings(features: np.ndarray) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("Need at least one embedding")
    mean = matrix.mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm == 0:
        raise ValueError("Query embedding has zero length")
    return (mean / norm).astype(np.float32)
