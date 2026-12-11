"""Recall@K over a gallery where every image is used as a query once."""

from __future__ import annotations

import numpy as np


def recall_at_k(matrix: np.ndarray, labels: list[str], ks: tuple[int, ...] = (1, 10)) -> dict[str, float]:
    """Fraction of queries with a same-label image in the top K. The query is removed from its own gallery.

    Queries whose label has no other image in the gallery are skipped, because no hit is possible.
    """
    matrix = np.asarray(matrix, dtype=np.float32)
    matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    labels_arr = np.asarray(labels)
    scores = matrix @ matrix.T
    np.fill_diagonal(scores, -np.inf)
    same = labels_arr[:, None] == labels_arr[None, :]
    np.fill_diagonal(same, False)
    eligible = same.any(axis=1)
    if not eligible.any():
        raise ValueError("No label has two images, so recall cannot be computed.")
    kmax = max(ks)
    top = np.argpartition(-scores, kmax - 1, axis=1)[:, :kmax]
    order = np.take_along_axis(scores, top, axis=1).argsort(axis=1)[:, ::-1]
    top = np.take_along_axis(top, order, axis=1)
    hits = np.take_along_axis(same, top, axis=1)[eligible]
    result = {f"recall_at_{k}": float(hits[:, :k].any(axis=1).mean()) for k in ks}
    result["queries"] = int(eligible.sum())
    return result
