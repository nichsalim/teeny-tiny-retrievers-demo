"""Build a normalized CLIP embedding matrix for the local image set."""

import json
import time

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.config import (
    ARTIFACT_DIR,
    BATCH_SIZE,
    EMBEDDING_DIM,
    EMBEDDINGS_PATH,
    IMAGE_PATHS_PATH,
    INDEX_META_PATH,
    MANIFEST_PATH,
    MODEL_NAME,
    PRETRAINED,
)
from src.encoder import encode_images, get_device, load_encoder


def load_manifest_paths() -> list[str]:
    records = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return [record["path"] for record in records]


def index_images(batch_size: int = BATCH_SIZE) -> None:
    paths = load_manifest_paths()
    if not paths:
        raise SystemExit("Manifest is empty. Run prepare_dataset first.")

    device = get_device()
    model, preprocess, device = load_encoder(device)
    vectors = []
    started = time.perf_counter()

    for start in tqdm(range(0, len(paths), batch_size), desc="indexing"):
        chunk = paths[start : start + batch_size]
        images = []
        for path in chunk:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        features = encode_images(model, preprocess, images, device)
        vectors.append(features.cpu().numpy().astype(np.float32))

    elapsed = time.perf_counter() - started
    embeddings = np.concatenate(vectors, axis=0)
    _validate(embeddings, paths)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings)
    IMAGE_PATHS_PATH.write_text(json.dumps(paths, indent=2), encoding="utf-8")
    meta = {
        "count": int(embeddings.shape[0]),
        "dim": int(embeddings.shape[1]),
        "seconds": round(elapsed, 2),
        "bytes": EMBEDDINGS_PATH.stat().st_size,
        "model": MODEL_NAME,
        "pretrained": PRETRAINED,
        "device": str(device),
    }
    INDEX_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


def _validate(embeddings: np.ndarray, paths: list[str]) -> None:
    if embeddings.shape != (len(paths), EMBEDDING_DIM):
        raise RuntimeError(f"Unexpected shape {embeddings.shape} for {len(paths)} paths")
    if np.isnan(embeddings).any():
        raise RuntimeError("Embeddings contain NaN")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise RuntimeError(f"Embeddings are not unit-norm (min={norms.min():.4f}, max={norms.max():.4f})")


def main() -> None:
    index_images()


if __name__ == "__main__":
    main()
