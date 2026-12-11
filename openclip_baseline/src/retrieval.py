"""Cosine top-K search over precomputed image embeddings."""

import argparse
import json
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

from src.config import EMBEDDINGS_PATH, IMAGE_PATHS_PATH
from src.encoder import encode_images, encode_pil, get_device, load_encoder
from src.fuse import fuse_embeddings


@dataclass
class SearchResult:
    path: str
    score: float


class Retriever:
    def __init__(self):
        if not EMBEDDINGS_PATH.exists() or not IMAGE_PATHS_PATH.exists():
            raise FileNotFoundError(
                "Missing artifacts. Run `python -m src.indexer` before searching."
            )
        self.embeddings = np.load(EMBEDDINGS_PATH)
        self.paths = json.loads(IMAGE_PATHS_PATH.read_text(encoding="utf-8"))
        self.model, self.preprocess, self.device = load_encoder(get_device())

    def search(self, image: Image.Image, k: int) -> tuple[list[SearchResult], dict]:
        encode_started = time.perf_counter()
        query = encode_pil(self.model, self.preprocess, image, self.device)
        encode_seconds = time.perf_counter() - encode_started
        return self._rank(query.detach().cpu().numpy(), k, encode_seconds)

    def search_images(self, images: list[Image.Image], k: int) -> tuple[list[SearchResult], dict]:
        if not images:
            raise ValueError("Add at least one photo")
        encode_started = time.perf_counter()
        features = encode_images(
            self.model,
            self.preprocess,
            [image.convert("RGB") for image in images],
            self.device,
        )
        query = fuse_embeddings(features.detach().cpu().numpy())
        encode_seconds = time.perf_counter() - encode_started
        return self._rank(query, k, encode_seconds)

    def _rank(self, query: np.ndarray, k: int, encode_seconds: float) -> tuple[list[SearchResult], dict]:
        vector = np.asarray(query, dtype=np.float32).reshape(-1)
        k = min(k, len(self.paths))
        search_started = time.perf_counter()
        scores = self.embeddings @ vector
        if k == len(scores):
            order = np.argsort(scores)[::-1]
        else:
            top = np.argpartition(scores, -k)[-k:]
            order = top[np.argsort(scores[top])[::-1]]
        search_seconds = time.perf_counter() - search_started
        results = [SearchResult(self.paths[int(i)], float(scores[int(i)])) for i in order]
        timing = {"encode_seconds": encode_seconds, "search_seconds": search_seconds}
        return results, timing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    retriever = Retriever()
    with Image.open(args.image) as image:
        results, timing = retriever.search(image, args.k)
    print(
        f"encode {timing['encode_seconds']:.3f}s  search {timing['search_seconds']:.3f}s"
    )
    for rank, result in enumerate(results, start=1):
        print(f"{rank:2d}  {result.score:.4f}  {result.path}")


if __name__ == "__main__":
    main()
