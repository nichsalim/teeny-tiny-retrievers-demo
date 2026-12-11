"""Retrieval engine: loads the exported assets and answers queries.

Everything the app serves comes from data/manifest.json, written by
scripts/export_assets.py (real models) or scripts/make_demo_assets.py
(placeholder models for local testing).
"""

from __future__ import annotations

import json
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from .preprocess import to_model_input

DEFAULT_K = 40
MAX_K = 40


class RetrievalError(ValueError):
    """A request the engine cannot answer, with a message meant for the user."""


class Engine:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"{manifest_path} is missing. Run scripts/make_demo_assets.py for placeholder assets, "
                "or scripts/export_assets.py in Colab for the trained models."
            )
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self._sessions: dict[str, object] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ config
    def public_config(self) -> dict:
        """Everything the page needs to draw its controls."""
        m = self.manifest
        datasets = {}
        for key, ds in m["datasets"].items():
            datasets[key] = {
                "title": ds["title"],
                "short": ds["short"],
                "role": ds["role"],
                "count": len(ds["items"]),
                "classes": len({item["label"] for item in ds["items"]}),
                "thumb_pattern": ds["thumb_pattern"],
            }
        students = {}
        for key, st in m["students"].items():
            students[key] = {
                "teacher": st["teacher"],
                "size": st["size"],
                "arch": st["arch"],
                "dim": st["dim"],
                "params": st.get("params"),
                "onnx_mb": st.get("onnx_mb"),
                "best_epoch": st.get("best_epoch"),
                "val_recall_at_1": st.get("val_recall_at_1"),
                "live": bool(st.get("onnx")),
            }
        return {
            "placeholder": bool(m.get("placeholder")),
            "generated": m.get("generated"),
            "datasets": datasets,
            "teachers": m["teachers"],
            "sizes": m["sizes"],
            "students": students,
            "metrics": m.get("metrics", {}),
            "links": m.get("links", {}),
            "default_k": DEFAULT_K,
            "max_k": MAX_K,
        }

    def sample_queries(self, dataset: str, count: int, seed: int) -> list[dict]:
        """Random gallery images whose class has at least one other image, so a hit is possible."""
        items = self._dataset(dataset)["items"]
        counts: dict[str, int] = {}
        for item in items:
            counts[item["label"]] = counts.get(item["label"], 0) + 1
        eligible = [i for i, item in enumerate(items) if counts[item["label"]] > 1]
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(eligible), size=min(count, len(eligible)), replace=False)
        return [self._item(dataset, eligible[int(c)]) for c in chosen]

    # ----------------------------------------------------------------- queries
    def gallery_query(self, dataset: str, index: int, teacher: str, size: str, k: int) -> dict:
        """Teacher and student results for an image that is already in the gallery."""
        items = self._dataset(dataset)["items"]
        if not 0 <= index < len(items):
            raise RetrievalError(f"Image {index} is not in the {dataset} gallery (0 to {len(items) - 1}).")
        k = self._check_k(k)
        student_key = self._student_key(teacher, size)
        started = time.perf_counter()
        student_matrix = self._embeddings("student", student_key, dataset)
        student_rows = self._search(student_matrix, student_matrix[index], k, exclude=index)
        teacher_matrix = self._embeddings("teacher", teacher, dataset)
        teacher_rows = self._search(teacher_matrix, teacher_matrix[index], k, exclude=index)
        search_ms = (time.perf_counter() - started) * 1000
        query_label = items[index]["label"]
        return {
            "mode": "gallery",
            "dataset": dataset,
            "query": self._item(dataset, index),
            "teacher": self._result_block(dataset, teacher_rows, query_label),
            "student": self._result_block(dataset, student_rows, query_label),
            "timing_ms": {"search": round(search_ms, 2)},
        }

    def upload_query(self, dataset: str, images: list, teacher: str, size: str, k: int) -> dict:
        """Run the student live on one or more uploaded photos and search the gallery.

        Several photos are combined the way the original Whiteboard did: each embedding is
        L2-normalized, the mean is taken, and the mean is normalized again.
        """
        if not images:
            raise RetrievalError("Add at least one photo.")
        k = self._check_k(k)
        student_key = self._student_key(teacher, size)
        if not self.manifest["students"][student_key].get("onnx"):
            raise RetrievalError(
                f"The {teacher} {size} student is not deployed for live photos (only its gallery embeddings are). "
                "Pick a size marked as live."
            )
        spec = self.manifest["preprocess"]
        t0 = time.perf_counter()
        pixels = np.concatenate(
            [
                to_model_input(image, resize=spec["resize"], crop=spec["crop"], mean=tuple(spec["mean"]), std=tuple(spec["std"]))
                for image in images
            ]
        )
        t1 = time.perf_counter()
        session = self._session(student_key)
        output = session.run(None, {session.get_inputs()[0].name: pixels})[0]
        per_photo = _normalize(np.asarray(output, dtype=np.float32))
        query = _normalize(per_photo.mean(axis=0, keepdims=True))[0]
        t2 = time.perf_counter()
        matrix = self._embeddings("student", student_key, dataset)
        rows = self._search(matrix, query, k)
        t3 = time.perf_counter()
        return {
            "mode": "upload",
            "dataset": dataset,
            "photos": len(images),
            "student": self._result_block(dataset, rows, None),
            "timing_ms": {
                "preprocess": round((t1 - t0) * 1000, 2),
                "inference": round((t2 - t1) * 1000, 2),
                "search": round((t3 - t2) * 1000, 2),
            },
        }

    # ----------------------------------------------------------------- helpers
    def _dataset(self, dataset: str) -> dict:
        try:
            return self.manifest["datasets"][dataset]
        except KeyError:
            raise RetrievalError(f"Unknown dataset {dataset!r}. Choose one of {sorted(self.manifest['datasets'])}.") from None

    def _student_key(self, teacher: str, size: str) -> str:
        key = f"{teacher}_{size}"
        if key not in self.manifest["students"]:
            raise RetrievalError(f"There is no {size} student for the {teacher} teacher in this export.")
        return key

    @staticmethod
    def _check_k(k: int) -> int:
        if not 1 <= int(k) <= MAX_K:
            raise RetrievalError(f"k must be between 1 and {MAX_K}.")
        return int(k)

    def _item(self, dataset: str, index: int) -> dict:
        ds = self._dataset(dataset)
        item = ds["items"][index]
        return {
            "id": f"{dataset}/{index}",
            "index": index,
            "label": item["label"],
            "name": item.get("name") or item["label"],
            "thumb": ds["thumb_pattern"].replace("{i}", str(index)),
        }

    def _result_block(self, dataset: str, rows: list[tuple[int, float]], query_label: str | None) -> dict:
        results = []
        for rank, (index, score) in enumerate(rows, start=1):
            entry = self._item(dataset, index) | {"rank": rank, "score": round(float(score), 4)}
            if query_label is not None:
                entry["hit"] = entry["label"] == query_label
            results.append(entry)
        block = {"results": results}
        if query_label is not None:
            hits = [r["hit"] for r in results]
            block["hit_at_1"] = bool(hits and hits[0])
            block["hits"] = int(sum(hits))
            first = next((r["rank"] for r in results if r["hit"]), None)
            block["first_hit_rank"] = first
        return block

    @staticmethod
    def _search(matrix: np.ndarray, query: np.ndarray, k: int, exclude: int | None = None) -> list[tuple[int, float]]:
        scores = matrix @ query
        if exclude is not None:
            scores = scores.copy()
            scores[exclude] = -np.inf
        k = min(k, len(scores) - (1 if exclude is not None else 0))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(i), float(scores[i])) for i in top]

    def _embeddings(self, kind: str, key: str, dataset: str) -> np.ndarray:
        try:
            relative = self.manifest["embeddings"][kind][key][dataset]
        except KeyError:
            raise RetrievalError(f"No {kind} embeddings for {key} on {dataset} in this export.") from None
        return _load_matrix(str(self.data_dir / relative))

    def _session(self, student_key: str):
        with self._lock:
            if student_key not in self._sessions:
                import onnxruntime as ort

                options = ort.SessionOptions()
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                path = self.data_dir / self.manifest["students"][student_key]["onnx"]
                self._sessions[student_key] = ort.InferenceSession(
                    str(path), sess_options=options, providers=["CPUExecutionProvider"]
                )
            return self._sessions[student_key]


@lru_cache(maxsize=64)
def _load_matrix(path: str) -> np.ndarray:
    return _normalize(np.load(path).astype(np.float32))


def _normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.maximum(norms, eps)
