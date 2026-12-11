"""Write placeholder assets so the Whiteboard app runs before the trained models are exported.

The images are drawn shapes, the teachers are noisy class prototypes, and the
students are a tiny ONNX graph (average pool + random projection). Nothing here
is a result: the page shows a banner while these assets are in use.

    python scripts/make_demo_assets.py
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import zlib
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retrieval.catalog import DATASETS, ONNX_INPUT, ONNX_OUTPUT, PREPROCESS, SIZES, TEACHERS  # noqa: E402
from retrieval.metrics import recall_at_k  # noqa: E402
from retrieval.preprocess import to_model_input  # noqa: E402

SHAPES = ("circle", "square", "triangle", "diamond", "bar")
LAYOUT = {"sop": (16, 5), "cub": (12, 8), "cars": (12, 8)}  # classes, images per class


def draw_image(rng: np.random.Generator, label: int) -> Image.Image:
    class_rng = np.random.default_rng(1000 + label)
    background = tuple(int(v) for v in class_rng.integers(150, 240, size=3))
    ink = tuple(int(v) for v in class_rng.integers(20, 140, size=3))
    shape = SHAPES[label % len(SHAPES)]
    width, height = int(rng.integers(320, 480)), int(rng.integers(260, 400))
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    cx, cy = width * rng.uniform(0.35, 0.65), height * rng.uniform(0.35, 0.65)
    r = min(width, height) * rng.uniform(0.18, 0.3)
    if shape == "circle":
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=ink)
    elif shape == "square":
        draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=ink)
    elif shape == "triangle":
        draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=ink)
    elif shape == "diamond":
        draw.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=ink)
    else:
        angle = rng.uniform(0, math.pi)
        dx, dy = math.cos(angle) * r * 1.4, math.sin(angle) * r * 1.4
        draw.line((cx - dx, cy - dy, cx + dx, cy + dy), fill=ink, width=int(r * 0.5))
    return image


def student_graph(dim: int, seed: int) -> onnx.ModelProto:
    """(N,3,224,224) -> average pool to 8x8 -> 192 values -> random projection -> L2 norm."""
    weight = np.random.default_rng(seed).normal(size=(192, dim)).astype(np.float32)
    nodes = [
        helper.make_node("AveragePool", [ONNX_INPUT], ["pooled"], kernel_shape=[28, 28], strides=[28, 28]),
        helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
        helper.make_node("MatMul", ["flat", "weight"], ["raw"]),
        helper.make_node("ReduceL2", ["raw"], ["norm"], axes=[1], keepdims=1),
        helper.make_node("Div", ["raw", "norm"], [ONNX_OUTPUT]),
    ]
    graph = helper.make_graph(
        nodes,
        "placeholder_student",
        [helper.make_tensor_value_info(ONNX_INPUT, TensorProto.FLOAT, ["batch", 3, 224, 224])],
        [helper.make_tensor_value_info(ONNX_OUTPUT, TensorProto.FLOAT, ["batch", dim])],
        initializer=[numpy_helper.from_array(weight, name="weight")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT, help="Project root that receives data/ and web/public/gallery/.")
    parser.add_argument("--live-sizes", nargs="+", default=["tiny"], help="Student sizes that get an ONNX file.")
    args = parser.parse_args()

    import onnxruntime as ort

    data_dir, gallery_dir = args.out / "data", args.out / "web" / "public" / "gallery"
    for path in (data_dir, gallery_dir):
        if path.exists():
            shutil.rmtree(path)
    (data_dir / "models").mkdir(parents=True)
    (data_dir / "embeddings").mkdir(parents=True)

    rng = np.random.default_rng(0)
    manifest = {
        "version": 1,
        "placeholder": True,
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "preprocess": PREPROCESS,
        "teachers": TEACHERS,
        "sizes": SIZES,
        "datasets": {},
        "students": {},
        "embeddings": {"teacher": {}, "student": {}},
        "metrics": {},
        "links": {"report": "", "code": ""},
    }

    images: dict[str, list[Image.Image]] = {}
    for dataset, (n_classes, per_class) in LAYOUT.items():
        items, pictures = [], []
        for label in range(n_classes):
            for _ in range(per_class):
                pictures.append(draw_image(rng, label))
                items.append({"label": str(label), "name": f"Placeholder class {label}"})
        order = rng.permutation(len(items))
        items = [items[i] for i in order]
        pictures = [pictures[i] for i in order]
        (gallery_dir / dataset).mkdir(parents=True)
        for index, picture in enumerate(pictures):
            thumb = picture.copy()
            thumb.thumbnail((448, 448))
            thumb.save(gallery_dir / dataset / f"{index}.jpg", quality=82)
        manifest["datasets"][dataset] = DATASETS[dataset] | {
            "items": items,
            "thumb_pattern": f"gallery/{dataset}/{{i}}.jpg",
        }
        images[dataset] = pictures

    for teacher in TEACHERS:
        manifest["embeddings"]["teacher"][teacher] = {}
        for dataset, pictures in images.items():
            labels = [int(item["label"]) for item in manifest["datasets"][dataset]["items"]]
            prototypes = np.random.default_rng(zlib.crc32(f"{teacher}-{dataset}".encode())).normal(size=(max(labels) + 1, 768))
            noise = {"siglip": 4.6, "dinov3": 4.3, "mae": 6.5}[teacher]
            matrix = prototypes[labels] + noise * rng.normal(size=(len(labels), 768))
            relative = f"embeddings/teacher_{teacher}_{dataset}.npy"
            np.save(data_dir / relative, matrix.astype(np.float16))
            manifest["embeddings"]["teacher"][teacher][dataset] = relative

    for t_index, teacher in enumerate(TEACHERS):
        for s_index, (size, spec) in enumerate(SIZES.items()):
            key = f"{teacher}_{size}"
            model = student_graph(spec["dim"], seed=10 * t_index + s_index)
            onnx_relative = f"models/{key}.onnx"
            onnx.save(model, data_dir / onnx_relative)
            session = ort.InferenceSession(str(data_dir / onnx_relative), providers=["CPUExecutionProvider"])
            manifest["embeddings"]["student"][key] = {}
            for dataset, pictures in images.items():
                batch = np.concatenate([to_model_input(p) for p in pictures])
                matrix = session.run(None, {ONNX_INPUT: batch})[0]
                relative = f"embeddings/student_{key}_{dataset}.npy"
                np.save(data_dir / relative, matrix.astype(np.float16))
                manifest["embeddings"]["student"][key][dataset] = relative
            live = size in args.live_sizes
            if not live:
                (data_dir / onnx_relative).unlink()
            manifest["students"][key] = {
                "teacher": teacher,
                "size": size,
                "arch": spec["arch"],
                "dim": spec["dim"],
                "params": int(192 * spec["dim"]),
                "onnx": onnx_relative if live else None,
                "onnx_mb": round((192 * spec["dim"] * 4) / 1e6, 3) if live else None,
                "best_epoch": None,
                "val_recall_at_1": None,
            }

    for dataset in images:
        labels = [item["label"] for item in manifest["datasets"][dataset]["items"]]
        manifest["metrics"][dataset] = {}
        for teacher in TEACHERS:
            matrix = np.load(data_dir / manifest["embeddings"]["teacher"][teacher][dataset])
            manifest["metrics"][dataset][f"teacher:{teacher}"] = recall_at_k(matrix, labels)
        for key in manifest["students"]:
            matrix = np.load(data_dir / manifest["embeddings"]["student"][key][dataset])
            manifest["metrics"][dataset][f"student:{key}"] = recall_at_k(matrix, labels)

    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"Placeholder assets written to {data_dir} and {gallery_dir}.")


if __name__ == "__main__":
    main()
