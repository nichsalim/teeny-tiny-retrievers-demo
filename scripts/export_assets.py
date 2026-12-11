"""Export the trained students and a demo gallery for the app. Run this in Colab.

It reads what the team's notebooks already wrote to Google Drive
(MyDrive/foundation_matrix_run):

    checkpoints/{teacher}_sop_{size}/best_student.pt
    features/{dataset}/{teacher}/test_768.npy      (frozen teacher embeddings)
    data/{dataset}/manifests/test_manifest.csv

and writes, inside this project:

    data/manifest.json
    data/models/{teacher}_{size}.onnx               (only for --live-sizes)
    data/embeddings/*.npy                           (float16, one row per gallery image)
    web/public/gallery/{dataset}/{i}.jpg            (photos shown on the board)

Example (after the team's setup cells: unzip, install, Drive mount):

    python scripts/export_assets.py \
        --foundation-src /content/foundation_matrix/src \
        --run-dir /content/drive/MyDrive/foundation_matrix_run \
        --images-root /content/dataset_images \
        --prepare-images

Single checkpoint (no Drive run folder): pass the weight file directly. The test
manifest is rebuilt from the official TFDS / Hugging Face test split (labels only,
no full image export), and the frozen teacher is run on the sampled gallery:

    python scripts/export_assets.py \
        --foundation-src /content/foundation_matrix/src \
        --checkpoint /content/best_student.pt --teachers mae --sizes base --live-sizes base \
        --datasets sop --images-root /content/dataset_images

Two checks run before anything is written: the ONNX file must reproduce the
PyTorch student, and the app's NumPy preprocessing must reproduce the
torchvision transform used in training. Either failing stops the export.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retrieval.catalog import DATASETS, ONNX_INPUT, ONNX_OUTPUT, PREPROCESS, SIZES, TEACHERS  # noqa: E402
from retrieval.metrics import recall_at_k  # noqa: E402
from retrieval.preprocess import to_model_input  # noqa: E402

ONNX_TOLERANCE = 1e-3
PIXEL_TOLERANCE = 1e-4


# --------------------------------------------------------------------- data
def sample_gallery(labels: list[str], target: int, seed: int) -> list[int]:
    """Take whole classes (two or more images each) in random order until the gallery reaches `target`."""
    groups: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)
    names = sorted(label for label, rows in groups.items() if len(rows) >= 2)
    order = np.random.default_rng(seed).permutation(len(names))
    chosen: list[int] = []
    for position in order:
        if len(chosen) >= target:
            break
        chosen.extend(groups[names[int(position)]])
    return sorted(chosen)


def clean_class_name(raw: str) -> str:
    """'001.Black_footed_Albatross' -> 'Black footed Albatross'."""
    return re.sub(r"^\d+\.", "", raw).replace("_", " ").strip()


def class_names(dataset: str, run_dir: Path) -> dict[str, str]:
    """Readable class names where the source dataset provides them. Falls back to ids."""
    try:
        if dataset == "cub":
            import tensorflow_datasets as tfds

            names = tfds.builder("caltech_birds2011", data_dir=str(run_dir / "tfds")).info.features["label"].names
        elif dataset == "cars":
            from datasets import load_dataset_builder

            names = load_dataset_builder("tanganke/stanford_cars").info.features["label"].names
        else:
            supers_file = run_dir / "data" / "sop" / "manifests" / "super_classes.json"
            if not supers_file.is_file():
                return {}
            supers = json.loads(supers_file.read_text(encoding="utf-8"))
            return {label: f"{name.replace('_', ' ').capitalize()}, product {label}" for label, name in supers.items()}
        return {str(i): clean_class_name(name) for i, name in enumerate(names)}
    except Exception as error:  # names are a nicety; ids still work
        print(f"[warn] Could not read {dataset} class names ({error}). Showing class ids instead.")
        return {}


TFDS_NAMES = {"sop": "stanford_online_products", "cub": "caltech_birds2011"}


def build_test_manifest(dataset: str, manifest_path: Path, args) -> None:
    """Write test_manifest.csv in the team's format from the official test split.

    Only labels are read (images are not decoded), so this takes minutes, not the
    hour the team's full export takes. Rows match the team's ids: test-{index}.
    For SOP the super-category of every product is saved too, for readable names.
    """
    import csv

    print(f"[info] No {dataset} test manifest in the run folder; rebuilding it from the official test split.")
    labels: list[str] = []
    supers: dict[str, str] = {}
    if dataset == "cars":
        from datasets import load_dataset

        split = load_dataset("tanganke/stanford_cars", split="test")
        labels = [str(int(label)) for label in split["label"]]
    else:
        import tensorflow_datasets as tfds

        builder = tfds.builder(TFDS_NAMES[dataset], data_dir=str(args.run_dir / "tfds"))
        builder.download_and_prepare()
        features = builder.info.features
        super_names = None
        if "super_class_id" in features:
            try:
                super_names = features["super_class_id"].names
            except AttributeError:
                super_names = None
        split = builder.as_dataset(split="test", decoders={"image": tfds.decode.SkipDecoding()})
        for example in tfds.as_numpy(split):
            label = str(int(example["label"] if "label" in example else example["class_id"]))
            labels.append(label)
            if super_names is not None and "super_class_id" in example:
                supers[label] = str(super_names[int(example["super_class_id"])])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("id", "path", "label", "official_split", "split"))
        writer.writeheader()
        for index, label in enumerate(labels):
            writer.writerow({"id": f"test-{index}", "path": f"test-{index}.jpg", "label": label, "official_split": "test", "split": "test"})
    if supers:
        (manifest_path.parent / "super_classes.json").write_text(json.dumps(supers), encoding="utf-8")
    print(f"[ok] {dataset}: {len(labels)} test images, {len(set(labels))} classes.")


def ensure_gallery_images(dataset: str, records: list[dict], picked: list[int], args) -> None:
    """Write only the gallery JPEGs that are missing, in the team's sharded layout.

    The team's export_dataset writes every train and test image (about 120,000 for SOP).
    The demo needs only the sampled test images, so this reads the same official test split
    in the same order and saves just those. Each saved image's label is checked against the
    manifest, so a different ordering stops the export instead of mislabelling images.
    """
    missing = {int(records[i]["id"].split("-")[-1]): i for i in picked if not Path(records[i]["path"]).is_file()}
    if not missing:
        return
    if not args.prepare_images:
        raise SystemExit(
            f"{len(missing)} {dataset} gallery JPEGs are not on this runtime (for example {records[next(iter(missing.values()))]['path']}). "
            "They live on Colab's local disk and disappear when the runtime restarts. Run again with --prepare-images."
        )
    from PIL import Image

    def save(split_index: int, image, label: str) -> None:
        record = records[missing[split_index]]
        if str(label) != str(record["label"]):
            raise SystemExit(
                f"{dataset} test image {split_index} has label {label} but the manifest says {record['label']}. "
                "The dataset order differs from the team's export; use the team's data cell instead."
            )
        path = Path(record["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, quality=95)

    print(f"[info] Writing {len(missing)} {dataset} gallery JPEGs to {args.images_root / dataset} ...")
    if dataset == "cars":
        from datasets import load_dataset

        split = load_dataset("tanganke/stanford_cars", split="test")
        for split_index in sorted(missing):
            example = split[split_index]
            save(split_index, example["image"].convert("RGB"), str(int(example["label"])))
        return
    import tensorflow_datasets as tfds

    name = {"sop": "stanford_online_products", "cub": "caltech_birds2011"}[dataset]
    builder = tfds.builder(name, data_dir=str(args.run_dir / "tfds"))
    builder.download_and_prepare()
    remaining = set(missing)
    for split_index, example in enumerate(tfds.as_numpy(builder.as_dataset(split="test"))):
        if split_index in remaining:
            label = example["label"] if "label" in example else example["class_id"]
            save(split_index, Image.fromarray(example["image"]).convert("RGB"), str(int(label)))
            remaining.discard(split_index)
            if not remaining:
                break
    if remaining:
        raise SystemExit(f"{len(remaining)} {dataset} gallery images were not found in the TFDS test split.")


# ------------------------------------------------------------------- models
def torchvision_transform():
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(PREPROCESS["resize"]),
            transforms.CenterCrop(PREPROCESS["crop"]),
            transforms.ToTensor(),
            transforms.Normalize(PREPROCESS["mean"], PREPROCESS["std"]),
        ]
    )


def check_preprocessing(paths: list[str]) -> float:
    """The app's NumPy preprocessing must equal the torchvision transform used in training."""
    from PIL import Image

    transform = torchvision_transform()
    worst = 0.0
    for path in paths:
        image = Image.open(path).convert("RGB")
        reference = transform(image).numpy()[None, ...]
        ours = to_model_input(image, **{k: PREPROCESS[k] for k in ("resize", "crop")})
        worst = max(worst, float(np.abs(reference - ours).max()))
    if worst > PIXEL_TOLERANCE:
        raise SystemExit(f"App preprocessing differs from torchvision by {worst:.2e}. Do not deploy; report this.")
    return worst


class StudentEmbedding:  # built lazily so this file imports without torch
    @staticmethod
    def wrap(model):
        import torch
        import torch.nn.functional as F

        class Wrapper(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, pixel_values):
                tokens = self.inner.forward_features(pixel_values)
                return F.normalize(tokens[:, 0, :].float(), dim=-1)

        return Wrapper(model).eval()


def load_student(size: str, checkpoint: Path):
    import torch
    from foundation.models.students import load_student as build

    model = build(size)
    try:  # the team's checkpoints hold only tensors and plain numbers, so the safe loader is enough
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError:  # torch older than 1.13
        state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state["model"])
    model.eval()
    for module in model.modules():  # plain attention exports more reliably than the fused kernel
        if hasattr(module, "fused_attn"):
            module.fused_attn = False
    params = int(sum(t.numel() for t in state["model"].values() if hasattr(t, "numel")))
    return model, state, params


def export_onnx(wrapper, path: Path, opset: int) -> None:
    import torch

    dummy = torch.randn(2, 3, PREPROCESS["crop"], PREPROCESS["crop"])
    kwargs = dict(
        input_names=[ONNX_INPUT],
        output_names=[ONNX_OUTPUT],
        dynamic_axes={ONNX_INPUT: {0: "batch"}, ONNX_OUTPUT: {0: "batch"}},
        opset_version=opset,
        do_constant_folding=True,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(wrapper, dummy, str(path), dynamo=False, **kwargs)
    except TypeError:  # older torch without the dynamo switch
        torch.onnx.export(wrapper, dummy, str(path), **kwargs)


def check_onnx(wrapper, path: Path, batch: np.ndarray) -> float:
    import onnxruntime as ort
    import torch

    with torch.no_grad():
        reference = wrapper(torch.from_numpy(batch)).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    output = session.run(None, {ONNX_INPUT: batch})[0]
    worst = float(np.abs(reference - output).max())
    if worst > ONNX_TOLERANCE:
        raise SystemExit(f"{path.name} differs from PyTorch by {worst:.2e}. Do not deploy this file.")
    return worst


def encode(wrapper, paths: list[str], device, batch_size: int) -> np.ndarray:
    import torch
    from PIL import Image

    transform = torchvision_transform()
    wrapper = wrapper.to(device)
    rows = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch = torch.stack([transform(Image.open(p).convert("RGB")) for p in paths[start : start + batch_size]])
            rows.append(wrapper(batch.to(device)).float().cpu().numpy())
    wrapper.to("cpu")
    return np.concatenate(rows)


def encode_teacher(teacher: str, paths: list[str], device, batch_size: int) -> np.ndarray:
    """Frozen teacher embeddings for the gallery, computed exactly as the team's extract_teacher does."""
    import torch
    from PIL import Image
    from torchvision import transforms
    from foundation.models.teachers import TEACHERS as TEAM_TEACHERS, load_teacher, teacher_embedding

    normalization = TEAM_TEACHERS[teacher]["normalization"]
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(normalization["mean"], normalization["std"]),
        ]
    )
    model = load_teacher(teacher).to(device).eval()
    rows = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch = torch.stack([transform(Image.open(p).convert("RGB")) for p in paths[start : start + batch_size]])
            rows.append(teacher_embedding(model, batch.to(device), teacher).detach().cpu().numpy())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(rows)


# --------------------------------------------------------------------- main
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--foundation-src", type=Path, required=True, help="Path to foundation_matrix/src from the team's zip.")
    parser.add_argument("--run-dir", type=Path, default=Path("/content/export_run"), help="MyDrive/foundation_matrix_run (checkpoints, features, manifests). Missing parts are rebuilt here.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="One best_student.pt to export instead of the run folder's checkpoints. Needs exactly one --teachers and one --sizes.")
    parser.add_argument("--no-live-teachers", action="store_true", help="Skip a teacher whose cached test features are missing instead of running it on the gallery.")
    parser.add_argument("--images-root", type=Path, required=True, help="Where the JPEGs are on Colab's disk, e.g. /content/dataset_images.")
    parser.add_argument("--out", type=Path, default=ROOT, help="Project root that receives data/ and web/public/gallery/.")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--teachers", nargs="+", default=list(TEACHERS), choices=list(TEACHERS))
    parser.add_argument("--sizes", nargs="+", default=list(SIZES), choices=list(SIZES), help="Students whose gallery embeddings are exported.")
    parser.add_argument("--live-sizes", nargs="+", default=["tiny"], choices=list(SIZES), help="Students that also get an ONNX file for uploaded photos.")
    parser.add_argument("--gallery-size", type=int, default=1000, help="Approximate images per dataset (whole classes are kept).")
    parser.add_argument("--thumb-side", type=int, default=448, help="Longest side, in pixels, of the photos written for the board.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--prepare-images", action="store_true", help="Write missing gallery JPEGs from the TFDS / Hugging Face test split.")
    parser.add_argument("--report-url", default="")
    parser.add_argument("--code-url", default="")
    args = parser.parse_args()
    if args.checkpoint is not None:
        if len(args.teachers) != 1 or len(args.sizes) != 1:
            parser.error("--checkpoint needs exactly one --teachers and one --sizes, the ones the checkpoint was trained with.")
        if not args.checkpoint.is_file():
            parser.error(f"{args.checkpoint} does not exist.")
    return args


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.foundation_src))
    import torch
    from PIL import Image
    from foundation.data.manifests import read_manifest

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] Encoding on {device}.")

    data_dir, gallery_dir = args.out / "data", args.out / "web" / "public" / "gallery"
    staging = args.out / ".export_staging"
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "data" / "models").mkdir(parents=True)
    (staging / "data" / "embeddings").mkdir(parents=True)
    (staging / "gallery").mkdir(parents=True)

    manifest = {
        "version": 1,
        "placeholder": False,
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "preprocess": PREPROCESS,
        "teachers": {t: TEACHERS[t] for t in args.teachers},
        "sizes": {s: SIZES[s] for s in args.sizes},
        "datasets": {},
        "students": {},
        "embeddings": {"teacher": defaultdict(dict), "student": defaultdict(dict)},
        "metrics": {},
        "checks": {},
        "links": {"report": args.report_url, "code": args.code_url},
    }

    # 1. Galleries, thumbnails and teacher embeddings
    gallery_paths: dict[str, list[str]] = {}
    for dataset in args.datasets:
        manifest_dir = args.run_dir / "data" / dataset / "manifests"
        if not (manifest_dir / "test_manifest.csv").is_file():
            build_test_manifest(dataset, manifest_dir / "test_manifest.csv", args)
            args.prepare_images = True
        records = read_manifest(manifest_dir / "test_manifest.csv", image_dir=args.images_root / dataset)
        labels = [r["label"] for r in records]
        picked = sample_gallery(labels, args.gallery_size, args.seed)
        ensure_gallery_images(dataset, records, picked, args)
        names = class_names(dataset, args.run_dir)
        paths = [records[i]["path"] for i in picked]
        gallery_paths[dataset] = paths

        (staging / "gallery" / dataset).mkdir(parents=True)
        for position, path in enumerate(paths):
            thumb = Image.open(path).convert("RGB")
            thumb.thumbnail((args.thumb_side, args.thumb_side))
            thumb.save(staging / "gallery" / dataset / f"{position}.jpg", quality=82)

        items = []
        for i in picked:
            label = labels[i]
            default = f"Product {label}" if dataset == "sop" else f"Class {label}"
            items.append({"label": label, "name": names.get(label, default)})
        manifest["datasets"][dataset] = DATASETS[dataset] | {"items": items, "thumb_pattern": f"gallery/{dataset}/{{i}}.jpg"}

        worst = check_preprocessing(paths[:8])
        manifest["checks"][f"preprocess_{dataset}_max_abs_diff"] = worst
        print(f"[ok] {dataset}: {len(paths)} gallery images, preprocessing matches torchvision (max diff {worst:.1e}).")

        for teacher in args.teachers:
            source = args.run_dir / "features" / dataset / teacher / "test_768.npy"
            relative = f"embeddings/teacher_{teacher}_{dataset}.npy"
            if source.is_file():
                full = np.load(source, mmap_mode="r")
                if full.shape[0] != len(records):
                    raise SystemExit(f"{source} has {full.shape[0]} rows but the test manifest has {len(records)}.")
                rows = np.asarray(full[picked])
            elif args.no_live_teachers:
                print(f"[warn] {source} is missing, so the {teacher} teacher is skipped on {dataset}.")
                continue
            else:
                print(f"[info] No cached {teacher} features for {dataset}; running the frozen teacher on the {len(paths)} gallery images.")
                rows = encode_teacher(teacher, paths, device, args.batch_size)
            np.save(staging / "data" / relative, rows.astype(np.float16))
            manifest["embeddings"]["teacher"][teacher][dataset] = relative

    # 2. Students: ONNX (live sizes) and gallery embeddings (all sizes)
    for teacher in args.teachers:
        for size in args.sizes:
            key = f"{teacher}_{size}"
            checkpoint = args.checkpoint or args.run_dir / "checkpoints" / f"{teacher}_sop_{size}" / "best_student.pt"
            if not checkpoint.is_file():
                print(f"[warn] {checkpoint} is missing, so the {key} student is skipped.")
                continue
            model, state, params = load_student(size, checkpoint)
            wrapper = StudentEmbedding.wrap(model)
            onnx_relative, onnx_mb = None, None
            if size in args.live_sizes:
                onnx_relative = f"models/{key}.onnx"
                onnx_path = staging / "data" / onnx_relative
                export_onnx(wrapper, onnx_path, args.opset)
                sample = np.concatenate([to_model_input(Image.open(p)) for p in gallery_paths[args.datasets[0]][:4]])
                worst = check_onnx(wrapper, onnx_path, sample)
                manifest["checks"][f"onnx_{key}_max_abs_diff"] = worst
                onnx_mb = round(onnx_path.stat().st_size / 1e6, 1)
                print(f"[ok] {key}: ONNX {onnx_mb} MB matches PyTorch (max diff {worst:.1e}).")
            for dataset, paths in gallery_paths.items():
                matrix = encode(wrapper, paths, device, args.batch_size)
                relative = f"embeddings/student_{key}_{dataset}.npy"
                np.save(staging / "data" / relative, matrix.astype(np.float16))
                manifest["embeddings"]["student"][key][dataset] = relative
            epoch = state.get("epoch")
            manifest["students"][key] = {
                "teacher": teacher,
                "size": size,
                "arch": SIZES[size]["arch"],
                "dim": SIZES[size]["dim"],
                "params": params,
                "onnx": onnx_relative,
                "onnx_mb": onnx_mb,
                "best_epoch": int(epoch) if epoch is not None else None,
                "val_recall_at_1": float(state["score"]) if state.get("metric") == "recall_at_1" else None,
            }
            del model, wrapper
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # 3. Recall on the demo galleries (every image is a query once)
    for dataset in gallery_paths:
        labels = [item["label"] for item in manifest["datasets"][dataset]["items"]]
        scores = {}
        for teacher, files in manifest["embeddings"]["teacher"].items():
            if dataset in files:
                scores[f"teacher:{teacher}"] = recall_at_k(np.load(staging / "data" / files[dataset]), labels)
        for key, files in manifest["embeddings"]["student"].items():
            if dataset in files:
                scores[f"student:{key}"] = recall_at_k(np.load(staging / "data" / files[dataset]), labels)
        manifest["metrics"][dataset] = scores

    manifest["embeddings"] = {kind: dict(value) for kind, value in manifest["embeddings"].items()}
    (staging / "data" / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    # 4. Swap the staged export in only after everything succeeded
    for target, source in ((data_dir, staging / "data"), (gallery_dir, staging / "gallery")):
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
    shutil.rmtree(staging)

    size_mb = sum(f.stat().st_size for f in data_dir.rglob("*") if f.is_file()) / 1e6
    print(f"[done] data/ is {size_mb:.0f} MB, gallery thumbnails are in {gallery_dir}.")
    if size_mb > 350:
        print("[warn] data/ is large for a Vercel Python function (500 MB including dependencies). "
              "Use fewer --live-sizes, or set VERCEL_SUPPORT_LARGE_FUNCTIONS=1 on Vercel.")
    for dataset, scores in manifest["metrics"].items():
        line = ", ".join(f"{k} R@1 {v['recall_at_1']:.3f}" for k, v in scores.items())
        print(f"[metrics] {dataset}: {line}")


if __name__ == "__main__":
    main()
