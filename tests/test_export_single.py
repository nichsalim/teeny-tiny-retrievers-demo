"""Single-checkpoint export: manifest rebuilt from the test split, readable SOP names, argument checks.

These run without torch or TFDS: a small fake TFDS module stands in for the real one.
"""

import csv
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SUPERS = ["bicycle", "cabinet", "chair", "coffee_maker"]
ROWS = [(10, 2), (10, 2), (11, 3), (11, 3), (12, 0)]  # (class_id, super_class_id)


def _fake_tfds(monkeypatch):
    fake = types.ModuleType("tensorflow_datasets")
    calls = {"prepared": 0}

    class Label:
        names = SUPERS

    class Builder:
        info = types.SimpleNamespace(features={"class_id": object(), "super_class_id": Label(), "image": object()})

        def download_and_prepare(self):
            calls["prepared"] += 1

        def as_dataset(self, split, decoders=None):
            assert split == "test"
            image = b"skipped" if decoders else np.full((24, 32, 3), 120, np.uint8)
            return [{"image": image, "class_id": c, "super_class_id": s} for c, s in ROWS]

    fake.builder = lambda name, data_dir=None: Builder()
    fake.as_numpy = lambda split: split
    fake.decode = types.SimpleNamespace(SkipDecoding=lambda: "skip")
    monkeypatch.setitem(sys.modules, "tensorflow_datasets", fake)
    return calls


def test_manifest_is_rebuilt_in_the_teams_format(tmp_path, monkeypatch):
    from scripts.export_assets import build_test_manifest

    _fake_tfds(monkeypatch)
    path = tmp_path / "data" / "sop" / "manifests" / "test_manifest.csv"
    build_test_manifest("sop", path, types.SimpleNamespace(run_dir=tmp_path))
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["id"] for r in rows] == [f"test-{i}" for i in range(5)]
    assert [r["label"] for r in rows] == ["10", "10", "11", "11", "12"]
    assert {r["split"] for r in rows} == {"test"} and rows[0]["path"] == "test-0.jpg"


def test_sop_names_use_the_super_category(tmp_path, monkeypatch):
    from scripts.export_assets import build_test_manifest, class_names

    _fake_tfds(monkeypatch)
    build_test_manifest("sop", tmp_path / "data" / "sop" / "manifests" / "test_manifest.csv", types.SimpleNamespace(run_dir=tmp_path))
    names = class_names("sop", tmp_path)
    assert names["10"] == "Chair, product 10"
    assert names["11"] == "Coffee maker, product 11"
    assert names["12"] == "Bicycle, product 12"


def test_rebuilt_manifest_feeds_the_gallery_writer(tmp_path, monkeypatch):
    from scripts.export_assets import build_test_manifest, ensure_gallery_images

    _fake_tfds(monkeypatch)
    manifest = tmp_path / "data" / "sop" / "manifests" / "test_manifest.csv"
    build_test_manifest("sop", manifest, types.SimpleNamespace(run_dir=tmp_path))
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    images = tmp_path / "images"
    records = [dict(r, path=str(images / "shard_000" / r["path"])) for r in rows]  # what read_manifest does
    args = types.SimpleNamespace(prepare_images=True, images_root=images, run_dir=tmp_path)
    ensure_gallery_images("sop", records, [0, 1, 4], args)
    written = sorted(p.name for p in (images / "shard_000").iterdir())
    assert written == ["test-0.jpg", "test-1.jpg", "test-4.jpg"]
    assert Image.open(images / "shard_000" / "test-4.jpg").size == (32, 24)


def _parse(monkeypatch, argv):
    from scripts import export_assets

    monkeypatch.setattr(sys, "argv", ["export_assets.py", "--foundation-src", "src", "--images-root", "img", *argv])
    return export_assets.parse_args()


def test_checkpoint_needs_one_teacher_and_one_size(tmp_path, monkeypatch):
    weight = tmp_path / "best_student.pt"
    weight.write_bytes(b"x")
    with pytest.raises(SystemExit):
        _parse(monkeypatch, ["--checkpoint", str(weight)])  # defaults are all teachers and sizes
    args = _parse(monkeypatch, ["--checkpoint", str(weight), "--teachers", "mae", "--sizes", "base", "--live-sizes", "base"])
    assert args.checkpoint == weight and args.teachers == ["mae"] and args.sizes == ["base"]


def test_missing_checkpoint_is_reported(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        _parse(monkeypatch, ["--checkpoint", str(tmp_path / "nope.pt"), "--teachers", "mae", "--sizes", "base"])
