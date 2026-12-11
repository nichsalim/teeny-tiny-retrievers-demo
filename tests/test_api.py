"""Run with: pytest -q tests

The API tests run against placeholder assets generated into a temporary folder, so they
do not depend on (or touch) the real exported model in data/."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retrieval.metrics import recall_at_k  # noqa: E402
from retrieval.preprocess import center_crop, resize_shorter_side, to_model_input  # noqa: E402
from scripts.export_assets import clean_class_name, sample_gallery  # noqa: E402


# ------------------------------------------------------------ preprocessing
def test_resize_keeps_aspect_and_sets_shorter_side():
    assert resize_shorter_side(Image.new("RGB", (400, 300)), 256).size == (341, 256)
    assert resize_shorter_side(Image.new("RGB", (300, 400)), 256).size == (256, 341)


def test_center_crop_matches_torchvision_rounding():
    # torchvision: top = int(round((h - 224) / 2)), left = int(round((w - 224) / 2))
    image = Image.new("RGB", (341, 256))
    pixels = np.arange(341 * 256 * 3, dtype=np.uint32).reshape(256, 341, 3) % 251
    image = Image.fromarray(pixels.astype(np.uint8))
    cropped = np.asarray(center_crop(image, 224))
    top, left = int(round((256 - 224) / 2.0)), int(round((341 - 224) / 2.0))
    assert np.array_equal(cropped, pixels[top : top + 224, left : left + 224].astype(np.uint8))


def test_model_input_shape_and_normalization():
    array = to_model_input(Image.new("RGB", (500, 375), (124, 116, 104)))
    assert array.shape == (1, 3, 224, 224) and array.dtype == np.float32
    # (124/255 - 0.485) / 0.229 is about 0.006: a mean-coloured image is near zero
    assert np.abs(array).max() < 0.05


# ------------------------------------------------------------------ metrics
def test_recall_skips_singletons_and_removes_self():
    matrix = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9], [0.7, 0.7]], dtype=np.float32)
    labels = ["a", "a", "b", "b", "c"]
    result = recall_at_k(matrix, labels, ks=(1,))
    assert result["queries"] == 4
    assert result["recall_at_1"] == 1.0


def test_sample_gallery_keeps_whole_classes():
    labels = ["a"] * 3 + ["b"] * 2 + ["c"] * 1 + ["d"] * 4
    picked = sample_gallery(labels, target=5, seed=0)
    chosen = {labels[i] for i in picked}
    assert "c" not in chosen  # a class with one image can never produce a hit
    for label in chosen:
        assert sum(labels[i] == label for i in picked) == labels.count(label)


def test_clean_class_name():
    assert clean_class_name("001.Black_footed_Albatross") == "Black footed Albatross"
    assert clean_class_name("AM General Hummer SUV 2000") == "AM General Hummer SUV 2000"


# ---------------------------------------------------------------------- API
@pytest.fixture(scope="module")
def placeholder_root(tmp_path_factory):
    import subprocess

    out = tmp_path_factory.mktemp("placeholder")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_demo_assets.py"), "--out", str(out)], check=True, capture_output=True)
    return out


@pytest.fixture(scope="module")
def client(placeholder_root, monkeypatch_module):
    import importlib

    from fastapi.testclient import TestClient

    monkeypatch_module.setenv("DEMO_DATA_DIR", str(placeholder_root / "data"))
    import api.index

    module = importlib.reload(api.index)
    yield TestClient(module.app)
    monkeypatch_module.delenv("DEMO_DATA_DIR")
    importlib.reload(api.index)


@pytest.fixture(scope="module")
def monkeypatch_module():
    patcher = pytest.MonkeyPatch()
    yield patcher
    patcher.undo()


def _jpeg(color=(200, 120, 60), size=(640, 480)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_config_lists_datasets_and_a_live_student(client):
    config = client.get("/api/config").json()
    assert set(config["datasets"]) == {"sop", "cub", "cars"}
    assert any(s["live"] for s in config["students"].values())


def test_examples_have_ids_that_match_gallery_files(client, placeholder_root):
    items = client.get("/api/examples", params={"dataset": "sop", "count": 6, "seed": 1}).json()["items"]
    assert len(items) == 6
    for item in items:
        assert item["id"] == f"sop/{item['index']}"
        assert (placeholder_root / "web" / "public" / "gallery" / f"{item['id']}.jpg").is_file()


def test_example_search_excludes_query_and_marks_hits(client):
    query = client.get("/api/examples", params={"dataset": "cub", "count": 1}).json()["items"][0]
    body = client.post(
        "/api/search/gallery",
        json={"dataset": "cub", "index": query["index"], "teacher": "siglip", "size": "tiny", "k": 5},
    ).json()
    for side in ("teacher", "student"):
        results = body[side]["results"]
        assert len(results) == 5
        assert all(r["index"] != query["index"] for r in results)
        assert [r["rank"] for r in results] == [1, 2, 3, 4, 5]
        assert all(r["hit"] == (r["label"] == query["label"]) for r in results)
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)


def test_upload_fuses_several_photos(client):
    response = client.post(
        "/api/search",
        data={"dataset": "cars", "teacher": "mae", "size": "tiny", "k": "4"},
        files=[("files", ("a.jpg", _jpeg(), "image/jpeg")), ("files", ("b.jpg", _jpeg((20, 90, 160)), "image/jpeg"))],
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["photos"] == 2
    assert len(body["student"]["results"]) == 4
    assert body["timing_ms"]["inference"] >= 0


def test_upload_rejects_non_images_and_gallery_only_students(client):
    bad = client.post(
        "/api/search",
        data={"dataset": "cars", "teacher": "mae", "size": "tiny"},
        files=[("files", ("notes.txt", b"hello", "text/plain"))],
    )
    assert bad.status_code == 400 and "image" in bad.json()["detail"]
    base = client.post(
        "/api/search",
        data={"dataset": "cars", "teacher": "mae", "size": "base"},
        files=[("files", ("x.jpg", _jpeg(), "image/jpeg"))],
    )
    assert base.status_code == 400 and "not deployed" in base.json()["detail"]


def test_upload_limits_photo_count(client):
    files = [("files", (f"{i}.jpg", _jpeg(size=(64, 64)), "image/jpeg")) for i in range(7)]
    response = client.post("/api/search", data={"dataset": "sop", "teacher": "siglip", "size": "tiny"}, files=files)
    assert response.status_code == 400


def test_unknown_dataset_is_a_clear_400(client):
    response = client.post("/api/search/gallery", json={"dataset": "xyz", "index": 0, "teacher": "siglip", "size": "tiny"})
    assert response.status_code == 400
    assert "Unknown dataset" in response.json()["detail"]


# ------------------------------------------------- gallery image writer
def _records(tmp_path, labels):
    return [
        {"id": f"test-{i}", "label": str(label), "path": str(tmp_path / "shard_000" / f"test-{i}.jpg")}
        for i, label in enumerate(labels)
    ]


def test_gallery_writer_saves_only_picked_images_with_matching_labels(tmp_path, monkeypatch):
    import types

    from scripts.export_assets import ensure_gallery_images

    labels = [3, 3, 5, 5, 7]
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda name, split: [{"image": Image.new("RGB", (40, 30)), "label": l} for l in labels]
    monkeypatch.setitem(sys.modules, "datasets", fake)
    records = _records(tmp_path, labels)
    args = types.SimpleNamespace(prepare_images=True, images_root=tmp_path, run_dir=tmp_path)
    ensure_gallery_images("cars", records, [0, 1, 4], args)
    written = sorted(p.name for p in (tmp_path / "shard_000").iterdir())
    assert written == ["test-0.jpg", "test-1.jpg", "test-4.jpg"]


def test_gallery_writer_stops_when_dataset_order_differs(tmp_path, monkeypatch):
    import types

    from scripts.export_assets import ensure_gallery_images

    fake = types.ModuleType("tensorflow_datasets")

    class Builder:
        def download_and_prepare(self):
            pass

        def as_dataset(self, split):
            return [{"image": np.zeros((20, 20, 3), np.uint8), "class_id": 9} for _ in range(3)]

    fake.builder = lambda name, data_dir=None: Builder()
    fake.as_numpy = lambda split: split
    monkeypatch.setitem(sys.modules, "tensorflow_datasets", fake)
    records = _records(tmp_path, [1, 1, 2])
    args = types.SimpleNamespace(prepare_images=True, images_root=tmp_path, run_dir=tmp_path)
    with pytest.raises(SystemExit, match="label"):
        ensure_gallery_images("sop", records, [0, 1], args)


def test_gallery_writer_asks_for_flag_when_images_missing(tmp_path):
    import types

    from scripts.export_assets import ensure_gallery_images

    args = types.SimpleNamespace(prepare_images=False, images_root=tmp_path, run_dir=tmp_path)
    with pytest.raises(SystemExit, match="--prepare-images"):
        ensure_gallery_images("cub", _records(tmp_path, [1, 1]), [0, 1], args)
