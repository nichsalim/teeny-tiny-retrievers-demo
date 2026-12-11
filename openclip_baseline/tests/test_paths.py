import json
from pathlib import Path

from src.paths import image_name

ROOT = Path(__file__).resolve().parents[1]


def test_windows_path_gives_bare_name_on_any_os():
    assert image_name(r"C:\Users\Someone\Desktop\data\images\00042.jpg") == "00042.jpg"


def test_posix_and_bare_names_are_unchanged():
    assert image_name("/app/data/images/00042.jpg") == "00042.jpg"
    assert image_name("00042.jpg") == "00042.jpg"


def test_every_stored_path_maps_to_a_distinct_image_name():
    paths = json.loads((ROOT / "artifacts" / "image_paths.json").read_text(encoding="utf-8"))
    names = [image_name(p) for p in paths]
    assert len(set(names)) == len(paths) == 5000
    assert all(n.endswith(".jpg") and "\\" not in n and "/" not in n for n in names)
