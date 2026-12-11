import numpy as np
import pytest

from src.fuse import fuse_embeddings
from src.whiteboard_state import BoardState


def test_fuse_embeddings_averages_and_renormalizes():
    features = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    fused = fuse_embeddings(features)
    assert fused.shape == (2,)
    assert fused.dtype == np.float32
    assert np.isclose(np.linalg.norm(fused), 1.0)
    assert np.allclose(fused, np.array([np.sqrt(0.5), np.sqrt(0.5)], dtype=np.float32))


def test_fuse_embeddings_rejects_empty():
    with pytest.raises(ValueError):
        fuse_embeddings(np.zeros((0, 2), dtype=np.float32))


def test_board_state_round_trip(tmp_path):
    valid = {"00001.jpg", "00002.jpg", "00003.jpg"}
    board = BoardState(tmp_path / "state.json", valid)

    assert board.read() == {"results": [], "saved": []}

    with pytest.raises(ValueError):
        board.write_results(["00002.jpg", "missing.jpg"])
    assert board.read()["results"] == []

    state = board.write_results(["00002.jpg", "00001.jpg"])
    assert state["results"] == ["00002.jpg", "00001.jpg"]

    saved = board.add_saved(["00001.jpg", "00001.jpg", "00003.jpg"])
    assert saved["saved"] == ["00001.jpg", "00003.jpg"]
    again = board.add_saved(["00003.jpg"])
    assert again["saved"] == ["00001.jpg", "00003.jpg"]

    removed = board.remove_saved("00001.jpg")
    assert removed["saved"] == ["00003.jpg"]
    with pytest.raises(KeyError):
        board.remove_saved("00001.jpg")

    reloaded = BoardState(tmp_path / "state.json", valid).read()
    assert reloaded == {"results": ["00002.jpg", "00001.jpg"], "saved": ["00003.jpg"]}
