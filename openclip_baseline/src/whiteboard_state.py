"""Local JSON for the last result board and the saved set."""

import json
import threading
from pathlib import Path

from src.paths import image_name


class BoardState:
    def __init__(self, path: Path, valid_ids: set[str]):
        self.path = path
        self.valid_ids = set(valid_ids)
        self._lock = threading.Lock()

    def read(self) -> dict[str, list[str]]:
        with self._lock:
            return self._read()

    def write_results(self, ids: list[str]) -> dict[str, list[str]]:
        with self._lock:
            state = self._read()
            state["results"] = self._require(ids)
            self._write(state)
            return state

    def add_saved(self, ids: list[str]) -> dict[str, list[str]]:
        with self._lock:
            state = self._read()
            for name in self._require(ids):
                if name not in state["saved"]:
                    state["saved"].append(name)
            self._write(state)
            return state

    def remove_saved(self, image_id: str) -> dict[str, list[str]]:
        name = image_name(image_id)
        with self._lock:
            state = self._read()
            if name not in state["saved"]:
                raise KeyError(name)
            state["saved"] = [item for item in state["saved"] if item != name]
            self._write(state)
            return state

    def _require(self, ids: list[str]) -> list[str]:
        names = []
        for item in ids:
            name = image_name(item)
            if name not in self.valid_ids:
                raise ValueError(name)
            if name not in names:
                names.append(name)
        return names

    def _keep(self, ids) -> list[str]:
        names = []
        for item in ids if isinstance(ids, list) else []:
            name = image_name(item)
            if name in self.valid_ids and name not in names:
                names.append(name)
        return names

    def _read(self) -> dict[str, list[str]]:
        if not self.path.exists():
            return {"results": [], "saved": []}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return {
            "results": self._keep(raw.get("results", [])),
            "saved": self._keep(raw.get("saved", [])),
        }

    def _write(self, state: dict[str, list[str]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"results": state["results"], "saved": state["saved"]}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
