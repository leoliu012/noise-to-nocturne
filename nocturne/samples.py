"""Precomputed samples for instant playback (proposal Section 11).

A folder of WAV files, ideally with an index.json written by whoever generates them:

    {"items": [
        {"file": "diffusion_seed0.wav", "kind": "diffusion", "title": "From scratch, seed 0", "seed": 0},
        {"file": "baseline_seed0.wav",  "kind": "baseline",  "title": "GMM baseline, seed 0", "seed": 0},
        {"file": "guided_hum_s050.wav", "kind": "guided", "strength": 0.5, "input": "inputs/hum.wav"}
    ]}

Without index.json, the kind is read from the file-name prefix (diffusion_, baseline_, guided_, ...).
"""

from __future__ import annotations

import json
from pathlib import Path

KINDS = ("diffusion", "baseline", "guided", "roundtrip", "input")


class SampleBank:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.items: list[dict] = []
        if not self.folder.is_dir():
            return
        index = self.folder / "index.json"
        if index.exists():
            for item in json.loads(index.read_text()).get("items", []):
                path = self.folder / item["file"]
                if not path.exists():
                    continue
                item = dict(item, path=str(path))
                item.setdefault("kind", "other")
                item.setdefault("title", path.stem.replace("_", " "))
                if item.get("input") and (self.folder / item["input"]).exists():
                    item["input_path"] = str(self.folder / item["input"])
                self.items.append(item)
        else:
            for path in sorted(self.folder.rglob("*.wav")):
                kind = next((k for k in KINDS if path.stem.startswith(k)), "other")
                self.items.append({"file": str(path.relative_to(self.folder)), "path": str(path),
                                   "kind": kind, "title": path.stem.replace("_", " ")})

    def by_kind(self, *kinds: str) -> list[dict]:
        return [i for i in self.items if i.get("kind") in kinds]

    def find(self, title: str) -> dict | None:
        return next((i for i in self.items if self.label(i) == title), None)

    @staticmethod
    def label(item: dict) -> str:
        return f"[{item.get('kind', 'other')}] {item.get('title', item['file'])}"

    def __len__(self) -> int:
        return len(self.items)
