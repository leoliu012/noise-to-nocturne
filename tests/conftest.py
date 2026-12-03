import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nocturne import melody  # noqa: E402
from nocturne.model_api import ModelOutput, PianoModel  # noqa: E402

SR = 22050
TWINKLE = [60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60]


@pytest.fixture
def twinkle() -> np.ndarray:
    notes = [melody.Note(0.5 * i, 0.45, p, 0.8) for i, p in enumerate(TWINKLE)]
    return melody.render_notes(notes, SR, timbre="sine")


class FakeModel(PianoModel):
    """Records what the app passes in; returns a tone whose pitch depends on the seed."""

    name = "Fake model"
    sample_rate = 16000
    max_input_seconds = 5.0

    def __init__(self, steps: int = 5, guided: bool = True):
        self.calls = []
        self.steps = steps
        self.supports_guided = guided

    def describe_strength(self, strength):
        return {"t0": int(round(strength * 1000)), "T": 1000}

    def generate(self, recording, strength, seed, progress=None):
        self.calls.append({"recording": None if recording is None else recording.copy(),
                           "strength": strength, "seed": seed})
        for i in range(self.steps):
            if progress:
                progress((i + 1) / self.steps, f"step {i}", np.zeros((8, 16)) if i % 2 else None)
        n = len(recording) if recording is not None else self.sample_rate * 2
        t = np.arange(n) / self.sample_rate
        y = 0.3 * np.sin(2 * np.pi * (220 + seed % 100) * t).astype(np.float32)
        return ModelOutput(y, None, {"from_scratch": recording is None})


class FakeSamplerModel(FakeModel):
    """A FakeModel that offers two samplers and records which one it was asked for."""

    samplers = {"plain": "Plain sampler", "fixed": "Fixed sampler"}
    sampler_help = "Two ways to sample."

    def generate(self, recording, strength, seed, progress=None, sampler="plain"):
        out = super().generate(recording, strength, seed, progress)
        self.calls[-1]["sampler"] = sampler
        out.info["sampler"] = self.samplers[sampler]
        return out


@pytest.fixture
def fake_model():
    return FakeModel()
