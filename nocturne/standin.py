"""A stand-in PianoModel so the GUI and the agent can be built and demonstrated before training ends.

It is NOT the diffusion model and has nothing learned in it. The GUI shows a
warning whenever it is in use. What it does:
  * with a recording: pitch-track the melody (pYIN), change a share `strength`
    of the notes, and render them with a simple piano-like synthesizer;
  * without one (or strength 1): a random short phrase from the same synthesizer.

It reports progress over `simulate_seconds` with fake previews that fade from
noise into the result, so the live preview, the progress bar and the Stop
button can be tested with a realistic wait.
"""

from __future__ import annotations

import math
import time

import numpy as np

from . import audio, melody
from .model_api import ModelOutput, PianoModel, ProgressFn


def cosine_alpha_bar(T: int = 1000, s: float = 0.008) -> np.ndarray:
    """Only for the slider readout of the stand-in (mirrors proposal Section 5)."""
    f = [math.cos(((t / T + s) / (1 + s)) * math.pi / 2) ** 2 for t in range(T + 1)]
    ab = np.array(f) / f[0]
    betas = np.minimum(1 - ab[1:] / ab[:-1], 0.999)
    return np.concatenate([[1.0], np.cumprod(1 - betas)])


class StandIn(PianoModel):
    name = "Stand-in synthesizer (not the diffusion model)"
    sample_rate = 22050
    max_input_seconds = 12.0
    supports_guided = True
    is_trained_model = False

    def __init__(self, simulate_seconds: float = 0.0, clip_seconds: float = 11.9):
        self.simulate_seconds = simulate_seconds
        self.clip_seconds = clip_seconds
        self.alpha_bar = cosine_alpha_bar()
        self.T = len(self.alpha_bar) - 1

    def t0_for_strength(self, strength: float) -> int:
        if strength >= 1.0:
            return self.T
        return int(np.argmin(np.abs(self.alpha_bar[1:] - (1.0 - strength)))) + 1

    def describe_strength(self, strength: float) -> dict:
        t0 = self.t0_for_strength(strength)
        return {"t0": t0, "T": self.T, "alpha_bar": float(self.alpha_bar[t0])}

    def generate(self, recording, strength, seed, progress: ProgressFn | None = None) -> ModelOutput:
        sr = self.sample_rate
        t0 = self.T if recording is None else self.t0_for_strength(strength)
        from_scratch = recording is None or t0 >= self.T
        tracked = 0
        if from_scratch:
            seconds = self.clip_seconds
            notes = melody.random_phrase(seed, seconds)
        else:
            seconds = len(recording) / sr
            if progress:
                progress(0.05, "stand-in: tracking the melody (pYIN)", None)
            found = melody.track_notes(audio.normalize_loudness(recording, -20.0), sr)
            tracked = len(found)
            notes = melody.vary_notes(found, strength, seed) if found else melody.random_phrase(seed, seconds)
        wav = melody.render_notes(notes, sr, seconds, "piano", seed)
        mel = audio.display_mel(wav, sr)

        if progress and self.simulate_seconds > 0:
            rng = np.random.default_rng(seed)
            noise = rng.standard_normal(mel.shape).astype(np.float32)
            n = 30
            for i in range(n):
                a = ((i + 1) / n) ** 2  # how much of the result shows through
                preview = np.clip(np.sqrt(a) * mel + np.sqrt(1 - a) * noise, -1, 1)
                progress(0.1 + 0.85 * (i + 1) / n, f"stand-in: fake step {n - i}/{n}", preview)
                time.sleep(self.simulate_seconds / n)

        return ModelOutput(wav, mel, {
            "t0": t0, "T": self.T, "alpha_bar_t0": float(self.alpha_bar[t0]), "from_scratch": from_scratch,
            "tracked_notes": tracked,
        })
