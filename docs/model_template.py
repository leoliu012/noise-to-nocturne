"""Template for connecting the trained model to the GUI and agent. Copy it, fill in the TODOs.

Only the four marked places need your code; everything else (recording, slider,
playback, pictures, the speaker agent) is handled by the app. Test it with:

    python -m nocturne gui --model team_model:load --checkpoint path/to/ema.pt

or in Colab:

    from nocturne.app import launch
    launch(model=team_model.load("ema.pt"), share=True)
"""

from __future__ import annotations

import numpy as np

from nocturne.model_api import ModelOutput, PianoModel


class NocturneDiffusion(PianoModel):
    name = "Mel-spectrogram DDPM"     # shown in the GUI header
    sample_rate = 22050               # Table 2
    max_input_seconds = 11.9          # one crop (1024 frames); longer takes are cut by the app
    supports_guided = True

    def __init__(self, checkpoint: str, device: str | None = None):
        # TODO 1: load the EMA weights, the noise schedule (alpha_bar for t = 0..T) and the vocoder.
        self.T = 1000
        self.alpha_bar = np.ones(self.T + 1)   # replace with the real schedule
        raise NotImplementedError

    def strength_to_t0(self, strength: float) -> int:
        """Slider value 1 - alpha_bar(t0) -> t0 (proposal Section 11)."""
        if strength >= 1.0:
            return self.T
        return int(np.argmin(np.abs(self.alpha_bar[1:] - (1.0 - strength)))) + 1

    def describe_strength(self, strength: float) -> dict:
        t0 = self.strength_to_t0(strength)
        return {"t0": t0, "T": self.T, "alpha_bar": float(self.alpha_bar[t0])}

    def to_mel(self, audio: np.ndarray) -> np.ndarray:
        # TODO 2: the Table 2 pipeline: audio -> (n_mels, frames) in [-1, 1]
        raise NotImplementedError

    def generate(self, recording, strength, seed, progress=None) -> ModelOutput:
        t0 = self.T if recording is None else self.strength_to_t0(strength)
        # TODO 3: Function 1 (recording is None or t0 == T): start from N(0, I).
        #         Function 2: y0 = self.to_mel(recording); x_t0 = sqrt(ab) y0 + sqrt(1 - ab) eps.
        #         Then the reverse steps from t0 down to 1. Inside the loop, every few steps:
        #             if progress: progress(i / n_steps, f"step t = {t}", x0_guess_as_numpy)
        #         (progress raises nocturne.Cancelled when the user presses Stop; let it propagate.)
        mel = ...
        # TODO 4: vocoder (Griffin-Lim or HiFi-GAN): mel -> audio at self.sample_rate
        audio = ...
        return ModelOutput(audio=audio, mel=mel, info={"t0": t0, "T": self.T, "from_scratch": t0 >= self.T,
                                                       "alpha_bar_t0": float(self.alpha_bar[t0])})


def load(checkpoint: str | None = None, device: str | None = None) -> NocturneDiffusion:
    return NocturneDiffusion(checkpoint, device)
