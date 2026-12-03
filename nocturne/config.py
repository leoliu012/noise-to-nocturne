"""Display settings for spectrogram pictures (the project's shared mel settings).

These are only used to *draw* spectrograms when the model does not provide its
own to_mel(), and by the stand-in. The model's real mel pipeline belongs to the
model; if it implements PianoModel.to_mel, the GUI uses that instead.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MelConfig:
    sample_rate: int = 22050
    n_fft: int = 1024             # 46 ms frames
    hop_length: int = 256         # 11.6 ms, about 86 frames per second
    n_mels: int = 128
    fmin: float = 0.0
    fmax: float = 11025.0
    db_floor: float = -80.0       # values below are clipped, then everything is scaled to [-1, 1]
    target_rms_db: float = -20.0  # loudness used before drawing, so quiet takes are still visible


DISPLAY = MelConfig()
