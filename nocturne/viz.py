"""Mel-spectrogram pictures for the GUI (fast enough for live previews while the model works)."""

from __future__ import annotations

import numpy as np
from matplotlib import colormaps

_CMAP = colormaps["magma"]


def mel_image(mel: np.ndarray | None, height_scale: int = 2, max_width: int = 1400) -> np.ndarray | None:
    """(n_mels, frames) in [-1, 1] -> RGB uint8 picture, low pitches at the bottom."""
    if mel is None:
        return None
    m = np.asarray(mel, dtype=np.float32)
    if m.ndim != 2 or m.size == 0:
        return None
    m = np.clip((np.nan_to_num(m, nan=-1.0) + 1.0) / 2.0, 0.0, 1.0)[::-1]
    if m.shape[1] > max_width:  # long takes: thin out frames so pictures stay light
        idx = np.linspace(0, m.shape[1] - 1, max_width).astype(int)
        m = m[:, idx]
    rgb = (_CMAP(m)[..., :3] * 255).astype(np.uint8)
    if height_scale > 1:
        rgb = np.repeat(rgb, height_scale, axis=0)
    return rgb
