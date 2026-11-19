"""Audio helpers for the app side: loading takes, loudness, pictures, a faithfulness readout.

The model's own mel pipeline and vocoder are not here; they belong to the model
(see nocturne/model_api.py).
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .config import DISPLAY, MelConfig

EPS = 1e-10


def to_mono_float(y: np.ndarray) -> np.ndarray:
    """Average channels and convert integer PCM to float in [-1, 1]."""
    y = np.asarray(y)
    if np.issubdtype(y.dtype, np.integer):
        y = y.astype(np.float32) / float(np.iinfo(y.dtype).max)
    y = y.astype(np.float32)
    if y.ndim == 2:
        # Gradio, soundfile and sounddevice give (samples, channels); librosa gives (channels, samples).
        y = y.mean(axis=1) if y.shape[0] > y.shape[1] else y.mean(axis=0)
    return y


def resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if int(sr_in) == int(sr_out):
        return np.asarray(y, dtype=np.float32)
    return librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=int(sr_in), target_sr=int(sr_out)).astype(np.float32)


def load_audio(source, sample_rate: int, max_seconds: float | None = None) -> np.ndarray:
    """A file path or a (sample_rate, array) tuple -> mono float32 at sample_rate, cut to max_seconds."""
    if isinstance(source, (str, Path)):
        path = str(source)
        try:
            y, sr = sf.read(path, always_2d=False)
            y = to_mono_float(y)
        except Exception:
            # Formats libsndfile cannot read (m4a from phones, webm from browsers) need ffmpeg.
            try:
                y, sr = librosa.load(path, sr=None, mono=True)
            except Exception as exc:  # pragma: no cover - depends on the machine
                raise RuntimeError(
                    f"Could not read {Path(path).name}. WAV, FLAC, OGG and MP3 always work; "
                    "for M4A or WebM install ffmpeg (macOS: brew install ffmpeg).") from exc
    else:
        sr, y = source
        y = to_mono_float(y)
    y = resample(y, int(sr), sample_rate)
    if max_seconds is not None:
        y = y[: int(max_seconds * sample_rate)]
    return y


def rms_db(y: np.ndarray) -> float:
    if y is None or len(y) == 0:
        return -120.0
    return float(20 * np.log10(np.sqrt(np.mean(np.square(y, dtype=np.float64))) + EPS))


def normalize_loudness(y: np.ndarray, target_rms_db: float, peak_limit: float = 0.99) -> np.ndarray:
    """Scale the whole clip to a target RMS level, then make sure it does not clip."""
    if y is None or y.size == 0 or rms_db(y) < -90:
        return y
    y = y * (10 ** ((target_rms_db - rms_db(y)) / 20))
    peak = float(np.max(np.abs(y)))
    if peak > peak_limit:
        y = y * (peak_limit / peak)
    return y.astype(np.float32)


def trim_silence(y: np.ndarray, top_db: float = 40.0) -> np.ndarray:
    """Drop leading and trailing silence (used for live takes from the microphone)."""
    if y.size == 0:
        return y
    _, (start, end) = librosa.effects.trim(y, top_db=top_db)
    return y[start:end]


def display_mel(y: np.ndarray, sr: int, cfg: MelConfig = DISPLAY) -> np.ndarray:
    """Mel-spectrogram in [-1, 1] for pictures, with the proposal's Table 2 settings.

    dB are taken relative to the clip's own loudest bin (a display choice), so this
    is not guaranteed to equal the model's input; models can provide to_mel instead.
    """
    y = resample(y, sr, cfg.sample_rate)
    y = normalize_loudness(y, cfg.target_rms_db)
    m = librosa.feature.melspectrogram(y=y, sr=cfg.sample_rate, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
                                       n_mels=cfg.n_mels, fmin=cfg.fmin, fmax=cfg.fmax, power=1.0, htk=True)
    s_db = librosa.amplitude_to_db(m, ref=np.max, top_db=-cfg.db_floor)
    return (2.0 * (s_db - cfg.db_floor) / (-cfg.db_floor) - 1.0).astype(np.float32)


def chroma_similarity(y_in: np.ndarray, y_out: np.ndarray, sr: int, active_db: float = -40.0) -> float | None:
    """Faithfulness readout (proposal Section 8.2): mean cosine similarity of per-frame chroma.

    Frames where the input is more than `active_db` below its loudest frame are skipped,
    since silent frames have no notes to keep. This is a live readout for the GUI; the
    experiment's own implementation is the reference for reported numbers.
    """
    n = min(len(y_in), len(y_out))
    n_fft, hop = 2048, 512
    if n < n_fft:
        return None
    y_in, y_out = y_in[:n], y_out[:n]
    c_in = librosa.feature.chroma_stft(y=y_in, sr=sr, n_fft=n_fft, hop_length=hop, norm=None)
    c_out = librosa.feature.chroma_stft(y=y_out, sr=sr, n_fft=n_fft, hop_length=hop, norm=None)
    energy = librosa.feature.rms(y=y_in, frame_length=n_fft, hop_length=hop)[0]
    frames = min(c_in.shape[1], c_out.shape[1], energy.shape[0])
    c_in, c_out, energy = c_in[:, :frames], c_out[:, :frames], energy[:frames]
    energy_db = 20 * np.log10(energy + EPS)
    active = energy_db > energy_db.max() + active_db
    if not active.any():
        return None
    num = np.sum(c_in * c_out, axis=0)
    den = np.linalg.norm(c_in, axis=0) * np.linalg.norm(c_out, axis=0) + EPS
    return float(np.mean((num / den)[active]))


def to_int16(y: np.ndarray) -> np.ndarray:
    return (np.clip(np.asarray(y, dtype=np.float32), -1, 1) * 32767).astype(np.int16)


def save_wav(path: str | Path, y: np.ndarray, sr: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(y, -1, 1), int(sr), subtype="PCM_16")
    return path
