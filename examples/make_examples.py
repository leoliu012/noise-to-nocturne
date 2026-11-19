"""Write synthetic example inputs for the GUI and the tests (run once: python examples/make_examples.py).

These stand in for the kinds of rough input in proposal Section 7 until the team's
own phone recordings exist (drop real recordings in this folder and they appear in
the GUI's example list too):

  twinkle_sine.wav     a melody rendered with sine waves ("synthesized rendering")
  twinkle_rough.wav    the same melody, slightly out of tune, with mains hum, hiss and room echo
  hummed_melody.wav    a voice-like tone with vibrato and vowel-like resonances ("humming")
  claps.wav            a rhythm of noise bursts with no pitch ("everyday sounds")

The melody is "Twinkle, Twinkle, Little Star" (traditional, public domain).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.signal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nocturne import audio, melody  # noqa: E402

SR = 22050
OUT = Path(__file__).resolve().parent
TWINKLE = [60, 60, 67, 67, 69, 69, 67, None, 65, 65, 64, 64, 62, 62, 60, None]


def twinkle_notes(beat: float = 0.5) -> list[melody.Note]:
    return [melody.Note(i * beat, beat * 0.9, p, 0.8) for i, p in enumerate(TWINKLE) if p is not None]


def sine_version() -> np.ndarray:
    return melody.render_notes(twinkle_notes(), SR, timbre="sine")


def rough_version(rng: np.random.Generator) -> np.ndarray:
    notes = [melody.Note(n.start + rng.normal(0, 0.03), n.duration, n.midi, n.velocity * rng.uniform(0.6, 1.0))
             for n in twinkle_notes()]
    y = melody.render_notes(notes, SR, timbre="piano", seed=3)
    # slightly out of tune: resample by +35 cents
    y = scipy.signal.resample(y, int(len(y) / 2 ** (35 / 1200))).astype(np.float32)
    t = np.arange(len(y)) / SR
    hum = 0.05 * np.sin(2 * np.pi * 60 * t) + 0.02 * np.sin(2 * np.pi * 120 * t)
    hiss = rng.normal(0, 0.02, len(y))
    echo = np.zeros_like(y)
    d = int(0.09 * SR)
    echo[d:] = 0.35 * y[:-d]
    return (y + echo + hum + hiss).astype(np.float32)


def hummed_version(rng: np.random.Generator) -> np.ndarray:
    y = np.zeros(int(8.5 * SR), np.float32)
    for n in twinkle_notes(0.5):
        f0 = 440 * 2 ** ((n.midi - 12 - 69) / 12)  # an octave lower, like a voice
        m = int(n.duration * SR)
        t = np.arange(m) / SR
        vib = 1 + 0.012 * np.sin(2 * np.pi * 5.5 * t)
        phase = 2 * np.pi * np.cumsum(f0 * vib) / SR
        tone = sum((0.6 ** k) * np.sin(k * phase) for k in range(1, 12))
        env = np.minimum(1, np.minimum(t / 0.05, (n.duration - t) / 0.08).clip(0))
        s = int(n.start * SR)
        y[s:s + m] += (tone * env).astype(np.float32)
    for fc, bw, gain in [(500, 120, 1.0), (1500, 200, 0.5), (2500, 300, 0.25)]:  # vowel-like resonances
        b, a = scipy.signal.iirpeak(fc, fc / bw, fs=SR)
        y = y + gain * scipy.signal.lfilter(b, a, y).astype(np.float32)
    return (y + rng.normal(0, 0.003, len(y))).astype(np.float32)


def claps(rng: np.random.Generator) -> np.ndarray:
    y = np.zeros(int(6 * SR), np.float32)
    for beat in [0, 0.5, 1.0, 1.75, 2.0, 2.5, 3.0, 3.25, 3.5, 4.0, 4.5, 5.0]:
        s = int(beat * SR)
        m = int(0.12 * SR)
        burst = rng.normal(0, 1, m) * np.exp(-np.arange(m) / (0.015 * SR))
        b, a = scipy.signal.butter(2, [800, 4000], btype="band", fs=SR)
        y[s:s + m] += scipy.signal.lfilter(b, a, burst).astype(np.float32)
    return y


def main():
    rng = np.random.default_rng(380)
    for name, y in [("twinkle_sine.wav", sine_version()), ("twinkle_rough.wav", rough_version(rng)),
                    ("hummed_melody.wav", hummed_version(rng)), ("claps.wav", claps(rng))]:
        y = audio.normalize_loudness(y, -20.0)
        audio.save_wav(OUT / name, y, SR)
        print(f"wrote {OUT / name} ({len(y) / SR:.1f} s)")


if __name__ == "__main__":
    main()
