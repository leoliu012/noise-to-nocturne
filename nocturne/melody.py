"""Melodies: pitch tracking and a simple synthesizer (proposal Section 7, "Input types").

Three uses:
  * the "melody first" route for hummed or whistled input: pYIN pitch tracking
    (Mauch & Dixon, 2014) -> notes -> a clean synthesized rendering, which then
    goes into guided generation like any other recording;
  * "synthesized renderings" of melodies (sine or a piano-like tone), the second
    kind of rough input in the proposal; examples/make_examples.py uses this;
  * the stand-in backend, which lets the GUI and agent run before a diffusion
    checkpoint exists. Its output is a synthesized rendering, not model output.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
import scipy.signal


@dataclass
class Note:
    start: float     # seconds
    duration: float  # seconds
    midi: int
    velocity: float = 0.8  # 0..1


# ---------------------------------------------------------------------------
# Pitch tracking
# ---------------------------------------------------------------------------

def track_notes(y: np.ndarray, sr: int, fmin: float = 65.0, fmax: float = 2093.0,
                hop_length: int = 256, min_note_s: float = 0.07) -> list[Note]:
    """Monophonic transcription with pYIN: voiced frames -> rounded MIDI pitches -> notes."""
    if len(y) < sr // 4:
        return []
    f0, voiced, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048, hop_length=hop_length)
    midi = np.where(voiced & np.isfinite(f0), librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0)), np.nan)
    # Smooth out single-frame octave jumps and vibrato before rounding.
    filled = np.where(np.isnan(midi), 0.0, midi)
    smoothed = scipy.signal.medfilt(filled, kernel_size=5)
    pitch = np.where(np.isnan(midi), -1, np.round(smoothed)).astype(int)

    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0]
    rms = rms[: len(pitch)] if len(rms) >= len(pitch) else np.pad(rms, (0, len(pitch) - len(rms)))
    loudest = float(rms.max()) + 1e-9

    # Repeated notes of the same pitch (the first two notes of "Twinkle") are split where the
    # loudness dips and a new attack follows. Plain onset detection fires on vibrato in humming.
    short = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop_length)[0]  # 46 ms: sees short gaps
    onsets = set()
    for k in range(2, len(short) - 2):
        if short[k] <= short[k - 2:k + 3].min() and short[k + 1:k + 12].max(initial=0.0) > short[k] / 0.6:
            onsets.add(k + 1)
    near_onset = set(f + d for f in onsets for d in (-1, 0, 1))

    frame_s = hop_length / sr
    notes: list[Note] = []
    i = 0
    while i < len(pitch):
        if pitch[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < len(pitch) and pitch[j + 1] == pitch[i] and not (
                (j + 1) in onsets and (j + 1 - i) * frame_s >= min_note_s):
            j += 1
        dur = (j - i + 1) * frame_s
        loud_enough = rms[i:j + 1].mean() > 0.15 * loudest   # skip hum and echo tails 16 dB down
        if dur >= min_note_s and loud_enough:
            vel = float(np.clip(0.35 + 0.65 * np.sqrt(rms[i:j + 1].mean() / loudest), 0.2, 1.0))
            notes.append(Note(i * frame_s, dur, int(pitch[i]), vel))
        i = j + 1
    starts_with_onset = {k for k, n in enumerate(notes) if round(n.start / frame_s) in near_onset}
    return _merge_repeats(notes, gap_s=2 * frame_s, keep_apart=starts_with_onset)


def _merge_repeats(notes: list[Note], gap_s: float, keep_apart: set[int] = frozenset()) -> list[Note]:
    """Join a note with the next one when they have the same pitch, almost touch, and no onset separates them."""
    merged: list[Note] = []
    for k, n in enumerate(notes):
        if merged and k not in keep_apart and merged[-1].midi == n.midi and \
                n.start - (merged[-1].start + merged[-1].duration) <= gap_s:
            last = merged[-1]
            last.duration = n.start + n.duration - last.start
        else:
            merged.append(Note(n.start, n.duration, n.midi, n.velocity))
    return merged


# ---------------------------------------------------------------------------
# Synthesizer
# ---------------------------------------------------------------------------

def _piano_tone(freq: float, dur: float, sr: int, velocity: float, rng: np.random.Generator) -> np.ndarray:
    """Additive tone with slightly stretched partials and partial-dependent decay (piano-like, not a piano)."""
    release = 0.25
    n = int((dur + release) * sr)
    t = np.arange(n) / sr
    out = np.zeros(n)
    B = 4e-4                                   # inharmonicity of a stiff string
    pitch_factor = (freq / 261.6) ** 0.45      # higher notes die away faster
    for k in range(1, 13):
        fk = k * freq * np.sqrt(1 + B * k * k)
        if fk > 0.45 * sr:
            break
        amp = (velocity ** (1 + 0.15 * k)) / k ** 1.25
        decay = (0.9 + 0.55 * k) * pitch_factor
        out += amp * np.exp(-decay * t) * np.sin(2 * np.pi * fk * t + rng.uniform(0, 2 * np.pi))
    attack = np.minimum(1.0, t / 0.004)
    off = np.where(t < dur, 1.0, np.exp(-(t - dur) / 0.06))
    hammer = np.exp(-t / 0.004) * rng.normal(0, 0.04 * velocity, n)
    return (out * attack * off + hammer).astype(np.float32)


def _sine_tone(freq: float, dur: float, sr: int, velocity: float, rng: np.random.Generator) -> np.ndarray:
    n = int((dur + 0.03) * sr)
    t = np.arange(n) / sr
    env = np.minimum(1.0, np.minimum(t / 0.01, np.maximum(dur + 0.03 - t, 0) / 0.03))
    return (0.5 * velocity * env * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def render_notes(notes: list[Note], sr: int, total_seconds: float | None = None, timbre: str = "piano",
                 seed: int = 0) -> np.ndarray:
    """Render notes to a waveform. timbre: "piano" (additive, piano-like) or "sine"."""
    rng = np.random.default_rng(seed)
    tone = _piano_tone if timbre == "piano" else _sine_tone
    end = max([n.start + n.duration for n in notes], default=0.0) + 0.4
    total = total_seconds if total_seconds is not None else end
    y = np.zeros(int(total * sr) + 1, dtype=np.float32)
    for n in notes:
        s = int(n.start * sr)
        if s >= len(y):
            continue
        wave = tone(float(librosa.midi_to_hz(n.midi)), n.duration, sr, n.velocity, rng)
        e = min(len(y), s + len(wave))
        y[s:e] += wave[: e - s]
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    return (y / peak * 0.8).astype(np.float32) if peak > 0 else y


# ---------------------------------------------------------------------------
# Random phrases (stand-in for generation from scratch)
# ---------------------------------------------------------------------------

MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]


def _scale_pitches(root: int, mode: list[int], lo: int, hi: int) -> list[int]:
    return [p for p in range(lo, hi + 1) if (p - root) % 12 in mode]


def random_phrase(seed: int, seconds: float) -> list[Note]:
    """A short random piece: broken-chord left hand and a stepwise right-hand melody."""
    rng = np.random.default_rng(seed)
    root = int(rng.integers(0, 12))
    minor = bool(rng.random() < 0.4)
    mode = MINOR if minor else MAJOR
    degrees = [[0, 5, 3, 4], [0, 3, 4, 0], [5, 3, 0, 4], [0, 4, 5, 3]][int(rng.integers(0, 4))]
    tempo = float(rng.uniform(70, 110))
    beat = 60.0 / tempo
    bar = 4 * beat
    notes: list[Note] = []
    melody_pool = _scale_pitches(root, mode, 64, 84)
    current = melody_pool[len(melody_pool) // 2]
    t_bar, k = 0.0, 0
    while t_bar < seconds - 0.5:
        degree = degrees[k % len(degrees)]
        chord_root = 48 + root + mode[degree] - (12 if root + mode[degree] > 7 else 0)
        third = mode[(degree + 2) % 7] - mode[degree]
        fifth = mode[(degree + 4) % 7] - mode[degree]
        chord = [chord_root, chord_root + (third % 12), chord_root + (fifth % 12), chord_root + 12]
        for i in range(8):  # eighth-note arpeggio
            notes.append(Note(t_bar + i * beat / 2, beat * 0.9, chord[[0, 2, 1, 2, 3, 2, 1, 2][i]], 0.45))
        t = t_bar
        while t < t_bar + bar - 1e-6:
            dur = beat * float(rng.choice([0.5, 1.0, 1.0, 1.5, 2.0]))
            dur = min(dur, t_bar + bar - t)
            step = int(rng.choice([-2, -1, -1, 0, 1, 1, 2, 3, -3]))
            idx = int(np.clip(melody_pool.index(current) + step, 0, len(melody_pool) - 1))
            current = melody_pool[idx]
            if rng.random() < 0.88:
                notes.append(Note(t, dur * 0.95, current, float(rng.uniform(0.6, 0.85))))
            t += dur
        t_bar += bar
        k += 1
    return [n for n in notes if n.start < seconds]


def vary_notes(notes: list[Note], amount: float, seed: int) -> list[Note]:
    """Replace a share `amount` of the pitches with nearby notes of the melody's own key."""
    if not notes:
        return []
    rng = np.random.default_rng(seed)
    pcs = np.bincount([n.midi % 12 for n in notes], minlength=12)
    best_root, best_score = 0, -1.0
    for root in range(12):
        score = sum(pcs[(root + d) % 12] for d in MAJOR)
        if score > best_score:
            best_root, best_score = root, score
    pool = _scale_pitches(best_root, MAJOR, 36, 96)
    out = []
    for n in notes:
        midi = n.midi
        if rng.random() < amount:
            near = [p for p in pool if 0 < abs(p - n.midi) <= 4]
            if near:
                midi = int(rng.choice(near))
        out.append(Note(n.start, n.duration, midi, n.velocity))
    return out
