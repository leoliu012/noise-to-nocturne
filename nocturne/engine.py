"""The audio-in, audio-out flow shared by the GUI and the agent.

    take or upload (or nothing) -> [optional melody route] -> model.generate -> piano + pictures + numbers

Studio holds the model (and optionally the baseline) and turns one Request into one Generation.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import audio, melody
from .model_api import PianoModel, ProgressFn, check_model
from .samples import SampleBank
from .standin import StandIn

ROUTES = ("direct", "melody")
PLAYBACK_RMS_DB = -18.0
SECTION_OVERLAP = 0.5   # seconds shared by neighbouring sections of a long take, crossfaded when they are joined


@dataclass
class Request:
    audio: Any = None              # file path, (sample_rate, array), or None for generation from scratch
    strength: float = 0.5          # share of the recording's power replaced by noise, 1 - alpha_bar(t0)
    seed: int | None = None        # None: a random seed, reported back so any result can be repeated
    route: str = "direct"          # "direct", or "melody": pYIN -> sine rendering first (for humming)
    which: str = "model"           # "model" or "baseline"
    sampler: str | None = None     # a key of model.samplers; None: the studio's default
    max_seconds: float | None = None  # longest take used; None: the studio's max_input_seconds; math.inf: no cap


@dataclass
class Generation:
    output_audio: np.ndarray
    sample_rate: int
    output_mel: np.ndarray | None = None
    input_audio: np.ndarray | None = None          # the take as loaded (mono, at the model's rate, cut)
    input_mel: np.ndarray | None = None            # picture of what the model was given
    conditioning_audio: np.ndarray | None = None   # differs from input_audio only on the melody route
    model_name: str = ""
    is_trained_model: bool = True
    strength: float = 1.0
    seed: int = 0
    route: str = "direct"
    seconds: float = 0.0
    input_cut_to: float | None = None              # seconds, when the take was longer than the model accepts
    faithfulness: float | None = None              # chroma similarity between take and output
    sampler: str | None = None                     # key of model.samplers, for models that have several
    info: dict = field(default_factory=dict)

    @property
    def from_scratch(self) -> bool:
        return bool(self.info.get("from_scratch", self.conditioning_audio is None))

    def metadata(self) -> dict:
        skip = {"output_audio", "output_mel", "input_audio", "input_mel", "conditioning_audio"}
        meta = {k: v for k, v in asdict(self).items() if k not in skip}
        meta["from_scratch"] = self.from_scratch
        meta["output_seconds"] = round(len(self.output_audio) / self.sample_rate, 2)
        meta["playback_loudness"] = f"normalised to {PLAYBACK_RMS_DB} dBFS RMS"
        return meta

    def save(self, folder: str | Path) -> dict[str, Path]:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        paths = {"output": audio.save_wav(folder / "output.wav", self.output_audio, self.sample_rate)}
        if self.input_audio is not None:
            paths["input"] = audio.save_wav(folder / "input.wav", self.input_audio, self.sample_rate)
        if self.route == "melody" and self.conditioning_audio is not None:
            paths["melody"] = audio.save_wav(folder / "melody_rendering.wav", self.conditioning_audio, self.sample_rate)
        paths["meta"] = folder / "meta.json"
        paths["meta"].write_text(json.dumps(self.metadata(), indent=2, default=_json_default), encoding="utf-8")
        return paths


def samplers_of(model: PianoModel) -> dict[str, str]:
    return dict(getattr(model, "samplers", None) or {})


def _json_default(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


class Studio:
    def __init__(self, model: PianoModel | None = None, baseline: PianoModel | None = None,
                 samples: str | Path | None = None, sessions_dir: str | Path | None = None,
                 max_input_seconds: float = 60.0, sampler: str | None = None):
        self.model: PianoModel = model if model is not None else StandIn()
        check_model(self.model)
        if sampler is not None and sampler not in samplers_of(self.model):
            offered = list(samplers_of(self.model))
            raise ValueError(f"{self.model.name} has no sampler {sampler!r}"
                             + (f"; choose one of {offered}" if offered else " (it offers no choice of sampler)"))
        self.sampler = sampler
        if baseline is not None:
            check_model(baseline)
        self.baseline = baseline
        self.bank = SampleBank(samples) if samples else None
        self.sessions_dir = Path(sessions_dir) if sessions_dir else None
        self.max_input_seconds = max_input_seconds

    # -- helpers ----------------------------------------------------------------------

    def pick(self, which: str) -> PianoModel:
        if which == "baseline":
            if self.baseline is None:
                raise ValueError("No baseline model loaded.")
            return self.baseline
        return self.model

    def sampler_choice(self, model: PianoModel, requested: str | None = None) -> str | None:
        """The sampler key to use: the requested one, else the studio's default, else the model's first."""
        options = samplers_of(model)
        if not options:
            return None
        if requested is not None:
            if requested not in options:
                raise ValueError(f"{model.name} has no sampler {requested!r}; choose one of {list(options)}")
            return requested
        return self.sampler if self.sampler in options else next(iter(options))

    def describe_strength(self, strength: float) -> dict:
        try:
            return dict(self.model.describe_strength(float(strength)) or {})
        except Exception:
            return {}

    def input_limit(self, model: PianoModel) -> float:
        """Longest take used. Takes longer than the model's own window are generated in sections."""
        return self.max_input_seconds

    def load_input(self, source, model: PianoModel | None = None,
                   limit: float | None = None) -> tuple[np.ndarray | None, float | None]:
        """Returns (audio at the model's rate or None if empty/silent, seconds it was cut to or None).

        limit: seconds kept; None: the studio's input_limit; math.inf: the whole take."""
        if source is None:
            return None, None
        model = model or self.model
        y = audio.load_audio(source, model.sample_rate)
        limit = self.input_limit(model) if limit is None else limit
        cut = None
        if math.isfinite(limit) and len(y) > limit * model.sample_rate:
            y, cut = y[: int(limit * model.sample_rate)], limit
        if len(y) < model.sample_rate * 0.2 or audio.rms_db(y) < -70:
            return None, None  # empty or silent: treat as "no recording"
        return y, cut

    def picture(self, y: np.ndarray, model: PianoModel) -> np.ndarray:
        try:
            mel = model.to_mel(y)
        except Exception:
            mel = None
        return mel if mel is not None else audio.display_mel(y, model.sample_rate)

    def melody_rendering(self, y: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        """Melody route: pYIN pitch tracking -> notes -> sine rendering."""
        notes = melody.track_notes(audio.normalize_loudness(y, -20.0), sr)
        rendering = melody.render_notes(notes, sr, len(y) / sr, timbre="sine")[: len(y)]
        return rendering, len(notes)

    # -- the flow -------------------------------------------------------------------

    def generate(self, request: Request, progress: ProgressFn | None = None) -> Generation:
        started = time.time()
        model = self.pick(request.which)
        sr = model.sample_rate
        seed = int(request.seed) if request.seed is not None else random.randint(0, 99999)
        info: dict[str, Any] = {}

        y_in, cut = self.load_input(request.audio, model, request.max_seconds)
        y_cond = y_in
        if y_in is not None and request.route == "melody":
            if progress:
                progress(0.01, "finding the melody", None)
            rendering, n_notes = self.melody_rendering(y_in, sr)
            info["melody_notes"] = n_notes
            if n_notes:
                y_cond = rendering
            else:
                info["note"] = "No pitched notes found, so the sound was used directly."
        if y_cond is not None and not model.supports_guided:
            info["note"] = f"{model.name} only generates from scratch; the recording was not used."
            y_cond = None

        strength = float(np.clip(request.strength, 0.0, 1.0)) if y_cond is not None else 1.0
        sampler = self.sampler_choice(model, request.sampler)
        extra = {"sampler": sampler} if sampler else {}
        window = model.max_input_seconds
        if y_cond is not None and window and len(y_cond) > window * sr:
            y_out, out_mel, out_info = self.generate_sections(model, y_cond, strength, seed, progress, extra)
        else:
            out = model.generate(y_cond, strength, seed, progress, **extra)
            y_out, out_mel, out_info = audio.to_mono_float(out.audio), out.mel, out.info
        info = {**info, **(out_info or {})}
        return self.assemble(model, y_in, y_cond, y_out, out_mel, info, strength=strength, seed=seed,
                             route=request.route, started=started, cut=cut, sampler=sampler, progress=progress)

    def assemble(self, model: PianoModel, y_in, y_cond, y_out: np.ndarray, out_mel, info: dict, *,
                 strength: float, seed: int, route: str, started: float, cut: float | None,
                 sampler: str | None, progress: ProgressFn | None = None) -> Generation:
        """The Generation for a finished output: playback level, pictures, note match."""
        sr = model.sample_rate
        if y_out.size == 0 or not np.all(np.isfinite(y_out)):
            raise RuntimeError(f"{model.name} returned empty or non-finite audio")
        if y_cond is None:
            info.setdefault("from_scratch", True)
        faith = None
        if y_in is not None and y_cond is not None and not info.get("from_scratch", False):
            faith = audio.chroma_similarity(audio.normalize_loudness(y_in, -20.0), y_out, sr)
        if progress:
            progress(1.0, "done", None)
        return Generation(
            output_audio=audio.normalize_loudness(y_out, PLAYBACK_RMS_DB), sample_rate=sr,
            output_mel=out_mel if out_mel is not None else self.picture(y_out, model),
            input_audio=y_in, input_mel=self.picture(y_cond, model) if y_cond is not None else None,
            conditioning_audio=y_cond, model_name=model.name,
            is_trained_model=bool(getattr(model, "is_trained_model", True)),
            strength=strength, seed=seed, route=route, seconds=round(time.time() - started, 2),
            input_cut_to=cut, faithfulness=faith, sampler=sampler, info=info)

    # -- long takes: overlapping sections of the model's window ------------------------

    @staticmethod
    def section_starts(n: int, length: int, overlap: int) -> list[int]:
        """Starts of the sections that cover n samples: one every length - overlap samples, as far as they fit,
        then one that ends exactly at n. A section's start never depends on how long the take turns out to be,
        so sections can be made while the take is still being recorded (see device.py)."""
        if n <= length:
            return [0]
        starts = list(range(0, n - length + 1, length - overlap))
        if starts[-1] + length < n:
            starts.append(n - length)
        return starts

    def section(self, model: PianoModel, chunk: np.ndarray, strength: float, seed: int,
                progress: ProgressFn | None, extra: dict) -> tuple[np.ndarray, dict]:
        """One section: the model's output for one window, at the chunk's own level in the take.

        The model levels each input on its own, so the output is scaled back to the chunk's level, which keeps
        the take's quiet and loud passages (at most 30x gain)."""
        out = model.generate(chunk, strength, seed, progress, **extra)
        seg = audio.to_mono_float(out.audio)[: len(chunk)]
        seg = np.pad(seg, (0, len(chunk) - len(seg)))
        seg_rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) + 1e-12
        chunk_rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2))) + 1e-12
        return (seg * min(chunk_rms / seg_rms, 30.0)).astype(np.float32), dict(out.info or {})

    @staticmethod
    def join_sections(n: int, length: int, starts: list[int], segs: list[np.ndarray]) -> np.ndarray:
        """Overlap-add the sections, fading each one in and out over the part it shares with its neighbours."""
        total, weight = np.zeros(n), np.zeros(n)
        for i, (start, seg) in enumerate(zip(starts, segs)):
            ramp = np.ones(len(seg))
            if i > 0:
                shared = starts[i - 1] + length - start
                ramp[:shared] = np.linspace(0.0, 1.0, shared + 2)[1:-1]
            if i < len(starts) - 1:
                shared = start + length - starts[i + 1]
                ramp[len(seg) - shared :] = np.minimum(ramp[len(seg) - shared :], np.linspace(1.0, 0.0, shared + 2)[1:-1])
            total[start : start + len(seg)] += seg * ramp
            weight[start : start + len(seg)] += ramp
        return (total / np.maximum(weight, 1e-6)).astype(np.float32)

    def sections_info(self, model: PianoModel, first: dict, starts: list[int]) -> dict:
        sr, length = model.sample_rate, int(model.max_input_seconds * model.sample_rate)
        info = dict(first)
        overlaps = [starts[i] + length - starts[i + 1] for i in range(len(starts) - 1)]
        info.update(sections=len(starts), section_seconds=round(length / sr, 2),
                    section_overlap_seconds=round(min(overlaps) / sr, 2) if overlaps else 0.0)
        if "network_evaluations" in info:
            info["network_evaluations"] = int(info["network_evaluations"]) * len(starts)
        return info

    def generate_sections(self, model: PianoModel, y: np.ndarray, strength: float, seed: int,
                          progress: ProgressFn | None, extra: dict) -> tuple[np.ndarray, None, dict]:
        """A take longer than the model's window, made as overlapping sections joined with crossfades.
        Section i uses seed + i. The whole result is levelled for playback afterwards."""
        sr = model.sample_rate
        length, overlap = int(model.max_input_seconds * sr), int(SECTION_OVERLAP * sr)
        starts = self.section_starts(len(y), length, overlap)
        n, segs, first = len(starts), [], {}
        for i, start in enumerate(starts):
            def part(fraction, message="", preview=None, i=i):
                if progress:
                    words = f"section {i + 1} of {n}" + (f": {message}" if message else "")
                    progress((i + min(max(float(fraction), 0.0), 1.0)) / n, words, preview)

            seg, info = self.section(model, y[start : start + length], strength, seed + i, part, extra)
            segs.append(seg)
            first = first or info
        return self.join_sections(len(y), length, starts, segs), None, self.sections_info(model, first, starts)

    def log(self, gen: Generation, tag: str = "") -> Path | None:
        """Save under sessions_dir/<time>-<tag>/ ; the takes can later join the experiment's input set."""
        if self.sessions_dir is None:
            return None
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        folder = self.sessions_dir / (stamp + (f"-{tag}" if tag else ""))
        gen.save(folder)
        return folder
