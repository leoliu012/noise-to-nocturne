"""The device view: the whole window becomes one instrument that listens, composes and plays.

It is the hands-free agent (agent.py) with a face. The browser records, so it works wherever the page is
open; it notices when you stop playing and sends the take here. Python runs the same Studio.generate
as the Studio view, behind the same lock, and sends the answer back as a WAV. The browser plays it on the
computer's default audio output, which is what lets the panel pause and seek.

The last HISTORY pieces stay on the device ("Recent"), and are read back from sessions/ when the app
starts, so they survive a restart.

Each kept piece also keeps the take it was made from, so REGENERATE can run the same recording again
with the slider's current setting (device_start with "again": the piece's id).

The page talks to DeviceBackend through Gradio server functions: device_start, device_poll (about four
times a second while the model works), device_stop, device_history and device_audio.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import random
import threading
import time
import uuid
import wave

import gradio as gr
import numpy as np
from PIL import Image

from . import audio
from .engine import SECTION_OVERLAP, Generation, Request, Studio, samplers_of
from .model_api import Cancelled
from .viz import mel_image

DEFAULT_STRENGTH = 0.5   # the Change slider: share of the take replaced by noise, 1 - alpha_bar(t0)
DEVICE_MAX_SECONDS = 30.0  # a LISTEN take stops here unless NO LIMIT is on; longer than the model's window
                           # (11.9 s), it is made in overlapping sections (Studio.generate_sections)
STREAM_IDLE = 60.0         # a take still being recorded is dropped after this long without new audio
BUILD = f"{int(time.time())}-{os.getpid()}"   # changes on every server start: a page from before reloads
STALE = "The app was updated while this page was open. Reload the page (Cmd+R or Ctrl+R) and play again."
STREAM_MARGIN = 0.25       # seconds recorded past a section's end before it is composed (resampling edge)
HISTORY = 10             # pieces kept on the device
# What a slider value does, in words (upper bound, sentence). The Studio uses the same sentences.
CHANGE_WORDS = [
    (0.15, "Barely changes it. Wrong notes and background noise stay in."),
    (0.35, "Keeps your notes and rhythm and cleans up the sound."),
    (0.60, "Keeps the outline of your tune; the model fills in the rest."),
    (0.85, "Loosely follows your recording."),
    (0.999, "Only a hint of your recording is left."),
]
SCRATCH_WORDS = "Ignores your recording and makes something new from scratch."
QUIET = "I didn't catch anything. Try again a little louder or closer."
GONE = "That recording is no longer on the device."

# SOMETHING NEW with the Clipped sampler often comes out nearly silent: an empty spectrogram or a few scattered
# notes (21 of 64 measured runs, 33%; nearly silent = less than 8% of the final spectrogram above -60 dB, with
# the pieces near that line checked by eye). How full the model's preview is predicts how full the result will be (correlation
# 0.998 at 17% of the run), so the device checks the first preview after 15% of the run and, when it looks
# empty, starts again with a new seed, at most RETRIES times; the last try always runs to the end. On those 64
# runs the check caught all 21 and stopped none of the other 43 (previews of empty results reached 0.075, of
# the others 0.089 and up). It costs about 7% of one run on average, and about 3.5% of pieces stay nearly silent
# after two retries. Original gives silence or noise from scratch every time, so it is not retried; the Studio
# never retries, so experiments see every result.
RETRY_SAMPLERS = ("x0_clipped",)
RETRIES = 2
EMPTY_CHECK_AT = 0.15     # the first preview after this share of the run is checked
LOUD = -0.5               # -60 dB on the model's mel scale (-1 = -80 dB, 1 = 0 dB)
EMPTY_BELOW = 0.08        # a preview with less than this share of pixels louder than LOUD counts as empty


def looks_empty(mel) -> bool:
    """True for a preview that is nearly silent: hardly any of it louder than -60 dB."""
    x = np.asarray(mel, dtype=np.float32)
    return x.size > 0 and float((x > LOUD).mean()) < EMPTY_BELOW


class _Empty(Exception):
    """Raised from the progress callback to stop a run whose preview looks empty."""


def picture_url(mel, quality: int = 86) -> str | None:
    """Spectrogram as a small JPEG data URL for the device's screen."""
    rgb = mel_image(mel, height_scale=1)
    if rgb is None:
        return None
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def wav_url(y: np.ndarray, sr: int) -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(audio.to_int16(y).tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()


class _Job:
    def __init__(self):
        self.id = uuid.uuid4().hex[:12]
        self.cancel = threading.Event()
        self.state = "waiting"        # waiting (for the model), working, done, stopped, error
        self.fraction = 0.0
        self.message = ""             # the model's latest progress words, e.g. "section 2 of 3: ..."
        self.preview = None           # latest preview mel from the model
        self.preview_n = 0
        self.attempt = 1              # 2 and 3: SOMETHING NEW started again after a nearly silent start
        self.tries = 1                # the most attempts this job may make
        self.result: dict | None = None
        self.error: str | None = None
        self.created = time.time()


class _Stream:
    """A take that is still being recorded. Each section of the model's window is composed as soon as it has
    been recorded, so only the last one is left when the player presses STOP (Studio.section_starts)."""

    def __init__(self, rate: int, strength: float, sampler: str | None, no_limit: bool):
        self.id = uuid.uuid4().hex[:12]
        self.rate, self.strength, self.sampler, self.no_limit = rate, strength, sampler, no_limit
        self.seed = random.randint(0, 99999)
        self.raw: list[np.ndarray] = []           # the take so far, at the browser's rate
        self.n_raw = 0
        self.done: dict[int, tuple[np.ndarray, dict]] = {}   # section start (model samples) -> (output, info)
        self.mutex = threading.Lock()
        self.wake = threading.Event()             # new audio arrived
        self.final = threading.Event()            # STOP: make no new sections in the background
        self.cancel = threading.Event()           # the take was dropped, or a new one began
        self.touched = time.time()
        self.thread: threading.Thread | None = None

    def take(self) -> np.ndarray:
        with self.mutex:
            return np.concatenate(self.raw) if self.raw else np.zeros(0, np.float32)


class DeviceBackend:
    def __init__(self, studio: Studio, lock: threading.Lock | None = None, history_size: int = HISTORY,
                 check_build: bool = False):
        self.studio = studio
        self.check_build = check_build      # the app sets it: a page from an earlier server start must reload
        self.lock = lock or threading.Lock()
        self.streams: dict[str, _Stream] = {}
        self.jobs: dict[str, _Job] = {}
        self.history_size = history_size
        self.history: list[dict] = []          # newest first: {"public": {...}, "audio": y, "sr": sr, "take": y or None}
        self._history_lock = threading.Lock()
        self._load_saved()

    def config(self) -> dict:
        model = self.studio.model
        t0 = [self.studio.describe_strength(i / 100).get("t0") for i in range(101)]
        return {
            "model": model.name,
            "trained": bool(getattr(model, "is_trained_model", True)),
            "guided": bool(getattr(model, "supports_guided", True)),
            "max_seconds": DEVICE_MAX_SECONDS,   # longer takes are made in sections of the model's window
            "window_seconds": getattr(model, "max_input_seconds", None),
            "strength": DEFAULT_STRENGTH,
            "t0": [None if v is None else int(v) for v in t0] if any(v is not None for v in t0) else [],
            "T": self.studio.describe_strength(1.0).get("T"),
            "change_words": [list(w) for w in CHANGE_WORDS],
            "scratch_words": SCRATCH_WORDS,
            "samplers": [[k, v] for k, v in samplers_of(model).items()],
            "sampler": self.studio.sampler_choice(model),
            "sampler_help": getattr(model, "sampler_help", "") or "",
            "history_size": self.history_size,
            "build": BUILD,
        }

    # -- server functions ---------------------------------------------------------------

    @staticmethod
    def _decode(data) -> tuple[int, np.ndarray]:
        """The page's 16-bit PCM (base64) and its rate; ValueError if it cannot be read."""
        rate = int(data.get("rate") or 0)
        if not 8000 <= rate <= 192000:
            raise ValueError(rate)
        raw = base64.b64decode(data.get("pcm") or "")
        return rate, np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0

    def _stale(self, data) -> bool:
        return self.check_build and data.get("build") != BUILD

    def start(self, data) -> dict:
        data = data if isinstance(data, dict) else {}
        if self._stale(data):                # older pages send no build, so they show STALE and stop
            return {"error": "stale", "message": STALE}
        model = self.studio.model
        take, stream = None, None
        if data.get("stream"):                                   # STOP on a take composed while recording
            stream = self.streams.pop(str(data["stream"]), None)
            if stream is None:
                return {"error": "stream_gone"}                  # the page sends the whole take instead
            try:
                rate, rest = self._decode(data)
                if rate != stream.rate:
                    raise ValueError(rate)
            except Exception:
                stream.cancel.set()
                return {"error": "bad_audio", "message": "The recording could not be read."}
            self._append(stream, rest)
            y = stream.take()[: max(0, int(data.get("total") or stream.n_raw))]
        if data.get("pcm") and stream is None:
            try:
                rate, y = self._decode(data)
            except Exception:
                return {"error": "bad_audio", "message": "The recording could not be read."}
        if stream is not None or data.get("pcm"):
            no_limit = bool(data.get("no_limit"))
            if not no_limit:
                y = y[: int(rate * (DEVICE_MAX_SECONDS + 1))]
            y_in, _ = self.studio.load_input((rate, y), limit=math.inf if no_limit else DEVICE_MAX_SECONDS)
            if y_in is None:
                if stream is not None:
                    stream.cancel.set()
                return {"error": "quiet", "message": QUIET}
            take = (model.sample_rate, y_in)
        elif data.get("again"):                                  # REGENERATE: the take of a kept piece
            entry = self._find({"id": data["again"]})
            if entry is None or entry["take"] is None:
                return {"error": "gone", "message": GONE}
            take = (model.sample_rate, entry["take"])
        try:
            strength = float(np.clip(float(data.get("strength", DEFAULT_STRENGTH)), 0.0, 1.0)) if take else 1.0
        except (TypeError, ValueError):
            strength = DEFAULT_STRENGTH
        job = _Job()
        self._remember(job)
        sampler = data.get("sampler")
        sampler = sampler if sampler in samplers_of(model) else None      # unknown key: the default
        window = getattr(model, "max_input_seconds", None)
        if (stream is not None and window and strength < 1 and strength == stream.strength
                and sampler == stream.sampler and len(take[1]) > window * model.sample_rate):
            job.state = "working"   # the model may be busy, but with this take's own section, not the Studio
            threading.Thread(target=self._finish_stream, args=(job, stream, take[1]), daemon=True).start()
            picture = picture_url(self.studio.picture(take[1], model))
            return {"job": job.id, "picture": picture, "waiting": False}
        else:                       # a short take, or the slider moved while recording: made from the start
            if stream is not None:
                stream.cancel.set()
            request = Request(audio=take, strength=strength, seed=None, route="direct", which="model",
                              sampler=sampler, max_seconds=math.inf)     # the take was already cut above
            threading.Thread(target=self._run, args=(job, request), daemon=True).start()
        picture = picture_url(self.studio.picture(take[1], model)) if take else None
        return {"job": job.id, "picture": picture, "waiting": self.lock.locked()}

    def stream_open(self, data) -> dict:
        """LISTEN began: compose each section as soon as it is recorded. A new take drops any other."""
        data = data if isinstance(data, dict) else {}
        if self._stale(data):
            return {"error": "stale", "message": STALE}
        model = self.studio.model
        try:
            rate = int(data.get("rate") or 0)
            strength = float(np.clip(float(data.get("strength", DEFAULT_STRENGTH)), 0.0, 1.0))
            if not 8000 <= rate <= 192000:
                raise ValueError(rate)
        except (TypeError, ValueError):
            return {"error": "bad_audio"}
        if strength >= 1 or not getattr(model, "max_input_seconds", None) or not model.supports_guided:
            return {"stream": None}                              # nothing to compose ahead
        for old in list(self.streams.values()):
            old.cancel.set()
            old.wake.set()
        self.streams.clear()
        sampler = data.get("sampler")
        stream = _Stream(rate, strength, sampler if sampler in samplers_of(model) else None,
                         bool(data.get("no_limit")))
        self.streams[stream.id] = stream
        stream.thread = threading.Thread(target=self._stream_worker, args=(stream,), daemon=True)
        stream.thread.start()
        return {"stream": stream.id}

    def stream_push(self, data) -> dict:
        data = data if isinstance(data, dict) else {}
        stream = self.streams.get(str(data.get("stream")))
        if stream is None:
            return {"ok": False}
        try:
            rate, y = self._decode(data)
            if rate != stream.rate:
                raise ValueError(rate)
        except Exception:
            return {"ok": False}
        self._append(stream, y)
        return {"ok": True, "ready": len(stream.done)}

    def stream_cancel(self, data) -> dict:
        stream = self.streams.pop(str(data.get("stream")), None) if isinstance(data, dict) else None
        if stream is not None:
            stream.cancel.set()
            stream.wake.set()
        return {"ok": True}

    def _append(self, stream: _Stream, y: np.ndarray):
        with stream.mutex:
            if not stream.no_limit:                              # past the cap nothing more is kept
                y = y[: max(0, int(stream.rate * (DEVICE_MAX_SECONDS + 1)) - stream.n_raw)]
            if len(y):
                stream.raw.append(y.astype(np.float32))
                stream.n_raw += len(y)
            stream.touched = time.time()
        stream.wake.set()

    def _grid(self) -> tuple[int, int, int]:
        model = self.studio.model
        sr = model.sample_rate
        length = int(model.max_input_seconds * sr)
        return sr, length, length - int(SECTION_OVERLAP * sr)

    def _stream_worker(self, stream: _Stream):
        """While the take is recorded: compose section k as soon as k * step + window seconds are in."""
        model = self.studio.model
        sr, length, step = self._grid()
        extra = {"sampler": stream.sampler} if stream.sampler else {}

        def check(fraction=0.0, message="", preview=None):
            if stream.cancel.is_set():
                raise Cancelled()

        k = 0
        while not (stream.cancel.is_set() or stream.final.is_set()):
            stream.wake.wait(0.5)
            stream.wake.clear()
            if time.time() - stream.touched > STREAM_IDLE:       # the page went away
                stream.cancel.set()
                self.streams.pop(stream.id, None)
                break
            if stream.n_raw * sr / stream.rate < k * step + length + STREAM_MARGIN * sr:
                continue
            y = audio.load_audio((stream.rate, stream.take()), sr)
            start = k * step
            try:
                with self.lock:
                    if stream.cancel.is_set():
                        break
                    seg, info = self.studio.section(model, y[start : start + length], stream.strength,
                                                    stream.seed + k, check, extra)
            except Cancelled:
                break
            except Exception:                                    # made again after STOP
                break
            stream.done[start] = (seg, info)
            k += 1

    def _finish_stream(self, job: _Job, stream: _Stream, y_in: np.ndarray):
        """STOP: wait for the section being made, make the rest, and join them all."""
        model = self.studio.model
        sr, length, step = self._grid()
        extra = {"sampler": stream.sampler} if stream.sampler else {}
        started = time.time()
        stream.final.set()
        stream.wake.set()
        try:
            starts = self.studio.section_starts(len(y_in), length, length - step)
            n = len(starts)
            if stream.thread is not None and stream.thread.is_alive():
                made = sum(1 for s in starts if s in stream.done)
                job.fraction = made / n
                job.message = f"finishing section {made + 1} of {n}, begun while recording"
                stream.thread.join()
            ready = sum(1 for s in starts if s in stream.done)
            todo = [(i, s) for i, s in enumerate(starts) if s not in stream.done]
            job.fraction, job.message = ready / n, f"{ready} of {n} sections made while recording"
            with self.lock:
                job.state = "working"
                for k, (i, start) in enumerate(todo):
                    def part(fraction, message="", preview=None, k=k, i=i):
                        if job.cancel.is_set():
                            raise Cancelled()
                        job.fraction = max(job.fraction, (ready + k + min(max(float(fraction), 0), 1)) / n)
                        job.message = f"section {i + 1} of {n}" + (f": {message}" if message else "")
                        if preview is not None:
                            job.preview, job.preview_n = preview, job.preview_n + 1

                    stream.done[start] = self.studio.section(model, y_in[start : start + length], stream.strength,
                                                             stream.seed + i, part, extra)
            y_out = self.studio.join_sections(len(y_in), length, starts, [stream.done[s][0] for s in starts])
            info = self.studio.sections_info(model, stream.done[starts[0]][1], starts)
            info["sections_ready_at_stop"] = ready
            gen = self.studio.assemble(model, y_in, y_in, y_out, None, info, strength=stream.strength,
                                       seed=stream.seed, route="direct", started=started, cut=None,
                                       sampler=self.studio.sampler_choice(model, stream.sampler))
            self._deliver(job, gen)
        except Cancelled:
            job.state = "stopped"
        except Exception as exc:  # shown on the device
            job.error = str(exc) or type(exc).__name__
            job.state = "error"

    def poll(self, data) -> dict:
        data = data if isinstance(data, dict) else {}
        job_id = str(data.get("job"))
        job = self.jobs.get(job_id)
        if job is None:
            return {"job": job_id, "state": "error", "error": "That request is gone. Please try again."}
        out = {"job": job.id, "state": job.state, "fraction": round(job.fraction, 3), "attempt": job.attempt,
               "tries": job.tries, "message": job.message}
        try:
            seen = int(data.get("seen") or 0)
        except (TypeError, ValueError):
            seen = 0
        if job.state in ("waiting", "working") and job.preview is not None and job.preview_n > seen:
            out["preview"], out["preview_n"] = picture_url(job.preview), job.preview_n
        if job.state == "done":
            out["result"] = job.result
        elif job.state == "error":
            out["error"] = job.error
        return out

    def stop(self, data) -> dict:
        job = self.jobs.get(str(data.get("job"))) if isinstance(data, dict) else None
        if job is not None:
            job.cancel.set()
        return {"ok": True}

    def recent(self, data=None) -> list[dict]:
        with self._history_lock:
            return [e["public"] for e in self.history]

    def audio_of(self, data) -> dict:
        """A kept piece as a WAV data URL, for playing in the browser."""
        entry = self._find(data)
        return {"audio": wav_url(entry["audio"], entry["sr"]) if entry else None}

    # -- history ------------------------------------------------------------------------------

    def _find(self, data) -> dict | None:
        piece_id = str(data.get("id")) if isinstance(data, dict) else ""
        with self._history_lock:
            return next((e for e in self.history if e["public"]["id"] == piece_id), None)

    def _keep(self, y: np.ndarray, sr: int, mel, *, seed, seconds, match, scratch, strength, t0, sampler,
              note, when, take=None, tries=1) -> dict:
        if t0 is None and not scratch and strength is not None:
            t0 = self.studio.describe_strength(strength).get("t0")
        public = {
            "id": uuid.uuid4().hex[:12],
            "picture": picture_url(mel),
            "seed": seed,
            "seconds": None if seconds is None else round(float(seconds), 1),
            "duration": round(len(y) / sr, 2),
            "match": None if match is None else round(float(match), 2),
            "scratch": bool(scratch),
            "strength": None if scratch or strength is None else round(float(strength), 2),
            "t0": None if scratch or t0 is None else int(t0),
            "sampler": sampler,
            "note": note,
            "when": when,
            "take": take is not None,          # REGENERATE can make it again
            "tries": tries,
        }
        with self._history_lock:
            self.history.insert(0, {"public": public, "audio": y, "sr": int(sr), "take": take})
            del self.history[self.history_size:]
        return public

    def _keep_generation(self, gen: Generation) -> dict:
        seconds = gen.info.get("device_seconds", gen.seconds)        # what people waited, retries included
        return self._keep(gen.output_audio, gen.sample_rate, gen.output_mel, seed=gen.seed, seconds=seconds,
                          match=gen.faithfulness, scratch=gen.from_scratch, strength=gen.strength,
                          t0=gen.info.get("t0"), sampler=gen.info.get("sampler") or gen.sampler,
                          note=gen.info.get("note"), when=time.time(), take=gen.input_audio,
                          tries=int(gen.info.get("device_tries", 1)))

    def _load_saved(self):
        """Read the newest device results back from sessions/ (Studio.log saved them there)."""
        folder = self.studio.sessions_dir
        if folder is None or not folder.is_dir():
            return
        saved = sorted((p for p in folder.iterdir() if p.is_dir() and p.name.endswith("-device")
                        and (p / "output.wav").exists()), key=lambda p: p.name, reverse=True)
        model = self.studio.model
        found = []
        for path in saved:                                          # newest first
            if len(found) >= self.history_size:
                break
            try:
                meta = json.loads((path / "meta.json").read_text(encoding="utf-8")) if (path / "meta.json").exists() else {}
                y = audio.load_audio(path / "output.wav", model.sample_rate)
                take = audio.load_audio(path / "input.wav", model.sample_rate) if (path / "input.wav").exists() else None
                found.append((path, meta, y, self.studio.picture(y, model), take))
            except Exception as exc:  # a damaged folder should not stop the app
                print(f"[device] skipped {path.name}: {exc}")
        for path, meta, y, mel, take in reversed(found):                  # oldest first, so the newest ends up first
            info = meta.get("info") or {}
            self._keep(y, model.sample_rate, mel, seed=meta.get("seed"), seconds=meta.get("seconds"),
                       match=meta.get("faithfulness"), scratch=meta.get("from_scratch", True),
                       strength=meta.get("strength"), t0=info.get("t0"),
                       sampler=info.get("sampler") or meta.get("sampler"), note=info.get("note"),
                       when=(path / "output.wav").stat().st_mtime, take=take,
                       tries=int(info.get("device_tries", 1)))

    # -- the work -------------------------------------------------------------------------

    def _remember(self, job: _Job):
        self.jobs[job.id] = job
        for old in sorted(self.jobs.values(), key=lambda j: j.created)[:-8]:
            self.jobs.pop(old.id, None)

    def _retries_empty(self, request: Request) -> bool:
        scratch = request.audio is None or request.strength >= 1
        return scratch and self.studio.sampler_choice(self.studio.model, request.sampler) in RETRY_SAMPLERS

    def _deliver(self, job: _Job, gen: Generation):
        """Save the piece, keep it in Recent, and hand it to the page."""
        self.studio.log(gen, tag="device")
        public = self._keep_generation(gen)
        job.result = {**public, "audio": wav_url(gen.output_audio, gen.sample_rate)}
        job.state = "done"

    def _run(self, job: _Job, request: Request):
        check = {"due": False}

        def progress(fraction: float, message: str = "", preview=None):
            if job.cancel.is_set():
                raise Cancelled()
            job.fraction = max(job.fraction, min(float(fraction), 1.0))
            job.message = str(message or "")
            if preview is not None:
                job.preview, job.preview_n = preview, job.preview_n + 1
                if check["due"] and fraction >= EMPTY_CHECK_AT:
                    check["due"] = False
                    if looks_empty(preview):
                        raise _Empty()

        try:
            job.tries = 1 + RETRIES if self._retries_empty(request) else 1
            with self.lock:
                if job.cancel.is_set():
                    raise Cancelled()
                job.state = "working"
                started = time.time()
                while True:
                    check["due"] = job.attempt < job.tries          # the last try runs to the end
                    try:
                        gen = self.studio.generate(request, progress)       # a new random seed each time
                        break
                    except _Empty:
                        job.attempt += 1
                        job.fraction, job.preview = 0.0, None
            if job.tries > 1:
                gen.info.update(device_tries=job.attempt, device_seconds=round(time.time() - started, 1))
            self._deliver(job, gen)
        except Cancelled:
            job.state = "stopped"
        except Exception as exc:  # shown on the device
            job.error = str(exc) or type(exc).__name__
            job.state = "error"


def device_panel(backend: DeviceBackend) -> gr.HTML:
    def device_start(data):
        return backend.start(data)

    def device_poll(data):
        return backend.poll(data)

    def device_stop(data):
        return backend.stop(data)

    def device_history(data):
        return backend.recent(data)

    def device_audio(data):
        return backend.audio_of(data)

    def device_stream_open(data):
        return backend.stream_open(data)

    def device_stream_push(data):
        return backend.stream_push(data)

    def device_stream_cancel(data):
        return backend.stream_cancel(data)

    return gr.HTML(value="", html_template=DEVICE_HTML, js_on_load=DEVICE_JS, apply_default_css=False,
                   config=backend.config(), elem_id="nn-device",
                   server_functions=[device_start, device_poll, device_stop, device_history,
                                     device_audio, device_stream_open, device_stream_push,
                                     device_stream_cancel])


DEVICE_HTML = """
<div class="dv" data-state="idle">
 <div class="dv-panel">
  <i class="dv-screw tl"></i><i class="dv-screw tr"></i><i class="dv-screw bl"></i><i class="dv-screw br"></i>
  <header class="dv-top">
    <div class="dv-brand"><span class="dv-mark">Noise to Nocturne</span></div>
    <div class="dv-mic" title="Microphone. The light is on while it listens.">
      <span class="dv-mic-holes"></span><span class="dv-mic-led"></span><span class="dv-silk">Mic</span>
    </div>
    <button class="dv-key dv-key-sm dv-full" type="button">Full screen</button>
  </header>

  <section class="dv-display" aria-label="Screen">
    <div class="dv-glass">
      <div class="dv-status"><span class="dv-status-l"></span><span class="dv-status-r"></span></div>
      <div class="dv-view">
        <div class="dv-reel"></div>
        <div class="dv-frame"><span class="dv-head"></span></div>
        <div class="dv-live"><canvas></canvas><img alt=""><span class="dv-tag"></span></div>
        <div class="dv-empty">Your pieces will appear here</div>
      </div>
      <p class="dv-say" aria-live="polite"></p>
      <p class="dv-facts"></p>
    </div>
  </section>

  <section class="dv-voice">
    <div class="dv-grille">
      <div class="dv-ring" aria-hidden="true"></div>
      <button class="dv-orb" type="button" aria-label="Listen"><span class="dv-cap"><span class="dv-icon"></span></span></button>
    </div>
    <div class="dv-voice-label">
      <span class="dv-silk dv-silk-lg">Listen · Stop</span>
      <span class="dv-silk dv-silk-dim dv-hint">or press space</span>
    </div>
    <div class="dv-switches">
      <div class="dv-sw dv-samp"></div>
      <div class="dv-sw-stack">
        <div class="dv-sw">
          <span class="dv-silk">Hands-free</span>
          <label class="dv-sw-body"><span class="dv-sw-pos">Off</span><input type="checkbox" class="dv-hands"
            aria-label="Hands-free"><span class="dv-sw-track"><span class="dv-sw-knob"></span></span><span class="dv-sw-pos">On</span></label>
        </div>
        <div class="dv-sw" title="Off: a take stops at the time limit. On: it runs until you press STOP (hands-free: until you go quiet).">
          <span class="dv-silk dv-limit-label">No limit</span>
          <label class="dv-sw-body"><span class="dv-sw-pos">Off</span><input type="checkbox" class="dv-nolimit"
            aria-label="No time limit on a take"><span class="dv-sw-track"><span class="dv-sw-knob"></span></span><span class="dv-sw-pos">On</span></label>
        </div>
      </div>
    </div>
  </section>

  <section class="dv-deck">
    <div class="dv-changebox dv-change">
      <span class="dv-silk">How much to change it</span>
      <div class="dv-fader">
        <div class="dv-slot"><span class="dv-slot-glow"></span></div>
        <div class="dv-ticks"></div>
        <input class="dv-range" type="range" min="0" max="1" step="0.01" value="0.5" aria-label="How much to change it">
        <div class="dv-ends"><span class="dv-silk dv-silk-dim">Stay close</span><span class="dv-silk dv-silk-dim">All new</span></div>
      </div>
      <div class="dv-lcd">
        <div class="dv-lcd-row"><b class="dv-range-val">0.50</b><span class="dv-t"></span></div>
        <div class="dv-words"></div>
      </div>
    </div>
    <div class="dv-keys">
      <div class="dv-keywrap">
        <span class="dv-led dv-play-led"></span>
        <button class="dv-key dv-big-key dv-playkey" type="button" aria-label="Play"></button>
        <span class="dv-silk">Play</span>
      </div>
      <div class="dv-keywrap dv-regenwrap">
        <span class="dv-led dv-regen-led"></span>
        <button class="dv-key dv-big-key dv-regen" type="button" aria-label="Regenerate"
                title="Make your take again with the slider's setting"></button>
        <span class="dv-silk">Regenerate</span>
      </div>
      <div class="dv-keywrap">
        <span class="dv-led dv-new-led"></span>
        <button class="dv-key dv-big-key dv-new" type="button" aria-label="Something new"></button>
        <span class="dv-silk">Something<br>new</span>
      </div>
    </div>
    <div class="dv-knobwrap dv-recentwrap">
      <span class="dv-silk">Recent</span>
      <div class="dv-dial">
        <div class="dv-dots"></div>
        <div class="dv-knob" role="slider" tabindex="0" aria-label="Recent pieces" aria-valuemin="1"
             aria-valuemax="1" aria-valuenow="1"><span class="dv-knob-cap"></span><i class="dv-knob-mark"></i></div>
        <span class="dv-knob-shine"></span>
      </div>
      <div class="dv-dial-ends"><span class="dv-silk dv-silk-dim">New</span><span class="dv-silk dv-silk-dim">Old</span></div>
    </div>
    <div class="dv-knobwrap dv-seekwrap">
      <span class="dv-silk">Play / Pause</span>
      <div class="dv-dial dv-seekdial">
        <div class="dv-arc"></div>
        <div class="dv-knob dv-seek" role="slider" tabindex="0" aria-label="Playback position. Push to play or pause, turn to move."
             aria-valuemin="0" aria-valuemax="0" aria-valuenow="0"><span class="dv-knob-cap"></span><i class="dv-knob-mark"></i></div>
        <span class="dv-knob-shine"></span>
      </div>
      <div class="dv-dial-ends"><span class="dv-silk dv-silk-dim">0:00</span><span class="dv-silk dv-silk-dim dv-seek-end">0:00</span></div>
    </div>
  </section>
 </div>
</div>
"""

DEVICE_JS = r"""
(() => {
  const root = element.querySelector('.dv');
  if (!root || root.dataset.ready) return;
  root.dataset.ready = '1';
  const cfg = Object.assign({model: '', trained: true, guided: true, max_seconds: 11.7,
    strength: 0.5, t0: [], T: null, change_words: [], scratch_words: '', samplers: [], sampler: null,
    sampler_help: '', history_size: 10}, props.config || {});
  const $ = (s) => root.querySelector(s);
  const orb = $('.dv-orb'), iconEl = $('.dv-icon'), ringEl = $('.dv-ring');
  const statusL = $('.dv-status-l'), statusR = $('.dv-status-r'), sayEl = $('.dv-say'), factsEl = $('.dv-facts');
  const reel = $('.dv-reel'), head = $('.dv-head'), emptyEl = $('.dv-empty');
  const canvas = $('.dv-live canvas'), sketch = $('.dv-live img'), tag = $('.dv-tag');
  const playKey = $('.dv-playkey'), playLed = $('.dv-play-led'), newBtn = $('.dv-new'), newLed = $('.dv-new-led');
  const regenBtn = $('.dv-regen'), regenLed = $('.dv-regen-led'), regenWrap = $('.dv-regenwrap');
  const fader = $('.dv-fader'), range = $('.dv-range'), rangeVal = $('.dv-range-val'), tEl = $('.dv-t');
  const wordsEl = $('.dv-words'), knob = $('.dv-knob'), dial = $('.dv-dial'), dotsEl = $('.dv-dots');
  const hands = $('.dv-hands'), fullBtn = $('.dv-full'), micLed = $('.dv-mic-led');
  const nolimit = $('.dv-nolimit');
  $('.dv-limit-label').textContent = 'No ' + Math.round(cfg.max_seconds) + ' s limit';
  const seek = $('.dv-seek'), seekDial = $('.dv-seekdial'), arcEl = $('.dv-arc'), seekEnd = $('.dv-seek-end');
  const SILENCE = 1.6, PREROLL = 0.35, MIN_HEARD = 0.25, LEDS = 40, ARC = 25, SEEK_STEP = 0.5;
  const N = Math.max(2, cfg.history_size), STEP = 270 / (N - 1);      // knob positions over a 270 degree sweep
  const IDLE_WORDS = cfg.guided ? 'Play me a few notes, hum or whistle. I’ll answer on piano.'
                                : 'This model only writes new pieces. Press the big button to hear one.';
  const TOUCH = window.matchMedia && window.matchMedia('(hover: none)').matches;
  const svg = (d) => '<svg viewBox="0 0 16 16" aria-hidden="true">' + d + '</svg>';
  const ICON = {
    mic: svg('<path d="M8 1.2a2.6 2.6 0 0 0-2.6 2.6v4.1a2.6 2.6 0 0 0 5.2 0V3.8A2.6 2.6 0 0 0 8 1.2z"></path>' +
             '<path d="M3.6 7.3a.8.8 0 0 1 1.6 0 2.8 2.8 0 0 0 5.6 0 .8.8 0 0 1 1.6 0 4.4 4.4 0 0 1-3.6 4.33v1.67h1.6a.8.8 0 0 1 0 1.6H5.6a.8.8 0 0 1 0-1.6h1.6v-1.67A4.4 4.4 0 0 1 3.6 7.3z"></path>'),
    stop: svg('<rect x="3.2" y="3.2" width="9.6" height="9.6" rx="1.8"></rect>'),
    cancel: svg('<path d="M4.3 3.1 8 6.8l3.7-3.7 1.2 1.2L9.2 8l3.7 3.7-1.2 1.2L8 9.2l-3.7 3.7-1.2-1.2L6.8 8 3.1 4.3z"></path>'),
    play: svg('<path d="M4.6 2.5v11l8.6-5.5z"></path>'),
    pause: svg('<rect x="3.6" y="2.8" width="3" height="10.4" rx="1"></rect><rect x="9.4" y="2.8" width="3" height="10.4" rx="1"></rect>'),
    regen: svg('<path d="M12.34 4.96A5.3 5.3 0 1 0 12.98 9.81" fill="none" stroke="currentColor" stroke-width="1.9" ' +
               'stroke-linecap="round"></path><path d="M13.72 6.93L13.62 2.96L10.02 5.48z"></path>'),
    spark: svg('<path d="M8 1.5c.4 3 1.6 5.2 6.5 6.5-4.9 1.3-6.1 3.5-6.5 6.5-.4-3-1.6-5.2-6.5-6.5C6.4 6.7 7.6 4.5 8 1.5z"></path>'),
  };
  const ORB_LABEL = {idle: 'Listen', waiting: 'Start recording now', listening: 'Stop recording',
                     thinking: 'Cancel', playing: 'Stop playing'};

  let state = 'idle', job = null, seen = 0, thinkingWords = '', frac = 0, scratchJob = false, regenJob = false, waitingStudio = false;
  let thinkingSince = 0;
  const CANCEL_GRACE_MS = 2000;
  let attempt = 1, tries = 1;                 // SOMETHING NEW starts over when its start is nearly silent
  let items = [], sel = 0, playing = null, invite = false;        // kept pieces (newest first), the one sounding
  let deck = {id: null, audio: null}, scrub = null, cue = null;    // the audio element for the piece on screen
  const samplers = cfg.samplers || [];
  let sampler = cfg.sampler || (samplers[0] && samplers[0][0]) || null;
  let mic = null, rec = null, level = -90, levels = [], raf = 0, lastPush = 0, smooth = 0;
  let drag = null, wheelAcc = 0, seekWheel = 0;
  const slides = new Map(), leds = [], arcLeds = [];

  // ---- setup -----------------------------------------------------------------------------
  for (let i = 0; i < LEDS; i++) {
    const led = document.createElement('i');
    led.style.setProperty('--a', (i * 360 / LEDS) + 'deg');
    ringEl.appendChild(led);
    leds.push(led);
  }
  for (let i = 0; i < N; i++) {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'dv-dot'; b.tabIndex = -1; b.dataset.i = String(i);
    b.setAttribute('aria-label', 'Piece ' + (i + 1));
    b.style.setProperty('--a', (-135 + i * STEP) + 'deg');
    dotsEl.appendChild(b);
  }
  for (let i = 0; i < ARC; i++) {
    const led = document.createElement('i');
    led.style.setProperty('--a', (-135 + i * 270 / (ARC - 1)) + 'deg');
    arcEl.appendChild(led);
    arcLeds.push(led);
  }
  const ticks = $('.dv-ticks');
  for (let i = 0; i <= 10; i++) {
    const t = document.createElement('i');
    if (i % 5 === 0) t.className = 'big';
    t.style.left = (i * 10) + '%';
    ticks.appendChild(t);
  }
  newBtn.innerHTML = ICON.spark;
  regenBtn.innerHTML = ICON.regen;
  $('.dv-hint').textContent = TOUCH ? 'tap to start' : 'or press space';
  range.value = String(cfg.strength);
  if (!cfg.guided) root.querySelectorAll('.dv-change').forEach((el) => { el.style.display = 'none'; });
  showStrength();
  buildSampler();
  setKnob(knobAngle(0), false);
  setState('idle', IDLE_WORDS);
  server.device_history({}).then((list) => {
    if (!Array.isArray(list) || !list.length || items.length) return;
    items = list.slice(0, N);
    sel = 0;
    syncReel(true);
    refresh();
  }).catch(() => {});
  setInterval(() => { if (items.length) { syncCaptions(); updateStatus(); renderDial(); } }, 30000);

  function esc(v) {
    return String(v).replace(/[&<>"']/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  }
  function cur() { return items[sel] || null; }
  function busy() { return state === 'listening' || state === 'thinking'; }
  function t0Of(v) {
    const t = cfg.t0 && cfg.t0[Math.round(v * 100)];
    return (t === null || t === undefined) ? null : t;
  }
  function showStrength() {
    const v = Number(range.value);
    fader.style.setProperty('--v', (100 * v).toFixed(1) + '%');
    rangeVal.textContent = v.toFixed(2);
    const t = t0Of(v);
    tEl.textContent = t === null ? '' : 't₀ = ' + t + (cfg.T ? ' of ' + cfg.T : '');
    const w = (cfg.change_words || []).find((x) => v <= x[0]);
    wordsEl.textContent = v >= 1 ? cfg.scratch_words : (w ? w[1] : '');
  }
  function buildSampler() {
    const box = $('.dv-samp');
    if (samplers.length === 2) {
      box.innerHTML = '<span class="dv-silk">Sampler</span><label class="dv-sw-body"><span class="dv-sw-pos">' +
        esc(samplers[0][1]) + '</span><input type="checkbox" class="dv-samp-input" aria-label="Sampler: ' +
        esc(samplers[1][1]) + ' when on"><span class="dv-sw-track"><span class="dv-sw-knob"></span></span>' +
        '<span class="dv-sw-pos">' + esc(samplers[1][1]) + '</span></label>';
      const input = box.querySelector('input');
      input.checked = sampler === samplers[1][0];
      input.addEventListener('change', () => { sampler = samplers[input.checked ? 1 : 0][0]; });
    } else if (samplers.length > 2) {
      box.innerHTML = '<span class="dv-silk">Sampler</span><div class="dv-sampkeys">' + samplers.map((m) =>
        '<button type="button" class="dv-key dv-key-sm" data-sampler="' + esc(m[0]) + '">' + esc(m[1]) + '</button>').join('') + '</div>';
      const mark = () => box.querySelectorAll('button').forEach((b) => b.classList.toggle('down', b.dataset.sampler === sampler));
      box.addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) { sampler = b.dataset.sampler; mark(); } });
      mark();
    } else {
      box.style.display = 'none';
    }
    if (cfg.sampler_help) box.title = cfg.sampler_help;
  }
  function say(words, err) { sayEl.textContent = words || ''; sayEl.classList.toggle('err', !!err); }
  function setState(s, words, err) {
    const was = state;
    state = s;
    if (s === 'thinking' && was !== 'thinking') thinkingSince = performance.now();
    root.dataset.state = s;
    iconEl.innerHTML = (s === 'listening' || s === 'playing') ? ICON.stop : s === 'thinking' ? ICON.cancel : ICON.mic;
    orb.setAttribute('aria-label', ORB_LABEL[s]);
    micLed.classList.toggle('on', s === 'waiting' || s === 'listening');
    const meter = (x) => x === 'waiting' || x === 'listening';
    if (meter(s) && !meter(was)) { levels = []; hideSketch(); clearCanvas(); }
    if (words !== undefined) say(words, err);
    refresh();
    loop();
  }
  function fmt(sec) {
    const s = Math.max(0, Math.round(sec || 0));
    return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
  }
  function ago(when) {
    if (!when) return '';
    const s = Math.max(0, Date.now() / 1000 - when);
    if (s < 60) return 'just now';
    if (s < 3600) return Math.floor(s / 60) + ' min ago';
    if (s < 86400) return Math.floor(s / 3600) + ' h ago';
    return new Date(when * 1000).toLocaleDateString();
  }
  function pieceWords(p) {
    return (p.scratch ? 'Something new' : 'Your take on piano') + ', from ' + ago(p.when) + '. Press PLAY to hear it.';
  }
  function describe(p) {
    const parts = [p.scratch ? 'something new' : 'your take, change ' + Number(p.strength).toFixed(2) +
                   (p.t0 !== null && p.t0 !== undefined ? ' (t₀ = ' + p.t0 + ')' : '')];
    if (p.seed !== null && p.seed !== undefined) parts.push('seed ' + p.seed);
    if (p.match !== null && p.match !== undefined) parts.push('note match ' + Number(p.match).toFixed(2));
    if (p.sampler && samplers.length > 1) parts.push(String(p.sampler).toLowerCase() + ' sampler');
    if (p.tries > 1) parts.push((['', '', '2nd', '3rd'][p.tries] || p.tries + 'th') + ' try');
    if (p.seconds !== null && p.seconds !== undefined) parts.push('made in ' + Number(p.seconds).toFixed(1) + ' s');
    return parts;
  }

  // ---- what the panel shows --------------------------------------------------------------
  function refresh() { updateStatus(); renderKeys(); renderDial(); renderFacts(); placeSlides(false); renderTransport(true); }
  function setText(el, text) { if (el.textContent !== text) el.textContent = text; }
  function updateStatus() {
    const p = cur(), pos = items.length ? 'Recent ' + (sel + 1) + ' / ' + items.length : '';
    let l = '', r = '';
    if (state === 'idle') {
      if (p && position() > 0.05) { l = '❚❚ Paused' + (pos ? ' · ' + (sel + 1) + ' / ' + items.length : ''); r = fmt(position()) + ' / ' + fmt(duration()); }
      else { l = pos; r = items.length > 1 ? 'Turn Recent to browse' : ''; }
    }
    else if (state === 'waiting') { l = '● Hands-free, listening'; r = pos; }
    else if (state === 'listening') { l = '● Recording'; r = rec ? fmt(Math.floor(rec.len)) : '0:00'; }
    else if (state === 'thinking') {
      l = waitingStudio ? 'Waiting for the Studio' : scratchJob ? 'Writing' : 'Composing';
      if (attempt > 1) l += ' · try ' + attempt + ' of ' + tries;
      r = Math.round(100 * frac) + '%';
    } else if (state === 'playing' && playing) {
      l = '▶ Playing' + (pos ? ' · ' + (sel + 1) + ' / ' + items.length : '');
      r = fmt(position()) + ' / ' + fmt(duration());
    }
    setText(statusL, l);
    setText(statusR, r);
  }
  function renderKeys() {
    const p = cur(), on = !!(playing && p && playing.id === p.id), can = !!p && !busy();
    playKey.innerHTML = on ? ICON.pause : ICON.play;
    playKey.classList.toggle('down', on);
    playKey.setAttribute('aria-label', on ? 'Pause' : p ? 'Play the piece on screen' : 'Nothing to play yet');
    playLed.classList.toggle('on', on);
    playLed.classList.toggle('ready', !on && can);
    playLed.classList.toggle('pulse', !on && can && invite);
    newLed.classList.toggle('on', state === 'thinking' && scratchJob && !regenJob);
    newBtn.classList.toggle('down', state === 'thinking' && scratchJob && !regenJob);
    // REGENERATE shows while the piece on screen has a take; its light pulses when the slider is set
    // differently from how that piece was made.
    const regenOn = state === 'thinking' && regenJob, take = !!(p && p.take);
    regenWrap.classList.toggle('show', take || regenOn);
    regenBtn.classList.toggle('down', regenOn);
    regenLed.classList.toggle('on', regenOn);
    regenLed.classList.toggle('ready', !regenOn && take && !busy());
    regenLed.classList.toggle('pulse', !regenOn && take && !busy() && settingDiffers(p));
  }
  function settingDiffers(p) {
    const v = Number(range.value);
    return p.scratch ? v < 1 : p.strength === null || p.strength === undefined || Math.abs(v - p.strength) > 0.005;
  }
  function renderFacts() {
    const p = cur();
    setText(factsEl, p ? describe(p).join('  ·  ') : '');
  }

  // ---- the Recent dial and the reel on the screen ------------------------------------------
  function knobAngle(i) { return -135 + i * STEP; }
  function setKnob(angle, animate) {
    knob.style.transition = animate ? '' : 'none';
    knob.style.setProperty('--rot', angle.toFixed(1) + 'deg');
  }
  function renderDial() {
    dotsEl.querySelectorAll('.dv-dot').forEach((d, i) => {
      d.classList.toggle('has', i < items.length);
      d.classList.toggle('sel', i === sel && i < items.length);
    });
    const p = cur();
    knob.setAttribute('aria-valuemax', String(Math.max(1, items.length)));
    knob.setAttribute('aria-valuenow', String(Math.min(sel + 1, Math.max(1, items.length))));
    knob.setAttribute('aria-valuetext', p ? 'Piece ' + (sel + 1) + ' of ' + items.length + ': ' +
      (p.scratch ? 'something new' : 'your take') + ', ' + ago(p.when) : 'No pieces yet');
    dial.classList.toggle('empty', !items.length);
  }
  function select(i, opts) {
    opts = opts || {};
    if (!items.length) return;
    i = Math.max(0, Math.min(items.length - 1, i));
    if (i === sel) { if (!opts.dragging) setKnob(knobAngle(sel), true); return; }
    if (playing) stopAndRest(null);                 // turning the dial stops what is playing
    unloadDeck();
    sel = i;
    invite = false;
    if (!opts.dragging) setKnob(knobAngle(sel), true);
    if (!busy()) say(pieceWords(cur()));
    refresh();
  }
  function syncReel(instant) {
    const ids = new Set(items.map((p) => p.id));
    for (const [id, el] of slides) if (!ids.has(id)) { el.remove(); slides.delete(id); }
    items.forEach((p) => {
      if (slides.has(p.id)) return;
      const el = document.createElement('div');
      el.className = 'dv-slide';
      el.innerHTML = (p.picture ? '<img alt="" src="' + p.picture + '">' : '') +
        '<span class="dv-slide-cap"><b></b><small></small></span>';
      if (!instant) {                                // a new piece slides in from the left
        el.style.transition = 'none';
        el.style.transform = 'translateX(-125%) scale(.84)';
        el.style.opacity = '0';
      }
      reel.appendChild(el);
      slides.set(p.id, el);
      if (!instant) { void el.offsetWidth; el.style.transition = ''; }
    });
    syncCaptions();
    placeSlides(instant);
  }
  function syncCaptions() {
    items.forEach((p) => {
      const el = slides.get(p.id);
      if (!el) return;
      el.querySelector('b').textContent = (p.scratch ? 'Something new' : 'Your take') + ' · ' + fmt(p.duration);
      el.querySelector('small').textContent = ago(p.when);
    });
  }
  function placeSlides(instant) {
    items.forEach((p, i) => {
      const el = slides.get(p.id);
      if (!el) return;
      const d = i - sel, a = Math.abs(d);
      if (instant) el.style.transition = 'none';
      el.style.transform = d === 0 ? 'translateX(0) scale(1)'
                                   : 'translateX(' + (Math.sign(d) * (a === 1 ? 86 : 125)) + '%) scale(.84)';
      el.style.opacity = d === 0 ? '1' : a === 1 ? '.3' : '0';
      el.style.zIndex = String(20 - a);
      el.classList.toggle('cur', d === 0);
    });
    if (instant) { void reel.offsetWidth; slides.forEach((el) => { el.style.transition = ''; }); }
    emptyEl.classList.toggle('on', !items.length);
  }

  // ---- the live layer: level meter while listening, the model's sketch while composing ------
  function clearCanvas() {
    const g = canvas.getContext('2d');
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, canvas.width, canvas.height);
  }
  function showSketch(url, label) {
    if (!url) return;
    sketch.src = url;
    sketch.classList.add('on');
    tag.textContent = label || '';
    clearCanvas();
  }
  function hideSketch() { sketch.classList.remove('on'); tag.textContent = ''; }
  function renderTransport(animate) {           // the Play / Pause knob, its lights and the playhead
    const p = cur(), d = p ? duration() : 0, t = p ? position() : 0, f = d ? Math.min(1, t / d) : 0;
    const live = !!p && !busy();
    seek.style.transition = animate ? '' : 'none';
    seek.style.setProperty('--rot', (-135 + 270 * f).toFixed(1) + 'deg');
    const n = Math.round(f * (ARC - 1));
    arcLeds.forEach((led, i) => {
      const v = !live ? '0' : i < n ? '1' : i === n ? '2' : '0';
      if (led.dataset.l !== v) led.dataset.l = v;
    });
    head.classList.toggle('on', live && (!!playing || !!scrub || t > 0.05));
    head.style.left = 'calc(' + (100 * f).toFixed(2) + '% - 1px)';
    setText(seekEnd, fmt(d));
    seek.setAttribute('aria-valuemax', String(Math.round(d * 10) / 10));
    seek.setAttribute('aria-valuenow', String(Math.round(t * 10) / 10));
    seek.setAttribute('aria-valuetext', p ? fmt(t) + ' of ' + fmt(d) : 'Nothing to play yet');
    seekDial.classList.toggle('empty', !p);
  }
  function loop() { if (!raf) raf = requestAnimationFrame(tick); }
  function tick(now) {
    raf = 0;
    const meter = state === 'waiting' || state === 'listening';
    const norm = Math.max(0, Math.min(1, (level + 62) / 48));
    smooth = meter ? Math.max(norm, smooth - 0.035) : 0;
    orb.style.setProperty('--lvl', smooth.toFixed(3));
    if (meter) drawMeter(now, norm);
    drawRing(now);
    if (state === 'listening' || state === 'playing') updateStatus();
    if (state === 'playing') renderTransport(false);
    if (state !== 'idle') raf = requestAnimationFrame(tick);
  }
  function drawRing(now) {
    const lit = new Array(LEDS).fill(0);
    if (state === 'waiting' || state === 'listening') {            // fills up from the bottom with the sound
      const reach = smooth * 180;
      for (let i = 0; i < LEDS; i++) if (Math.abs(180 - i * 360 / LEDS) <= reach) lit[i] = 1;
      if (state === 'waiting') {
        const h = Math.floor(now / 70) % LEDS;
        lit[h] = 2;
        lit[(h + LEDS - 1) % LEDS] = Math.max(1, lit[(h + LEDS - 1) % LEDS]);
      }
    } else if (state === 'thinking') {                            // progress, clockwise from the top
      const n = Math.min(LEDS, Math.floor(frac * LEDS));
      for (let i = 0; i < n; i++) lit[i] = 1;
      if (n < LEDS) lit[n] = (now % 600) < 300 ? 2 : 0;
    } else if ((state === 'playing' && playing) || (state === 'idle' && cur() && position() > 0.05)) {
      const n = Math.min(LEDS, Math.round(position() / duration() * LEDS));     // playback position
      for (let i = 0; i < n; i++) lit[i] = 1;
      if (state === 'playing' && n < LEDS) lit[n] = 2;
    }
    for (let i = 0; i < LEDS; i++) {
      const v = String(lit[i]);
      if (leds[i].dataset.l !== v) leds[i].dataset.l = v;
    }
  }
  function drawMeter(now, norm) {
    if (state === 'listening' && rec) tag.textContent = 'your take';
    if (now - lastPush > 45) { levels.push(norm); lastPush = now; }
    const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const g = canvas.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const step = 5, n = Math.floor(w / step);
    while (levels.length > n) levels.shift();
    const listening = state === 'listening';
    g.fillStyle = listening ? 'rgba(255,120,98,0.92)' : 'rgba(111,227,154,0.75)';
    g.shadowColor = listening ? 'rgba(255,90,70,0.6)' : 'rgba(90,220,140,0.5)';
    g.shadowBlur = 6;
    for (let i = 0; i < levels.length; i++) {
      const bh = Math.max(2, levels[i] * (h - (listening ? 26 : 8)));
      g.fillRect(w - (levels.length - i) * step, (h - bh) / 2, 2.5, bh);
    }
  }

  // ---- microphone ------------------------------------------------------------------------
  // The microphone is opened once, when the page starts, and stays open. In the built-in browser on a MacBook a
  // new input stream comes through about 15-20 dB too quiet for its first ~3.4 s, so a stream opened at LISTEN
  // lost the start of every take. onAudio keeps samples only while a take (rec) is running.
  let micOpening = null;
  function openMic() {
    if (mic) return Promise.resolve(mic);
    if (!micOpening) micOpening = connectMic().finally(() => { micOpening = null; });
    return micOpening;
  }
  async function connectMic() {
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const e = new Error('insecure'); e.name = 'Insecure'; throw e;
    }
    const stream = await navigator.mediaDevices.getUserMedia(
      {audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: false}});
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = new Ctx();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(2048, 1, 1);
    const sink = ctx.createGain();
    sink.gain.value = 0;
    src.connect(proc); proc.connect(sink); sink.connect(ctx.destination);
    mic = {stream, ctx, src, proc, sink, rate: ctx.sampleRate, floor: -58};
    proc.onaudioprocess = (e) => onAudio(e.inputBuffer.getChannelData(0));
    return mic;
  }
  async function readyMic() {                // from a click or key press, so the audio context may start
    const m = await openMic();
    if (m.ctx.state === 'suspended') await m.ctx.resume();
    return m;
  }
  function micError(e) {
    const name = (e && e.name) || '';
    let words = 'I can’t reach the microphone.';
    if (name === 'Insecure') words = 'The microphone only works on localhost or an https link.';
    else if (name === 'NotAllowedError' || name === 'SecurityError') words = 'The microphone is blocked. Allow it in the browser’s address bar, then tap again.';
    else if (name === 'NotFoundError') words = 'No microphone found. Plug one in, or press SOMETHING NEW.';
    hands.checked = false;
    setState('idle', words, true);
  }
  function newRec(started) {
    // manual: started with LISTEN, so only STOP (or the time limit) ends it; hands-free takes end on silence
    return {started, manual: started, pre: [], preLen: 0, chunks: [], len: 0, heard: 0, quiet: 0, run: 0, peak: -90,
            calib: started ? 1 : 0, floorSum: 0, floorN: 0};
  }
  function onAudio(x) {
    let s = 0;
    for (let i = 0; i < x.length; i++) s += x[i] * x[i];
    const db = Math.max(-90, 10 * Math.log10(s / x.length + 1e-12));
    level = db;
    if (!rec || !mic) return;
    const dt = x.length / mic.rate, buf = new Float32Array(x);
    if (rec.calib < 0.4) {               // hands-free: learn the room's noise level first
      rec.floorSum += db; rec.floorN += 1; rec.calib += dt;
      mic.floor = rec.floorSum / rec.floorN;
    }
    const thr = Math.min(-36, Math.max(-54, mic.floor + 12));
    const loud = db > thr;
    if (!rec.started) {
      rec.pre.push(buf); rec.preLen += dt;
      while (rec.preLen > PREROLL && rec.pre.length > 1) { rec.preLen -= rec.pre[0].length / mic.rate; rec.pre.shift(); }
      if (rec.calib < 0.4) return;
      if (!loud) mic.floor += 0.02 * (db - mic.floor);
      rec.run = loud ? rec.run + 1 : 0;
      if (rec.run >= 2) beginTake();
      return;
    }
    rec.chunks.push(buf); rec.len += dt; rec.peak = Math.max(rec.peak, db);
    if (rec.streamReady && rec.len - rec.pushedLen >= PUSH_EVERY) pushStream(rec);
    if (loud) { rec.heard += dt; rec.quiet = 0; } else { rec.quiet += dt; }
    if (!rec.manual && rec.heard >= MIN_HEARD && rec.quiet >= SILENCE) finishTake('silence');
    else if (!nolimit.checked && rec.len >= cfg.max_seconds) finishTake('max');
  }
  function listeningWords(r) {
    return r.manual ? 'Listening… press STOP or space when you’re done.' : 'Listening… I’ll stop when you do.';
  }
  function beginTake() {
    rec.started = true; rec.chunks = rec.pre; rec.len = rec.preLen; rec.calib = 1;
    setState('listening', listeningWords(rec));
    openStream(rec);
  }
  async function startListening() {
    try { await readyMic(); } catch (e) { return micError(e); }
    rec = newRec(true);
    setState('listening', listeningWords(rec));
    openStream(rec);
  }

  // ---- composing while recording -------------------------------------------------------
  // Each section of the model's window is composed on the server as soon as it has been recorded, so after
  // STOP only the last one is left. The take goes up about once a second; a dropped take stops the work.
  const PUSH_EVERY = 1.0;
  function joined(chunks) {
    const y = new Float32Array(chunks.reduce((n, c) => n + c.length, 0));
    let o = 0;
    for (const c of chunks) { y.set(c, o); o += c.length; }
    return y;
  }
  function openStream(r) {
    if (!cfg.guided || Number(range.value) >= 1) return;
    r.sent = 0; r.pushedLen = 0; r.stream = null; r.push = Promise.resolve();
    r.streamReady = server.device_stream_open({rate: mic.rate, strength: Number(range.value), sampler,
                                               no_limit: nolimit.checked, build: cfg.build})
      .then((x) => {
        if (x && x.error === 'stale') { r.stream = null; if (rec === r) { pauseListening(); reloadPage(x.message); } return; }
        r.stream = (x && x.stream) || null;
      })
      .catch(() => { r.stream = null; });
  }
  function reloadPage(words) {               // the server was restarted with a newer version of this page
    setState('idle', words || 'The app was updated. Reloading…', true);
    setTimeout(() => location.reload(), 1500);
  }
  function pushStream(r) {
    const upto = r.chunks.length, from = r.sent;
    if (upto <= from) return;
    r.sent = upto; r.pushedLen = r.len;
    const pcm = toBase64(joined(r.chunks.slice(from, upto)));
    r.push = r.push.then(() => r.streamReady).then(() => r.stream
      ? server.device_stream_push({stream: r.stream, rate: mic ? mic.rate : 0, pcm}) : null)
      .then((x) => {
        if (x && x.ready && rec === r && state === 'listening')
          say(listeningWords(r) + ' ' + x.ready + (x.ready === 1 ? ' section' : ' sections') + ' composed so far.');
      })
      .catch(() => {});
  }
  function dropStream(r) {
    if (!r || !r.streamReady) return;
    r.streamReady.then(() => { if (r.stream) server.device_stream_cancel({stream: r.stream}).catch(() => {}); });
  }
  async function startWaiting(words) {
    try { await readyMic(); } catch (e) { return micError(e); }
    rec = newRec(false);
    setState('waiting', words || 'Go ahead, I’m listening.');
  }
  function pauseListening(keep) {            // keep: the take goes on to be composed (STOP)
    if (!keep) dropStream(rec);
    rec = null;                              // the microphone stays open; only the take ends
  }
  function quietTake() {
    if (hands.checked) startWaiting('I didn’t catch that. Go again whenever you’re ready.');
    else setState('idle', 'I didn’t catch anything. Try again a little louder or closer.', true);
  }
  function finishTake(why) {
    if (!rec || !mic) return;
    const r = rec, rate = mic.rate;
    pauseListening(true);
    let total = r.chunks.reduce((n, c) => n + c.length, 0);
    if (why === 'silence') total = Math.max(0, total - Math.floor(Math.max(0, r.quiet - 0.35) * rate));
    if (!r.started || r.peak < -52 || total < 0.3 * rate) { dropStream(r); return quietTake(); }
    const y = joined(r.chunks).subarray(0, total);
    if (!r.streamReady) return compose(toBase64(y), rate);
    setState('thinking', 'Turning that into piano…');
    const rest = joined(r.chunks.slice(r.sent));                  // what has not gone up yet
    r.push.then(() => r.streamReady).then(() => {
      if (r.stream) compose(toBase64(rest), rate, null, {stream: r.stream, total, full: y});
      else compose(toBase64(y), rate);
    });
  }
  function toBase64(f32) {
    const i16 = new Int16Array(f32.length);
    for (let i = 0; i < f32.length; i++) {
      const v = Math.max(-1, Math.min(1, f32[i]));
      i16[i] = v < 0 ? v * 32768 : v * 32767;
    }
    const bytes = new Uint8Array(i16.buffer);
    let bin = '';
    for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    return btoa(bin);
  }

  // ---- composing -------------------------------------------------------------------------
  async function compose(pcm, rate, again, stream) {   // again: id of a kept piece whose take to use;
                                                       // stream: {stream, total, full} for a streamed take
    stopPlayback();
    invite = false;
    regenJob = !!again;
    const take = !!pcm || regenJob || !!stream;
    scratchJob = !take || Number(range.value) >= 1;
    thinkingWords = scratchJob ? 'Writing something new…' : regenJob ? 'Making your take again…' : 'Turning that into piano…';
    frac = 0; waitingStudio = false; attempt = 1; tries = 1;
    hideSketch(); clearCanvas();
    setState('thinking', thinkingWords);
    let r;
    try {
      r = await server.device_start({pcm: pcm || null, rate: rate || 0, again: again || null,
                                     strength: take ? Number(range.value) : 1, sampler,
                                     no_limit: nolimit.checked, build: cfg.build,
                                     stream: stream ? stream.stream : null, total: stream ? stream.total : 0});
    } catch (e) { return failed(e); }
    if (r && r.error === 'stale') return reloadPage(r.message);
    if (r && r.error === 'stream_gone' && stream) return compose(toBase64(stream.full), rate);  // send it all
    if (!r || r.error) return (r && r.error === 'quiet') ? quietTake() : failed(r && r.message);
    job = r.job; seen = 0;
    if (r.picture) showSketch(r.picture, 'your take');
    renderKeys();
    if (r.waiting) { waitingStudio = true; say('Waiting for the Studio to finish…'); }
    updateStatus();
    poll(job);
  }
  async function poll(id) {
    if (id !== job) return;
    let r;
    try { r = await server.device_poll({job: id, seen}); } catch (e) { if (id === job) failed(e); return; }
    if (id !== job) return;
    if (r.state === 'waiting' || r.state === 'working') {
      if (r.attempt && r.attempt !== attempt) {        // the start looked nearly silent: the device began again
        attempt = r.attempt; tries = r.tries || attempt; frac = 0;
        hideSketch(); clearCanvas();
        thinkingWords = 'That one was coming out almost silent, so I’m starting again.';
        say(thinkingWords);
      }
      frac = Math.max(frac, r.fraction || 0);
      const wasWaiting = waitingStudio;
      waitingStudio = r.state === 'waiting';
      if (wasWaiting && !waitingStudio) say(thinkingWords);
      const section = /^section (\d+) of (\d+)/.exec(r.message || '');   // a long take, made in sections
      const ahead = /^(\d+) of (\d+) sections made while recording/.exec(r.message || '');
      const finishing = /^finishing section (\d+) of (\d+)/.exec(r.message || '');
      if (section && !waitingStudio) say(thinkingWords + ' Section ' + section[1] + ' of ' + section[2] + '.');
      else if (ahead && !waitingStudio) say(thinkingWords + ' ' + ahead[1] + ' of ' + ahead[2] + ' sections were ready.');
      else if (finishing && !waitingStudio)
        say(thinkingWords + ' Finishing section ' + finishing[1] + ' of ' + finishing[2] + ', begun while you played.');
      if (r.preview) { showSketch(r.preview, 'sketch'); seen = r.preview_n; }
      updateStatus();
      setTimeout(() => poll(id), 250);
    } else if (r.state === 'done') {
      job = null; frac = 1;
      const piece = r.result;
      items = [piece].concat(items.filter((x) => x.id !== piece.id)).slice(0, N);
      unloadDeck();
      sel = 0;
      setKnob(knobAngle(0), true);
      startPlay(piece, {fresh: true});
      syncReel(false);
    } else if (r.state === 'stopped') {
      job = null;
    } else {
      failed(r.error);
    }
  }
  function cancelJob() {
    const id = job; job = null;
    if (id) server.device_stop({job: id});
    setState('idle', 'Cancelled.');
  }
  function failed(e) {
    job = null;
    const msg = typeof e === 'string' ? e : (e && e.message) || 'unknown error';
    setState('idle', 'Something went wrong: ' + msg, true);
  }

  // ---- playing: one audio element for the piece on screen; the browser plays it on the default output --
  function duration() {
    const p = cur();
    if (!p) return 0;
    const a = deck.id === p.id ? deck.audio : null;
    return Math.max(0.1, a && isFinite(a.duration) && a.duration > 0 ? a.duration : p.duration);
  }
  function position() {
    if (scrub) return scrub.pos;
    if (cue !== null) return cue;
    const p = cur();
    return p && deck.id === p.id && deck.audio ? Math.min(duration(), deck.audio.currentTime || 0) : 0;
  }
  async function loadDeck(p) {
    if (deck.id === p.id && deck.audio) return deck.audio;
    let url = p.audio;
    if (!url) {
      try { url = (await server.device_audio({id: p.id})).audio; } catch (e) {}
      if (url) p.audio = url;
    }
    if (!url) return null;
    if (deck.id === p.id && deck.audio) return deck.audio;        // loaded while we waited
    unloadDeck();
    const a = new Audio(url);
    a.preload = 'auto';
    a.onended = () => { if (deck.audio === a) endPlayback(); };
    deck = {id: p.id, audio: a};
    return a;
  }
  function unloadDeck() {
    if (deck.audio) { deck.audio.onended = null; deck.audio.pause(); }
    deck = {id: null, audio: null};
  }
  function togglePlay(p) {
    if (!p || busy()) return;
    if (playing && playing.id === p.id) pausePlay();
    else startPlay(p);
  }
  async function startPlay(p, opts) {
    opts = opts || {};
    if (!p || (!opts.fresh && busy())) return;          // a press during a take or a run does nothing
    if (rec) pauseListening();
    const i = items.findIndex((x) => x.id === p.id);
    if (i >= 0 && i !== sel) { unloadDeck(); sel = i; setKnob(knobAngle(sel), true); }
    if (deck.id !== p.id) unloadDeck();
    const from = position();
    playing = p;
    invite = false;
    const words = p.note || (opts.fresh ? (p.scratch ? 'Here’s something new.' : 'Here it is on piano.')
      : from > 0.05 ? 'Going on from ' + fmt(from) + '.'
      : (p.scratch ? 'Something new' : 'Your take on piano') + ', from ' + ago(p.when) + '.');
    setState('playing', words);
    const a = await loadDeck(p);
    if (playing !== p) return;                          // paused or stopped while it loaded
    if (!a) { playing = null; setState('idle', 'That piece is no longer available.', true); return; }
    if (a.ended || (a.currentTime || 0) >= duration() - 0.05) a.currentTime = 0;
    a.play().catch(() => {
      if (playing !== p) return;
      playing = null;
      setState('idle', 'The browser blocked the sound. Press PLAY.');
    });
  }
  function pausePlay() {
    if (!playing) return;
    if (deck.audio) deck.audio.pause();
    playing = null;
    const words = 'Paused at ' + fmt(position()) + '. Press PLAY to go on.';
    if (hands.checked) startWaiting(words); else setState('idle', words);
  }
  function endPlayback() {
    const was = playing;
    playing = null;
    if (deck.audio) deck.audio.currentTime = 0;          // the next PLAY starts from the top
    invite = !!was;
    if (state !== 'playing') { refresh(); return; }
    if (hands.checked) startWaiting('Your turn. Or press PLAY to hear it again.');
    else setState('idle', was && was.take ? 'Press PLAY to hear it again, or REGENERATE for another version.'
                                          : 'Press PLAY to hear it again, or play me something else.');
  }
  function stopPlayback() {                              // stop and go back to the start
    if (deck.audio) { deck.audio.pause(); try { deck.audio.currentTime = 0; } catch (e) {} }
    const was = playing;
    playing = null;
    if (was) refresh();
  }
  function stopAndRest(words) {                          // words: undefined = "Stopped.", null = keep the line
    stopPlayback();
    if (hands.checked) startWaiting(words || undefined);
    else setState('idle', words === null ? undefined : (words || 'Stopped.'));
  }
  async function seekTo(t) {
    const p = cur();
    if (!p || busy()) return;
    t = Math.max(0, Math.min(duration() - 0.05, t));
    cue = t;                                             // shown while the audio loads
    const a = await loadDeck(p);
    cue = null;
    if (!a || cur() !== p) { renderTransport(true); return; }
    a.currentTime = t;
    if (playing === p) { if (a.paused) a.play().catch(() => {}); }
    else { invite = false; say(t > 0.05 ? 'Press PLAY to play from ' + fmt(t) + '.' : pieceWords(p)); }
    renderTransport(false);
    updateStatus();
    renderKeys();
    if (state === 'idle') drawRing(performance.now());
  }

  // ---- controls --------------------------------------------------------------------------
  orb.addEventListener('click', () => {
    if (state === 'idle') { if (cfg.guided) startListening(); else compose(null); }
    else if (state === 'waiting') { if (rec) beginTake(); }
    else if (state === 'listening') finishTake('tap');
    else if (state === 'thinking') {
      // a press just after composing began was meant to end the take, not to cancel the piece
      if (performance.now() - thinkingSince > CANCEL_GRACE_MS) cancelJob();
    }
    else if (state === 'playing') stopAndRest();
  });
  playKey.addEventListener('click', () => togglePlay(cur()));
  newBtn.addEventListener('click', () => {
    if (busy()) return;
    if (rec) pauseListening();
    compose(null);
  });
  regenBtn.addEventListener('click', () => {
    const p = cur();
    if (busy() || !p || !p.take) return;
    if (rec) pauseListening();
    compose(null, 0, p.id);
  });
  range.addEventListener('input', () => { showStrength(); renderKeys(); });
  hands.addEventListener('change', () => {
    if (hands.checked) { if (state === 'idle') startWaiting(); }
    else if (state === 'waiting') { pauseListening(); setState('idle', IDLE_WORDS); }
  });
  function angleAt(el, e) {
    const r = el.getBoundingClientRect();
    return Math.atan2(e.clientX - (r.left + r.width / 2), (r.top + r.height / 2) - e.clientY) * 180 / Math.PI;
  }
  knob.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    knob.focus({preventScroll: true});
    try { knob.setPointerCapture(e.pointerId); } catch (err) {}
    drag = {last: angleAt(knob, e), rot: knobAngle(sel), x: e.clientX, y: e.clientY, moved: false};
    knob.classList.add('turning');
  });
  knob.addEventListener('pointermove', (e) => {
    if (!drag) return;
    if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 4) drag.moved = true;
    const a = angleAt(knob, e);
    let d = a - drag.last;
    if (d > 180) d -= 360; else if (d < -180) d += 360;
    drag.last = a;
    if (busy() || items.length < 2) return;
    drag.rot = Math.max(-135, Math.min(knobAngle(items.length - 1), drag.rot + d));
    setKnob(drag.rot, false);
    const i = Math.round((drag.rot + 135) / STEP);
    if (i !== sel) select(i, {dragging: true});
  });
  function endDrag(e) {
    if (!drag) return;
    const pressed = !drag.moved && e.type === 'pointerup';
    drag = null;
    knob.classList.remove('turning');
    setKnob(knobAngle(sel), true);                       // settle into the nearest click
    if (pressed) togglePlay(cur());                      // pushing the knob plays the piece on screen
  }
  knob.addEventListener('pointerup', endDrag);
  knob.addEventListener('pointercancel', endDrag);
  dial.addEventListener('wheel', (e) => {
    e.preventDefault();
    if (busy() || items.length < 2) return;
    wheelAcc += Math.abs(e.deltaY) >= Math.abs(e.deltaX) ? e.deltaY : e.deltaX;
    if (Math.abs(wheelAcc) >= 40) { select(sel + Math.sign(wheelAcc)); wheelAcc = 0; }
  }, {passive: false});
  knob.addEventListener('keydown', (e) => {
    const k = e.key;
    let to = null;
    if (k === 'ArrowRight' || k === 'ArrowDown') to = sel + 1;
    else if (k === 'ArrowLeft' || k === 'ArrowUp') to = sel - 1;
    else if (k === 'Home') to = 0;
    else if (k === 'End') to = items.length - 1;
    else if (k === 'Enter' || k === ' ') { e.preventDefault(); togglePlay(cur()); return; }
    else return;
    e.preventDefault();
    if (!busy()) select(to);
  });
  dotsEl.addEventListener('click', (e) => {
    const d = e.target.closest('.dv-dot');
    if (!d || busy()) return;
    const i = Number(d.dataset.i);
    if (i < items.length) select(i);
  });
  seek.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    seek.focus({preventScroll: true});
    try { seek.setPointerCapture(e.pointerId); } catch (err) {}
    scrub = {pos: position(), last: angleAt(seek, e), x: e.clientX, y: e.clientY, moved: false};
    seek.classList.add('turning');
  });
  seek.addEventListener('pointermove', (e) => {
    if (!scrub) return;
    if (Math.hypot(e.clientX - scrub.x, e.clientY - scrub.y) > 4) scrub.moved = true;
    const a = angleAt(seek, e);
    let d = a - scrub.last;
    if (d > 180) d -= 360; else if (d < -180) d += 360;
    scrub.last = a;
    if (!scrub.moved || !cur() || busy()) return;
    if (playing && deck.audio && !deck.audio.paused) deck.audio.pause();      // hold the sound while turning
    scrub.pos = Math.max(0, Math.min(duration(), scrub.pos + d / 270 * duration()));
    renderTransport(false);
    updateStatus();
    if (state === 'idle') drawRing(performance.now());
  });
  function endScrub(e) {
    if (!scrub) return;
    const s = scrub;
    scrub = null;
    seek.classList.remove('turning');
    if (!s.moved) {                                      // a push: play or pause
      renderTransport(true);
      if (e.type === 'pointerup') togglePlay(cur());
      return;
    }
    seekTo(s.pos);
  }
  seek.addEventListener('pointerup', endScrub);
  seek.addEventListener('pointercancel', endScrub);
  seekDial.addEventListener('wheel', (e) => {
    e.preventDefault();
    if (!cur() || busy()) return;
    seekWheel += Math.abs(e.deltaY) >= Math.abs(e.deltaX) ? e.deltaY : e.deltaX;
    if (Math.abs(seekWheel) >= 40) { seekTo(position() + SEEK_STEP * Math.sign(seekWheel)); seekWheel = 0; }
  }, {passive: false});
  seek.addEventListener('keydown', (e) => {
    const k = e.key;
    if (k === 'Enter' || k === ' ') { e.preventDefault(); togglePlay(cur()); return; }
    let to = null;
    if (k === 'ArrowRight' || k === 'ArrowUp') to = position() + SEEK_STEP;
    else if (k === 'ArrowLeft' || k === 'ArrowDown') to = position() - SEEK_STEP;
    else if (k === 'Home') to = 0;
    else if (k === 'End') to = duration() - SEEK_STEP;
    else return;
    e.preventDefault();
    seekTo(to);
  });
  function isFull() { return !!(document.fullscreenElement || document.webkitFullscreenElement); }
  fullBtn.addEventListener('click', () => {
    const d = document, el = d.documentElement;
    if (isFull()) (d.exitFullscreen || d.webkitExitFullscreen).call(d);
    else (el.requestFullscreen || el.webkitRequestFullscreen).call(el);
  });
  if (!(document.documentElement.requestFullscreen || document.documentElement.webkitRequestFullscreen)) fullBtn.style.display = 'none';
  const onFull = () => { fullBtn.textContent = isFull() ? 'Exit full screen' : 'Full screen'; };
  document.addEventListener('fullscreenchange', onFull);
  document.addEventListener('webkitfullscreenchange', onFull);
  document.addEventListener('keydown', (e) => {
    if (e.code !== 'Space' || e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
    if (!root.offsetWidth || getComputedStyle(root).visibility === 'hidden') return;
    const t = e.target;
    if (t && t.closest && t.closest('input, textarea, select, button, [role="slider"], [contenteditable="true"]')) return;
    e.preventDefault();
    orb.click();
  });

  // Open the microphone now, so it is warm before the first take. The browser may keep the audio context
  // suspended until the first click or key press; it is started then. An error (blocked, no microphone) is
  // shown only when LISTEN is pressed.
  if (cfg.guided) openMic().catch(() => {});
  const wakeMic = () => { if (mic && mic.ctx.state === 'suspended') mic.ctx.resume().catch(() => {}); };
  document.addEventListener('pointerdown', wakeMic, true);
  document.addEventListener('keydown', wakeMic, true);
})();
"""
