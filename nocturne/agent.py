"""The embodied agent: a computer that listens and plays the generated piano back (proposal Section 11).

    IDLE -> LISTENING -> RECORDING -> THINKING -> PLAYING -> IDLE -> ...

Listening uses the microphone and a simple energy-based voice activity detector:
it measures the room's noise floor, starts a take when the sound gets clearly
louder than that, and ends the take after a stretch of silence (or at a length
limit). The take goes through the same Studio as the GUI, and the result is
played on the speaker. The microphone is closed while the speaker plays, so the
agent never hears itself.

Run:  python -m nocturne agent --help
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio
from .engine import Generation, Request, Studio
from .model_api import Cancelled


def _sd():
    """Import sounddevice only when audio hardware is needed (it is missing on Colab)."""
    try:
        import sounddevice as sd
    except OSError as exc:  # PortAudio library not found
        raise RuntimeError("No audio device library (PortAudio). The agent needs a computer with a "
                           "microphone and speaker; on Colab use the GUI instead.") from exc
    return sd


class State(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"     # waiting for sound
    RECORDING = "recording"     # a take is in progress
    THINKING = "thinking"       # generating
    PLAYING = "playing"


# ---------------------------------------------------------------------------
# Voice activity detection (pure logic, testable without hardware)
# ---------------------------------------------------------------------------

def block_db(block: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(block, dtype=np.float64))) + 1e-10))


@dataclass
class VADSettings:
    start_above_noise_db: float = 12.0   # a take starts when the level is this far above the noise floor
    min_start_db: float = -50.0          # ... and at least this loud in absolute terms
    end_silence_s: float = 1.5           # a take ends after this much quiet
    max_seconds: float = 12.0            # ... or at this length (one crop of the model)
    min_seconds: float = 0.6             # shorter takes are ignored (coughs, clicks)
    preroll_s: float = 0.3               # keep this much audio from before the start


class VoiceActivityDetector:
    """Feed fixed-size blocks; get back the state. Call take() once the state is 'done'."""

    def __init__(self, sr: int, block_size: int, settings: VADSettings | None = None, noise_floor_db: float = -60.0):
        self.sr, self.block_size = sr, block_size
        self.s = settings or VADSettings()
        self.noise_floor_db = noise_floor_db
        self.reset()

    def reset(self):
        self.state = "waiting"
        self._preroll: list[np.ndarray] = []
        self._take: list[np.ndarray] = []
        self._quiet_blocks = 0
        self._loud_blocks = 0
        self.level_db = -120.0

    def calibrate(self, blocks: list[np.ndarray]) -> float:
        """Noise floor = a high percentile of block levels in a short stretch of room sound."""
        if blocks:
            self.noise_floor_db = float(np.percentile([block_db(b) for b in blocks], 90))
        return self.noise_floor_db

    @property
    def start_threshold_db(self) -> float:
        return max(self.noise_floor_db + self.s.start_above_noise_db, self.s.min_start_db)

    @property
    def end_threshold_db(self) -> float:
        # Hysteresis: once started, the take continues while the sound is a little above the floor.
        return max(self.noise_floor_db + self.s.start_above_noise_db / 2, self.s.min_start_db - 6)

    def _seconds(self, blocks: int) -> float:
        return blocks * self.block_size / self.sr

    def feed(self, block: np.ndarray) -> str:
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        self.level_db = block_db(block)
        if self.state == "waiting":
            self._preroll.append(block)
            keep = max(1, int(self.s.preroll_s * self.sr / self.block_size))
            self._preroll = self._preroll[-keep:]
            if self.level_db > self.start_threshold_db:
                self._loud_blocks += 1
                if self._loud_blocks >= 2:              # two loud blocks in a row: not a click
                    self.state = "recording"
                    self._take = list(self._preroll)
                    self._quiet_blocks = 0
            else:
                self._loud_blocks = 0
        elif self.state == "recording":
            self._take.append(block)
            self._quiet_blocks = self._quiet_blocks + 1 if self.level_db < self.end_threshold_db else 0
            if self._seconds(self._quiet_blocks) >= self.s.end_silence_s or \
                    self._seconds(len(self._take)) >= self.s.max_seconds:
                voiced = len(self._take) - self._quiet_blocks
                self.state = "done" if self._seconds(voiced) >= self.s.min_seconds else "too_short"
        return self.state

    def take(self) -> np.ndarray:
        if not self._take:
            return np.zeros(0, np.float32)
        y = np.concatenate(self._take)
        # Drop most of the trailing silence that ended the take, keep a short tail.
        tail = max(0, self._quiet_blocks - int(0.3 * self.sr / self.block_size))
        if tail:
            y = y[: len(y) - tail * self.block_size]
        return y


# ---------------------------------------------------------------------------
# Small sound cues, so people near the computer know what it is doing
# ---------------------------------------------------------------------------

def chime(sr: int, freqs: tuple[float, ...], note_s: float = 0.09, volume: float = 0.12) -> np.ndarray:
    t = np.arange(int(note_s * sr)) / sr
    env = np.exp(-t / (note_s / 3)) * np.minimum(1, t / 0.005)
    return np.concatenate([volume * env * np.sin(2 * np.pi * f * t) for f in freqs]).astype(np.float32)


CUES = {
    "listening": (660.0, 880.0),   # rising: "I'm listening"
    "got_it": (880.0, 660.0),      # falling: "got your take"
    "error": (300.0, 220.0),
}


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------

@dataclass
class AgentSettings:
    strength: float = 0.5
    seed: int | None = None
    route: str = "direct"
    which: str = "model"          # "model" or "baseline"
    echo: bool = False            # play the take back before the answer
    cues: bool = True
    play: bool = True
    trigger: str = "voice"        # "voice" (automatic) or "enter" (push to talk)
    input_device: int | str | None = None
    output_device: int | str | None = None
    calibrate_s: float = 0.8
    cooldown_s: float = 0.4


class Agent:
    def __init__(self, studio: Studio, settings: AgentSettings | None = None, vad: VADSettings | None = None,
                 on_state: Callable[[State, str], None] | None = None):
        self.studio = studio
        self.s = settings or AgentSettings()
        limit = studio.input_limit(studio.model)
        self.vad_settings = vad or VADSettings(max_seconds=min(VADSettings().max_seconds, limit))
        self.state = State.IDLE
        self.on_state = on_state or self._print_state
        self._stop = threading.Event()

    # -- status -------------------------------------------------------------------

    def _print_state(self, state: State, message: str):
        icons = {State.IDLE: "·", State.LISTENING: "👂", State.RECORDING: "🎙", State.THINKING: "🎹", State.PLAYING: "🔊"}
        sys.stdout.write("\r\033[K" + f"{icons.get(state, '')} {state.value.upper():<9} {message}\n")
        sys.stdout.flush()

    def _set(self, state: State, message: str = ""):
        self.state = state
        self.on_state(state, message)

    def stop(self):
        self._stop.set()

    # -- audio I/O ------------------------------------------------------------------

    def _device_rate(self, kind: str) -> int:
        sd = _sd()
        dev = self.s.input_device if kind == "input" else self.s.output_device
        return int(sd.query_devices(dev, kind)["default_samplerate"])

    def play(self, y: np.ndarray, sr: int):
        """Play on the speaker and wait until done. Resamples to the device's own rate."""
        if not self.s.play or y is None or len(y) == 0:
            return
        sd = _sd()
        rate = self._device_rate("output")
        out = audio.resample(np.asarray(y, np.float32), sr, rate)
        sd.play(np.clip(out, -1, 1), rate, device=self.s.output_device, blocking=True)

    def cue(self, name: str):
        if self.s.cues and self.s.play:
            rate = self._device_rate("output")
            self.play(chime(rate, CUES[name]), rate)

    def listen(self) -> tuple[np.ndarray, int] | None:
        """Record one take from the microphone. Returns (audio, sample_rate) or None if stopped."""
        sd = _sd()
        rate = self._device_rate("input")
        block = int(rate * 0.05)
        blocks: "queue.Queue[np.ndarray]" = queue.Queue()

        def callback(indata, frames, time_info, status):
            blocks.put(indata[:, 0].copy())

        vad = VoiceActivityDetector(rate, block, self.vad_settings)
        if self.s.trigger == "voice":
            # The chime plays before the microphone opens, so it cannot start a take.
            self.safe_cue("listening")
            time.sleep(0.15)
        with sd.InputStream(samplerate=rate, blocksize=block, channels=1, dtype="float32",
                            device=self.s.input_device, callback=callback):
            if self.s.trigger == "enter":
                return self._listen_push_to_talk(blocks, rate)
            # 1) room noise floor
            self._set(State.LISTENING, "measuring room noise, stay quiet for a moment…")
            room = []
            end = time.time() + self.s.calibrate_s
            while time.time() < end and not self._stop.is_set():
                try:
                    room.append(blocks.get(timeout=0.5))
                except queue.Empty:
                    pass
            floor = vad.calibrate(room)
            self._set(State.LISTENING, f"play, sing or hum something (room noise {floor:.0f} dB, "
                                       f"starts above {vad.start_threshold_db:.0f} dB)  Ctrl+C to quit")
            # 2) wait for a take
            last_meter = 0.0
            while not self._stop.is_set():
                try:
                    b = blocks.get(timeout=0.5)
                except queue.Empty:
                    continue
                prev = vad.state
                st = vad.feed(b)
                if st == "recording" and prev == "waiting":
                    self._set(State.RECORDING, "recording… (stops after a pause)")
                if st in ("done", "too_short"):
                    if st == "too_short":
                        vad.reset()
                        self._set(State.LISTENING, "too short, still listening")
                        continue
                    break
                if time.time() - last_meter > 0.1:
                    last_meter = time.time()
                    self._meter(vad.level_db, vad.start_threshold_db, len(vad._take) * block / rate)
        if self._stop.is_set():
            return None
        sys.stdout.write("\r\033[K")
        return vad.take(), rate

    def safe_cue(self, name: str):
        # Cues are short (0.2 s) and played blocking; a failing speaker must not stop the agent.
        try:
            self.cue(name)
        except Exception:
            pass

    def _listen_push_to_talk(self, blocks: "queue.Queue[np.ndarray]", rate: int):
        self._set(State.LISTENING, "press Enter to start recording")
        input()
        while not blocks.empty():
            blocks.get_nowait()
        self._set(State.RECORDING, "recording… press Enter to stop")
        done = threading.Event()
        threading.Thread(target=lambda: (input(), done.set()), daemon=True).start()
        take = []
        limit = time.time() + self.vad_settings.max_seconds
        while not done.is_set() and time.time() < limit and not self._stop.is_set():
            try:
                take.append(blocks.get(timeout=0.1))
            except queue.Empty:
                pass
        return (np.concatenate(take) if take else np.zeros(0, np.float32)), rate

    def _meter(self, level_db: float, threshold_db: float, seconds: float):
        width = 30
        pos = int(np.clip((level_db + 70) / 70, 0, 1) * width)
        mark = int(np.clip((threshold_db + 70) / 70, 0, 1) * width)
        bar = "".join("█" if i < pos else ("|" if i == mark else " ") for i in range(width))
        extra = f" {seconds:4.1f}s" if seconds else ""
        sys.stdout.write(f"\r   level [{bar}] {level_db:5.0f} dB{extra}")
        sys.stdout.flush()

    # -- one interaction ---------------------------------------------------------------

    def respond(self, take: tuple[np.ndarray, int] | None) -> Generation:
        # Takes are (audio, rate) inside the agent; Request wants (rate, audio) like Gradio.
        source = None if take is None else (take[1], take[0])
        req = Request(audio=source, strength=self.s.strength, seed=self.s.seed, route=self.s.route, which=self.s.which)
        last = [0.0]

        def progress(frac: float, msg: str = "", preview=None):
            if self._stop.is_set():
                raise Cancelled()
            if time.time() - last[0] > 0.25 or frac >= 1.0:
                last[0] = time.time()
                sys.stdout.write(f"\r\033[K   {int(frac * 100):3d}%  {msg}")
                sys.stdout.flush()

        what = "generating from scratch" if take is None else f"strength {self.s.strength:.2f}"
        self._set(State.THINKING, what)
        gen = self.studio.generate(req, progress=progress)
        sys.stdout.write("\r\033[K")
        return gen

    def interact(self, take: tuple[np.ndarray, int] | None) -> Generation:
        if take is not None:
            y, rate = take
            y = audio.trim_silence(y)
            take = (y, rate)
            self.safe_cue("got_it")
            self._set(State.THINKING, f"got {len(y) / rate:.1f} s of sound")
        gen = self.respond(take)
        folder = self.studio.log(gen, tag="agent")
        summary = self.summary(gen) + (f"  saved {folder}" if folder else "")
        if self.s.echo and gen.input_audio is not None:
            self._set(State.PLAYING, "your take")
            self.play(gen.input_audio, gen.sample_rate)
            time.sleep(0.3)
        self._set(State.PLAYING, summary)
        self.play(gen.output_audio, gen.sample_rate)
        time.sleep(self.s.cooldown_s)
        return gen

    @staticmethod
    def summary(gen: Generation) -> str:
        parts = [gen.model_name]
        if gen.from_scratch:
            parts.append("from scratch")
        else:
            parts.append(f"t0={gen.info.get('t0')}")
        parts.append(f"seed {gen.seed}")
        if gen.faithfulness is not None:
            parts.append(f"chroma similarity {gen.faithfulness:.2f}")
        parts.append(f"{gen.seconds:.1f}s")
        return " · ".join(parts)

    def run(self, once: bool = False):
        try:
            while not self._stop.is_set():
                take = self.listen()
                if take is None:
                    break
                self.interact(take)
                if once:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            self._set(State.IDLE, "bye")


# ---------------------------------------------------------------------------
# Command line (python -m nocturne agent ...)
# ---------------------------------------------------------------------------

def _device(v):
    if v is None:
        return None
    return int(v) if str(v).isdigit() else v


def run_agent(args, studio: Studio) -> int:
    settings = AgentSettings(strength=args.strength, seed=args.seed, route=args.route, which=args.which,
                             echo=args.echo, cues=not args.no_cues, play=not args.no_play,
                             trigger="enter" if args.push_to_talk else "voice",
                             input_device=_device(args.input_device), output_device=_device(args.output_device))
    model = studio.pick(args.which)
    vad = VADSettings(max_seconds=min(args.max_seconds, studio.input_limit(model)), end_silence_s=args.silence)
    agent = Agent(studio, settings, vad)
    print(f"Noise to Nocturne agent · {model.name}")
    if not getattr(model, "is_trained_model", True):
        print("  (no trained model connected: answers come from the stand-in synthesizer, not the diffusion model)")
    if args.scratch:
        agent.interact(None)
    elif args.file:
        y = audio.load_audio(args.file, model.sample_rate)
        agent.interact((y, model.sample_rate))
    else:
        agent.run(once=args.once)
    return 0
