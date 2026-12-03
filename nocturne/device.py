"""The device view: the whole window becomes one instrument that listens, composes and plays.

It is the hands-free agent (agent.py) with a face. The browser records, so it works wherever the page is
open; it notices when you stop playing and sends the take here. Python runs the same Studio.generate
as the Studio view, behind the same lock, and plays the answer on this computer's speaker, or sends
it back to the browser when there is no speaker or the switch is off.

The last HISTORY pieces stay on the device ("Recent"), and are read back from sessions/ when the app
starts, so they survive a restart.

The page talks to DeviceBackend through Gradio server functions: device_start, device_poll (about four
times a second while the model works), device_stop, device_history, device_play and device_audio.
"""

from __future__ import annotations

import base64
import io
import json
import threading
import time
import uuid
import wave

import gradio as gr
import numpy as np
from PIL import Image

from . import audio
from .engine import Generation, Request, Studio, samplers_of
from .model_api import Cancelled
from .viz import mel_image

DEFAULT_STRENGTH = 0.5   # the Change slider: share of the take replaced by noise, 1 - alpha_bar(t0)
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
        self.preview = None           # latest preview mel from the model
        self.preview_n = 0
        self.result: dict | None = None
        self.error: str | None = None
        self.created = time.time()


class DeviceBackend:
    def __init__(self, studio: Studio, speaker, lock: threading.Lock | None = None, history_size: int = HISTORY):
        self.studio = studio
        self.speaker = speaker
        self.lock = lock or threading.Lock()
        self.jobs: dict[str, _Job] = {}
        self.history_size = history_size
        self.history: list[dict] = []          # newest first: {"public": {...}, "audio": y, "sr": sr}
        self._history_lock = threading.Lock()
        self._load_saved()

    def config(self) -> dict:
        model = self.studio.model
        t0 = [self.studio.describe_strength(i / 100).get("t0") for i in range(101)]
        return {
            "model": model.name,
            "trained": bool(getattr(model, "is_trained_model", True)),
            "guided": bool(getattr(model, "supports_guided", True)),
            "speaker": bool(self.speaker.available),
            "max_seconds": round(min(self.studio.input_limit(model), 12.0) - 0.15, 2),
            "strength": DEFAULT_STRENGTH,
            "t0": [None if v is None else int(v) for v in t0] if any(v is not None for v in t0) else [],
            "T": self.studio.describe_strength(1.0).get("T"),
            "change_words": [list(w) for w in CHANGE_WORDS],
            "scratch_words": SCRATCH_WORDS,
            "samplers": [[k, v] for k, v in samplers_of(model).items()],
            "sampler": self.studio.sampler_choice(model),
            "sampler_help": getattr(model, "sampler_help", "") or "",
            "history_size": self.history_size,
        }

    # -- server functions ---------------------------------------------------------------

    def start(self, data) -> dict:
        data = data if isinstance(data, dict) else {}
        model = self.studio.model
        take = None
        if data.get("pcm"):
            try:
                rate = int(data.get("rate") or 0)
                if not 8000 <= rate <= 192000:
                    raise ValueError(rate)
                raw = base64.b64decode(data["pcm"])
                y = np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
            except Exception:
                return {"error": "bad_audio", "message": "The recording could not be read."}
            y_in, _ = self.studio.load_input((rate, y[: int(rate * 13)]))
            if y_in is None:
                return {"error": "quiet", "message": QUIET}
            take = (model.sample_rate, y_in)
        try:
            strength = float(np.clip(float(data.get("strength", DEFAULT_STRENGTH)), 0.0, 1.0)) if take else 1.0
        except (TypeError, ValueError):
            strength = DEFAULT_STRENGTH
        job = _Job()
        self._remember(job)
        sampler = data.get("sampler")
        sampler = sampler if sampler in samplers_of(model) else None      # unknown key: the default
        request = Request(audio=take, strength=strength, seed=None, route="direct", which="model",
                          sampler=sampler)
        on_computer = bool(data.get("speaker")) and self.speaker.available
        threading.Thread(target=self._run, args=(job, request, on_computer), daemon=True).start()
        picture = picture_url(self.studio.picture(take[1], model)) if take else None
        return {"job": job.id, "picture": picture, "waiting": self.lock.locked()}

    def poll(self, data) -> dict:
        data = data if isinstance(data, dict) else {}
        job_id = str(data.get("job"))
        job = self.jobs.get(job_id)
        if job is None:
            return {"job": job_id, "state": "error", "error": "That request is gone. Please try again."}
        out = {"job": job.id, "state": job.state, "fraction": round(job.fraction, 3)}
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
        self.speaker.stop()
        return {"ok": True}

    def recent(self, data=None) -> list[dict]:
        with self._history_lock:
            return [e["public"] for e in self.history]

    def play(self, data) -> dict:
        """Play a kept piece on this computer's speaker."""
        entry = self._find(data)
        if entry is None or not self.speaker.available:
            return {"ok": False}
        self.speaker.play(entry["audio"], entry["sr"])
        return {"ok": True}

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
              note, when) -> dict:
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
        }
        with self._history_lock:
            self.history.insert(0, {"public": public, "audio": y, "sr": int(sr)})
            del self.history[self.history_size:]
        return public

    def _keep_generation(self, gen: Generation) -> dict:
        return self._keep(gen.output_audio, gen.sample_rate, gen.output_mel, seed=gen.seed, seconds=gen.seconds,
                          match=gen.faithfulness, scratch=gen.from_scratch, strength=gen.strength,
                          t0=gen.info.get("t0"), sampler=gen.info.get("sampler") or gen.sampler,
                          note=gen.info.get("note"), when=time.time())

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
                found.append((path, meta, y, self.studio.picture(y, model)))
            except Exception as exc:  # a damaged folder should not stop the app
                print(f"[device] skipped {path.name}: {exc}")
        for path, meta, y, mel in reversed(found):                  # oldest first, so the newest ends up first
            info = meta.get("info") or {}
            self._keep(y, model.sample_rate, mel, seed=meta.get("seed"), seconds=meta.get("seconds"),
                       match=meta.get("faithfulness"), scratch=meta.get("from_scratch", True),
                       strength=meta.get("strength"), t0=info.get("t0"),
                       sampler=info.get("sampler") or meta.get("sampler"), note=info.get("note"),
                       when=(path / "output.wav").stat().st_mtime)

    # -- the work -------------------------------------------------------------------------

    def _remember(self, job: _Job):
        self.jobs[job.id] = job
        for old in sorted(self.jobs.values(), key=lambda j: j.created)[:-8]:
            self.jobs.pop(old.id, None)

    def _run(self, job: _Job, request: Request, on_computer: bool):
        def progress(fraction: float, message: str = "", preview=None):
            if job.cancel.is_set():
                raise Cancelled()
            job.fraction = max(job.fraction, min(float(fraction), 1.0))
            if preview is not None:
                job.preview, job.preview_n = preview, job.preview_n + 1

        try:
            with self.lock:
                if job.cancel.is_set():
                    raise Cancelled()
                job.state = "working"
                gen = self.studio.generate(request, progress)
            self.studio.log(gen, tag="device")
            played = on_computer and self.speaker.available
            if played:
                self.speaker.play(gen.output_audio, gen.sample_rate)
            public = self._keep_generation(gen)
            job.result = {**public, "on_computer": played,
                          "audio": None if played else wav_url(gen.output_audio, gen.sample_rate)}
            job.state = "done"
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

    def device_play(data):
        return backend.play(data)

    def device_audio(data):
        return backend.audio_of(data)

    return gr.HTML(value="", html_template=DEVICE_HTML, js_on_load=DEVICE_JS, apply_default_css=False,
                   config=backend.config(), elem_id="nn-device",
                   server_functions=[device_start, device_poll, device_stop, device_history, device_play,
                                     device_audio])


DEVICE_HTML = """
<div class="dv" data-state="idle">
 <div class="dv-panel">
  <i class="dv-screw tl"></i><i class="dv-screw tr"></i><i class="dv-screw bl"></i><i class="dv-screw br"></i>
  <header class="dv-top">
    <div class="dv-brand">
      <span class="dv-mark">Noise to Nocturne</span>
      <span class="dv-plate"><b>Model</b><span class="dv-model"></span></span>
    </div>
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
      <div class="dv-keywrap">
        <span class="dv-led dv-new-led"></span>
        <button class="dv-key dv-big-key dv-new" type="button" aria-label="Something new"></button>
        <span class="dv-silk">Something<br>new</span>
      </div>
    </div>
    <div class="dv-knobwrap">
      <span class="dv-silk">Recent</span>
      <div class="dv-dial">
        <div class="dv-dots"></div>
        <div class="dv-knob" role="slider" tabindex="0" aria-label="Recent pieces" aria-valuemin="1"
             aria-valuemax="1" aria-valuenow="1"><span class="dv-knob-cap"></span><i class="dv-knob-mark"></i></div>
        <span class="dv-knob-shine"></span>
      </div>
      <div class="dv-dial-ends"><span class="dv-silk dv-silk-dim">New</span><span class="dv-silk dv-silk-dim">Old</span></div>
    </div>
  </section>

  <div class="dv-bottom">
    <div class="dv-switches">
      <div class="dv-sw dv-samp"></div>
      <div class="dv-sw">
        <span class="dv-silk">Hands-free</span>
        <label class="dv-sw-body"><span class="dv-sw-pos">Off</span><input type="checkbox" class="dv-hands"
          aria-label="Hands-free"><span class="dv-sw-track"><span class="dv-sw-knob"></span></span><span class="dv-sw-pos">On</span></label>
      </div>
      <div class="dv-sw dv-spk-wrap">
        <span class="dv-silk">Play on</span>
        <label class="dv-sw-body"><span class="dv-sw-pos">Browser</span><input type="checkbox" class="dv-spk"
          aria-label="Play on this computer's speaker"><span class="dv-sw-track"><span class="dv-sw-knob"></span></span><span class="dv-sw-pos">Computer</span></label>
      </div>
    </div>
    <button class="dv-key dv-key-sm dv-studio" type="button">Open the Studio</button>
  </div>
 </div>
</div>
"""

DEVICE_JS = r"""
(() => {
  const root = element.querySelector('.dv');
  if (!root || root.dataset.ready) return;
  root.dataset.ready = '1';
  const cfg = Object.assign({model: '', trained: true, guided: true, speaker: false, max_seconds: 11.7,
    strength: 0.5, t0: [], T: null, change_words: [], scratch_words: '', samplers: [], sampler: null,
    sampler_help: '', history_size: 10}, props.config || {});
  const $ = (s) => root.querySelector(s);
  const orb = $('.dv-orb'), iconEl = $('.dv-icon'), ringEl = $('.dv-ring');
  const statusL = $('.dv-status-l'), statusR = $('.dv-status-r'), sayEl = $('.dv-say'), factsEl = $('.dv-facts');
  const reel = $('.dv-reel'), head = $('.dv-head'), emptyEl = $('.dv-empty');
  const canvas = $('.dv-live canvas'), sketch = $('.dv-live img'), tag = $('.dv-tag');
  const playKey = $('.dv-playkey'), playLed = $('.dv-play-led'), newBtn = $('.dv-new'), newLed = $('.dv-new-led');
  const fader = $('.dv-fader'), range = $('.dv-range'), rangeVal = $('.dv-range-val'), tEl = $('.dv-t');
  const wordsEl = $('.dv-words'), knob = $('.dv-knob'), dial = $('.dv-dial'), dotsEl = $('.dv-dots');
  const hands = $('.dv-hands'), spk = $('.dv-spk'), fullBtn = $('.dv-full'), micLed = $('.dv-mic-led');
  const SILENCE = 1.6, PREROLL = 0.35, MIN_HEARD = 0.25, LEDS = 40;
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
    spark: svg('<path d="M8 1.5c.4 3 1.6 5.2 6.5 6.5-4.9 1.3-6.1 3.5-6.5 6.5-.4-3-1.6-5.2-6.5-6.5C6.4 6.7 7.6 4.5 8 1.5z"></path>'),
  };
  const ORB_LABEL = {idle: 'Listen', waiting: 'Start recording now', listening: 'Stop recording',
                     thinking: 'Cancel', playing: 'Stop playing'};

  let state = 'idle', job = null, seen = 0, thinkingWords = '', frac = 0, scratchJob = false, waitingStudio = false;
  let items = [], sel = 0, playing = null, playStart = 0, invite = false;     // kept pieces, newest first
  const samplers = cfg.samplers || [];
  let sampler = cfg.sampler || (samplers[0] && samplers[0][0]) || null;
  let mic = null, rec = null, level = -90, levels = [], raf = 0, lastPush = 0, smooth = 0;
  let playTimer = 0, player = null, drag = null, wheelAcc = 0;
  const slides = new Map(), leds = [];

  // ---- setup -----------------------------------------------------------------------------
  const modelEl = $('.dv-model');
  modelEl.textContent = cfg.trained ? cfg.model : 'demo sound, no trained model loaded';
  modelEl.classList.toggle('demo', !cfg.trained);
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
  const ticks = $('.dv-ticks');
  for (let i = 0; i <= 10; i++) {
    const t = document.createElement('i');
    if (i % 5 === 0) t.className = 'big';
    t.style.left = (i * 10) + '%';
    ticks.appendChild(t);
  }
  newBtn.innerHTML = ICON.spark;
  $('.dv-hint').textContent = TOUCH ? 'tap to start' : 'or press space';
  range.value = String(cfg.strength);
  if (!cfg.guided) root.querySelectorAll('.dv-change').forEach((el) => { el.style.display = 'none'; });
  showStrength();
  buildSampler();
  spk.checked = !!cfg.speaker;
  if (!cfg.speaker) $('.dv-spk-wrap').style.display = 'none';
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
    root.dataset.state = s;
    iconEl.innerHTML = (s === 'listening' || s === 'playing') ? ICON.stop : s === 'thinking' ? ICON.cancel : ICON.mic;
    orb.setAttribute('aria-label', ORB_LABEL[s]);
    micLed.classList.toggle('on', s === 'waiting' || s === 'listening');
    const meter = (x) => x === 'waiting' || x === 'listening';
    if (meter(s) && !meter(was)) { levels = []; hideSketch(); clearCanvas(); }
    if (s !== 'playing') head.classList.remove('on');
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
  function elapsed() {
    if (!playing) return 0;
    const t = player ? player.currentTime : (performance.now() - playStart) / 1000;
    return Math.max(0, Math.min(playing.duration, t || 0));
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
    if (p.seconds !== null && p.seconds !== undefined) parts.push('made in ' + Number(p.seconds).toFixed(1) + ' s');
    return parts;
  }

  // ---- what the panel shows --------------------------------------------------------------
  function refresh() { updateStatus(); renderKeys(); renderDial(); renderFacts(); placeSlides(false); }
  function setText(el, text) { if (el.textContent !== text) el.textContent = text; }
  function updateStatus() {
    const p = cur(), pos = items.length ? 'Recent ' + (sel + 1) + ' / ' + items.length : '';
    let l = '', r = '';
    if (state === 'idle') { l = pos; r = items.length > 1 ? 'Turn Recent to browse' : ''; }
    else if (state === 'waiting') { l = '● Hands-free, listening'; r = pos; }
    else if (state === 'listening') { l = '● Recording'; r = rec ? fmt(Math.floor(rec.len)) : '0:00'; }
    else if (state === 'thinking') {
      l = waitingStudio ? 'Waiting for the Studio' : scratchJob ? 'Writing' : 'Composing';
      r = Math.round(100 * frac) + '%';
    } else if (state === 'playing' && playing) {
      l = '▶ Playing' + (pos ? ' · ' + (sel + 1) + ' / ' + items.length : '');
      r = fmt(elapsed()) + ' / ' + fmt(playing.duration);
    }
    setText(statusL, l);
    setText(statusR, r);
  }
  function renderKeys() {
    const p = cur(), on = !!(playing && p && playing.id === p.id), can = !!p && !busy();
    playKey.innerHTML = on ? ICON.stop : ICON.play;
    playKey.classList.toggle('down', on);
    playKey.setAttribute('aria-label', on ? 'Stop' : p ? 'Play the piece on screen' : 'Nothing to play yet');
    playLed.classList.toggle('on', on);
    playLed.classList.toggle('ready', !on && can);
    playLed.classList.toggle('pulse', !on && can && invite);
    newLed.classList.toggle('on', state === 'thinking' && scratchJob);
    newBtn.classList.toggle('down', state === 'thinking' && scratchJob);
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
  function sweep(d) {
    head.style.transition = 'none';
    head.style.left = '0px';
    head.classList.add('on');
    void head.offsetWidth;
    head.style.transition = 'left ' + d + 's linear';
    head.style.left = 'calc(100% - 2px)';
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
    } else if (state === 'playing' && playing) {
      const n = Math.min(LEDS, Math.round(elapsed() / Math.max(0.1, playing.duration) * LEDS));
      for (let i = 0; i < n; i++) lit[i] = 1;
      if (n < LEDS) lit[n] = 2;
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
  async function openMic() {
    if (mic) return mic;
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const e = new Error('insecure'); e.name = 'Insecure'; throw e;
    }
    const stream = await navigator.mediaDevices.getUserMedia(
      {audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: false}});
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = new Ctx();
    if (ctx.state === 'suspended') await ctx.resume();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(2048, 1, 1);
    const sink = ctx.createGain();
    sink.gain.value = 0;
    src.connect(proc); proc.connect(sink); sink.connect(ctx.destination);
    mic = {stream, ctx, src, proc, sink, rate: ctx.sampleRate, floor: -58};
    proc.onaudioprocess = (e) => onAudio(e.inputBuffer.getChannelData(0));
    return mic;
  }
  function closeMic() {
    if (!mic) return;
    const m = mic; mic = null;
    m.proc.onaudioprocess = null;
    try { m.src.disconnect(); m.proc.disconnect(); m.sink.disconnect(); } catch (e) {}
    m.stream.getTracks().forEach((t) => t.stop());
    m.ctx.close().catch(() => {});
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
    return {started, pre: [], preLen: 0, chunks: [], len: 0, heard: 0, quiet: 0, run: 0, peak: -90,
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
    if (loud) { rec.heard += dt; rec.quiet = 0; } else { rec.quiet += dt; }
    if (rec.heard >= MIN_HEARD && rec.quiet >= SILENCE) finishTake('silence');
    else if (rec.len >= cfg.max_seconds) finishTake('max');
  }
  function beginTake() {
    rec.started = true; rec.chunks = rec.pre; rec.len = rec.preLen; rec.calib = 1;
    setState('listening', 'Listening… I’ll stop when you do.');
  }
  async function startListening() {
    try { await openMic(); } catch (e) { return micError(e); }
    rec = newRec(true);
    setState('listening', 'Listening… I’ll stop when you do.');
  }
  async function startWaiting(words) {
    try { await openMic(); } catch (e) { return micError(e); }
    rec = newRec(false);
    setState('waiting', words || 'Go ahead, I’m listening.');
  }
  function pauseListening() {
    rec = null;
    if (!hands.checked) closeMic();
  }
  function quietTake() {
    if (hands.checked) startWaiting('I didn’t catch that. Go again whenever you’re ready.');
    else setState('idle', 'I didn’t catch anything. Try again a little louder or closer.', true);
  }
  function finishTake(why) {
    if (!rec || !mic) return;
    const r = rec, rate = mic.rate;
    pauseListening();
    let total = r.chunks.reduce((n, c) => n + c.length, 0);
    if (why === 'silence') total = Math.max(0, total - Math.floor(Math.max(0, r.quiet - 0.35) * rate));
    if (!r.started || r.peak < -52 || total < 0.3 * rate) return quietTake();
    const y = new Float32Array(total);
    let o = 0;
    for (const c of r.chunks) {
      if (o >= total) break;
      const n = Math.min(c.length, total - o);
      y.set(c.subarray(0, n), o); o += n;
    }
    compose(toBase64(y), rate);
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
  async function compose(pcm, rate) {
    stopPlayback();
    invite = false;
    scratchJob = !pcm || Number(range.value) >= 1;
    thinkingWords = scratchJob ? 'Writing something new…' : 'Turning that into piano…';
    frac = 0; waitingStudio = false;
    hideSketch(); clearCanvas();
    setState('thinking', thinkingWords);
    let r;
    try {
      r = await server.device_start({pcm: pcm || null, rate: rate || 0, strength: pcm ? Number(range.value) : 1,
                                     speaker: !!(spk.checked && cfg.speaker), sampler});
    } catch (e) { return failed(e); }
    if (!r || r.error) return (r && r.error === 'quiet') ? quietTake() : failed(r && r.message);
    job = r.job; seen = 0;
    if (r.picture) showSketch(r.picture, 'your take');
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
      frac = Math.max(frac, r.fraction || 0);
      const wasWaiting = waitingStudio;
      waitingStudio = r.state === 'waiting';
      if (wasWaiting && !waitingStudio) say(thinkingWords);
      if (r.preview) { showSketch(r.preview, 'sketch'); seen = r.preview_n; }
      updateStatus();
      setTimeout(() => poll(id), 250);
    } else if (r.state === 'done') {
      job = null; frac = 1;
      const piece = r.result;
      items = [piece].concat(items.filter((x) => x.id !== piece.id)).slice(0, N);
      sel = 0;
      setKnob(knobAngle(0), true);
      playPiece(piece, {fresh: true, alreadyOnComputer: !!piece.on_computer});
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

  // ---- playing -----------------------------------------------------------------------------
  function togglePlay(p) {
    if (!p || busy()) return;
    if (playing && playing.id === p.id) stopAndRest();
    else playPiece(p);
  }
  async function playPiece(p, opts) {
    opts = opts || {};
    if (!p || (!opts.fresh && busy())) return;          // a press during a take or a run does nothing
    stopPlayback();
    if (rec) pauseListening();
    const i = items.findIndex((x) => x.id === p.id);
    if (i >= 0 && i !== sel) { sel = i; setKnob(knobAngle(sel), true); }
    playing = p; invite = false;
    playStart = performance.now();
    const words = p.note || (opts.fresh ? (p.scratch ? 'Here’s something new.' : 'Here it is on piano.')
                                        : (p.scratch ? 'Something new' : 'Your take on piano') + ', from ' + ago(p.when) + '.');
    setState('playing', words);
    sweep(p.duration);
    const onComputer = !!opts.alreadyOnComputer || (!opts.fresh && !!(spk.checked && cfg.speaker));
    if (onComputer) {
      if (!opts.alreadyOnComputer) {
        let ok = false;
        try { ok = (await server.device_play({id: p.id})).ok; } catch (e) {}
        if (!ok) { stopPlayback(); setState('idle', 'That piece is no longer on this computer.', true); return; }
      }
      if (playing !== p) return;
      playStart = performance.now();
      playTimer = setTimeout(endPlayback, (p.duration + 0.4) * 1000);
      return;
    }
    let url = p.audio;
    if (!url) {
      try { url = (await server.device_audio({id: p.id})).audio; } catch (e) {}
      if (url) p.audio = url;
    }
    if (playing !== p) return;                          // stopped while loading
    if (!url) { stopPlayback(); setState('idle', 'That piece is no longer available.', true); return; }
    player = new Audio(url);
    player.onended = endPlayback;
    player.play().catch(() => { endPlayback(); say('The browser blocked the sound. Press PLAY.'); });
  }
  function endPlayback() {
    const was = playing;
    clearTimeout(playTimer); playTimer = 0;
    if (player) player.onended = null;
    player = null;
    playing = null;
    head.classList.remove('on');
    invite = !!was;
    if (state !== 'playing') { refresh(); return; }
    if (hands.checked) startWaiting('Your turn. Or press PLAY to hear it again.');
    else setState('idle', 'Press PLAY to hear it again, or play me something else.');
  }
  function stopPlayback() {
    const was = playing;
    clearTimeout(playTimer); playTimer = 0;
    if (player) { player.onended = null; player.pause(); player = null; }
    head.classList.remove('on');
    if (was) { playing = null; server.device_stop({}); refresh(); }
  }
  function stopAndRest(words) {                          // words: undefined = "Stopped.", null = keep the line
    stopPlayback();
    if (hands.checked) startWaiting(words || undefined);
    else setState('idle', words === null ? undefined : (words || 'Stopped.'));
  }

  // ---- controls --------------------------------------------------------------------------
  orb.addEventListener('click', () => {
    if (state === 'idle') { if (cfg.guided) startListening(); else compose(null); }
    else if (state === 'waiting') { if (rec) beginTake(); }
    else if (state === 'listening') finishTake('tap');
    else if (state === 'thinking') cancelJob();
    else if (state === 'playing') stopAndRest();
  });
  playKey.addEventListener('click', () => togglePlay(cur()));
  newBtn.addEventListener('click', () => {
    if (busy()) return;
    if (rec) pauseListening();
    compose(null);
  });
  range.addEventListener('input', showStrength);
  hands.addEventListener('change', () => {
    if (hands.checked) { if (state === 'idle') startWaiting(); }
    else if (state === 'waiting') { pauseListening(); setState('idle', IDLE_WORDS); }
  });
  function angleAt(e) {
    const r = knob.getBoundingClientRect();
    return Math.atan2(e.clientX - (r.left + r.width / 2), (r.top + r.height / 2) - e.clientY) * 180 / Math.PI;
  }
  knob.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    knob.focus({preventScroll: true});
    try { knob.setPointerCapture(e.pointerId); } catch (err) {}
    drag = {last: angleAt(e), rot: knobAngle(sel), x: e.clientX, y: e.clientY, moved: false};
    knob.classList.add('turning');
  });
  knob.addEventListener('pointermove', (e) => {
    if (!drag) return;
    if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 4) drag.moved = true;
    const a = angleAt(e);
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
  $('.dv-studio').addEventListener('click', () => {
    hands.checked = false;
    if (state === 'waiting' || state === 'listening') { rec = null; setState('idle', IDLE_WORDS); }
    closeMic();
    stopPlayback();
    if (state === 'playing') setState('idle', IDLE_WORDS);
    if (document.fullscreenElement && document.exitFullscreen) document.exitFullscreen();
    document.body.classList.add('nn-studio-mode');
    window.scrollTo(0, 0);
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
})();
"""
