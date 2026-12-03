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
  <header class="dv-top">
    <div><span class="dv-mark">Noise to Nocturne</span><span class="dv-model"></span></div>
    <button class="dv-link dv-full" type="button">Full screen</button>
  </header>
  <main class="dv-stage">
    <button class="dv-orb" type="button" aria-label="Listen">
      <span class="dv-halo"></span>
      <svg class="dv-ring" viewBox="0 0 200 200" aria-hidden="true">
        <circle class="dv-track" cx="100" cy="100" r="92"></circle>
        <circle class="dv-arc" cx="100" cy="100" r="92"></circle>
      </svg>
      <span class="dv-disc"><span class="dv-big">Listen</span><span class="dv-small">tap or press space</span></span>
    </button>
    <p class="dv-say" aria-live="polite"></p>
    <div class="dv-screen">
      <canvas></canvas>
      <img alt="">
      <span class="dv-head"></span>
      <span class="dv-tag"></span>
      <span class="dv-empty">Your take and the piano will show up here</span>
    </div>
    <div class="dv-play">
      <button class="dv-playbtn" type="button"></button>
      <span class="dv-facts"></span>
    </div>
    <div class="dv-controls">
      <span class="dv-seg-label dv-change">How much to change it</span>
      <div class="dv-fader dv-change">
        <input class="dv-range" type="range" min="0" max="1" step="0.01" value="0.5" aria-label="How much to change it">
        <div class="dv-ends"><span>Stay close</span><span>All new</span></div>
      </div>
      <span class="dv-readout dv-change"><b class="dv-range-val">0.50</b><small class="dv-t"></small></span>
      <button class="dv-new" type="button">Something new</button>
    </div>
    <div class="dv-words dv-change"></div>
    <div class="dv-shelf">
      <span class="dv-shelf-label">Recent</span>
      <div class="dv-shelf-list"></div>
    </div>
  </main>
  <div class="dv-bottom">
    <div class="dv-left"><button class="dv-link dv-studio" type="button">Open the Studio</button></div>
    <div class="dv-right">
      <div class="dv-samp"><span class="dv-seg-label">Sampler</span><div class="dv-seg dv-seg-small" role="radiogroup" aria-label="Sampler"></div></div>
      <div class="dv-switches">
        <label class="dv-switch"><input type="checkbox" class="dv-hands"> Hands-free</label>
        <label class="dv-switch dv-spk-wrap"><input type="checkbox" class="dv-spk"> Computer speaker</label>
      </div>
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
  const orb = $('.dv-orb'), big = $('.dv-big'), small = $('.dv-small'), sayEl = $('.dv-say');
  const arc = $('.dv-arc'), screen = $('.dv-screen');
  const canvas = $('.dv-screen canvas'), pic = $('.dv-screen img'), tag = $('.dv-tag'), head = $('.dv-head');
  const playRow = $('.dv-play'), playBtn = $('.dv-playbtn'), factsEl = $('.dv-facts'), newBtn = $('.dv-new');
  const range = $('.dv-range'), rangeVal = $('.dv-range-val'), tEl = $('.dv-t'), wordsEl = $('.dv-words');
  const shelfList = $('.dv-shelf-list'), sampSeg = $('.dv-samp .dv-seg');
  const hands = $('.dv-hands'), spk = $('.dv-spk'), fullBtn = $('.dv-full');
  const ARC = 578, SILENCE = 1.6, PREROLL = 0.35, MIN_HEARD = 0.25;
  const IDLE_WORDS = cfg.guided ? 'Play me a few notes, hum or whistle. I’ll answer on piano.'
                                : 'This model only writes new pieces. Tap to hear one.';
  const TOUCH = window.matchMedia && window.matchMedia('(hover: none)').matches;
  const TEXT = {idle: ['Listen', TOUCH ? 'tap to start' : 'tap or press space'], waiting: ['Ready', 'just start playing'],
    listening: [null, 'tap to stop'], thinking: [null, 'tap to cancel'], playing: ['Playing', 'tap to stop']};
  const ICON_PLAY = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 2.6v10.8L13.2 8z"></path></svg>';
  const ICON_STOP = '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="3.5" y="3.5" width="9" height="9" rx="1.6"></rect></svg>';

  let state = 'idle', job = null, seen = 0, thinkingWords = '';
  let items = [], current = null, playing = null;       // kept pieces (newest first), the one on show, the one playing
  const samplers = cfg.samplers || [];
  let sampler = cfg.sampler || (samplers[0] && samplers[0][0]) || null;
  let mic = null, rec = null, level = -90, levels = [], raf = 0, lastPush = 0;
  let playTimer = 0, player = null;

  // ---- setup -----------------------------------------------------------------------------
  const modelEl = $('.dv-model');
  modelEl.textContent = cfg.trained ? cfg.model : 'demo sound: no trained model loaded';
  modelEl.classList.toggle('demo', !cfg.trained);
  range.value = String(cfg.strength);
  if (!cfg.guided) root.querySelectorAll('.dv-change').forEach((el) => { el.style.display = 'none'; });
  showStrength();
  if (samplers.length > 1) {
    sampSeg.innerHTML = samplers.map((m) => '<button type="button" role="radio" data-sampler="' + esc(m[0]) + '">' + esc(m[1]) + '</button>').join('');
    if (cfg.sampler_help) $('.dv-samp').title = cfg.sampler_help;
  } else {
    $('.dv-samp').style.display = 'none';
  }
  markSampler();
  spk.checked = !!cfg.speaker;
  if (!cfg.speaker) $('.dv-spk-wrap').style.display = 'none';
  setState('idle', IDLE_WORDS);
  renderCurrent();
  renderShelf();
  server.device_history({}).then((list) => {
    if (!Array.isArray(list) || !list.length || items.length) return;
    items = list;
    current = items[0];
    renderCurrent();
    renderShelf();
    if (state === 'idle') showPic(current.picture, 'piano');
  }).catch(() => {});
  setInterval(() => { if (items.length) renderShelf(); }, 30000);    // keeps "3 min ago" current

  function esc(v) {
    return String(v).replace(/[&<>"']/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  }
  function t0Of(v) {
    const t = cfg.t0 && cfg.t0[Math.round(v * 100)];
    return (t === null || t === undefined) ? null : t;
  }
  function showStrength() {
    const v = Number(range.value);
    range.style.setProperty('--v', (100 * v).toFixed(1) + '%');
    rangeVal.textContent = v.toFixed(2);
    const t = t0Of(v);
    tEl.textContent = t === null ? '' : 't₀ = ' + t + (cfg.T ? ' of ' + cfg.T : '');
    const w = (cfg.change_words || []).find((x) => v <= x[0]);
    wordsEl.textContent = v >= 1 ? cfg.scratch_words : (w ? w[1] : '');
  }
  function markSampler() {
    sampSeg.querySelectorAll('button').forEach((b) => {
      const on = b.dataset.sampler === sampler;
      b.classList.toggle('on', on);
      b.setAttribute('aria-checked', on ? 'true' : 'false');
    });
  }
  function say(words, err) { sayEl.textContent = words || ''; sayEl.classList.toggle('err', !!err); }
  function setState(s, words, err) {
    state = s;
    root.dataset.state = s;
    const t = TEXT[s];
    if (t[0] !== null) big.textContent = t[0];
    small.textContent = t[1];
    if (words !== undefined) say(words, err);
    newBtn.disabled = (s === 'listening' || s === 'thinking');
    if (s === 'waiting' || s === 'listening') startMeter();
    if (s === 'idle') { if (current && current.picture) showPic(current.picture, 'piano'); else clearScreen(); }
  }
  function fmt(sec) {
    const s = Math.max(0, Math.round(sec));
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
  function setArc(f) { arc.style.strokeDashoffset = String(ARC * (1 - Math.max(0, Math.min(1, f)))); }

  // ---- screen ----------------------------------------------------------------------------
  function clearCanvas() {
    const g = canvas.getContext('2d');
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, canvas.width, canvas.height);
  }
  function showPic(url, label) {
    if (!url) return;
    pic.src = url;
    pic.classList.add('on');
    screen.classList.add('has');
    tag.textContent = label || '';
    clearCanvas();
  }
  function clearScreen() {
    pic.classList.remove('on');
    head.classList.remove('on');
    screen.classList.remove('has');
    tag.textContent = '';
    clearCanvas();
  }
  function sweep(d) {
    head.style.transition = 'none';
    head.style.left = '0px';
    head.classList.add('on');
    void head.offsetWidth;
    head.style.transition = 'left ' + d + 's linear';
    head.style.left = 'calc(100% - 2px)';
  }
  function startMeter() {
    if (raf) return;
    levels = [];
    pic.classList.remove('on');
    head.classList.remove('on');
    screen.classList.add('has');
    const loop = (now) => {
      raf = 0;
      if (state !== 'waiting' && state !== 'listening') { orb.style.setProperty('--lvl', '0'); return; }
      draw(now);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
  }
  function draw(now) {
    const norm = Math.max(0, Math.min(1, (level + 62) / 48));
    orb.style.setProperty('--lvl', norm.toFixed(3));
    tag.textContent = state === 'listening' ? 'your take' : '';
    if (state === 'listening' && rec) big.textContent = fmt(Math.floor(rec.len));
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
    g.fillStyle = state === 'listening' ? 'rgba(255,128,108,0.9)' : 'rgba(95,211,141,0.5)';
    for (let i = 0; i < levels.length; i++) {
      const bh = Math.max(2, levels[i] * (h - 22));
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
    else if (name === 'NotFoundError') words = 'No microphone found. Plug one in, or tap “Something new”.';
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
    const scratch = !pcm || Number(range.value) >= 1;
    thinkingWords = scratch ? 'Writing something new…' : 'Turning that into piano…';
    setState('thinking', thinkingWords);
    big.textContent = '0%';
    setArc(0);
    clearScreen();
    let r;
    try {
      r = await server.device_start({pcm: pcm || null, rate: rate || 0, strength: pcm ? Number(range.value) : 1,
                                     speaker: !!(spk.checked && cfg.speaker), sampler});
    } catch (e) { return failed(e); }
    if (!r || r.error) return (r && r.error === 'quiet') ? quietTake() : failed(r && r.message);
    job = r.job; seen = 0;
    if (r.picture) showPic(r.picture, 'your take');
    if (r.waiting) say('Waiting for the Studio to finish…');
    poll(job);
  }
  async function poll(id) {
    if (id !== job) return;
    let r;
    try { r = await server.device_poll({job: id, seen}); } catch (e) { if (id === job) failed(e); return; }
    if (id !== job) return;
    if (r.state === 'waiting' || r.state === 'working') {
      big.textContent = Math.round(100 * (r.fraction || 0)) + '%';
      setArc(r.fraction || 0);
      say(r.state === 'waiting' ? 'Waiting for the Studio to finish…' : thinkingWords);
      if (r.preview) { showPic(r.preview, 'sketch'); seen = r.preview_n; }
      setTimeout(() => poll(id), 250);
    } else if (r.state === 'done') {
      job = null;
      setArc(1);
      const piece = r.result;
      items = [piece].concat(items.filter((x) => x.id !== piece.id)).slice(0, cfg.history_size);
      playPiece(piece, {fresh: true, alreadyOnComputer: !!piece.on_computer});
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

  // ---- playing and the kept pieces ---------------------------------------------------------
  function describe(p) {
    const parts = [p.scratch ? 'something new' : 'your take, change ' + Number(p.strength).toFixed(2) +
                   (p.t0 !== null && p.t0 !== undefined ? ' (t₀ = ' + p.t0 + ')' : '')];
    if (p.seed !== null && p.seed !== undefined) parts.push('seed ' + p.seed);
    if (p.match !== null && p.match !== undefined) parts.push('note match ' + Number(p.match).toFixed(2));
    if (p.sampler && samplers.length > 1) parts.push(String(p.sampler).toLowerCase() + ' sampler');
    if (p.seconds !== null && p.seconds !== undefined) parts.push('made in ' + Number(p.seconds).toFixed(1) + ' s');
    return parts;
  }
  function renderCurrent() {
    playRow.classList.toggle('on', !!current);
    if (!current) return;
    const isPlaying = !!(playing && playing.id === current.id);
    playBtn.innerHTML = isPlaying ? ICON_STOP + '<span>Stop</span>'
                                  : ICON_PLAY + '<span>' + (current.played ? 'Play again' : 'Play') + '</span>';
    playBtn.classList.toggle('playing', isPlaying);
    playBtn.setAttribute('aria-label', isPlaying ? 'Stop' : 'Play the piece on screen');
    factsEl.textContent = describe(current).join('  ·  ');
  }
  function renderShelf() {
    if (!items.length) {
      shelfList.innerHTML = '<span class="dv-shelf-empty">Your last ' + cfg.history_size + ' pieces will be kept here.</span>';
      return;
    }
    shelfList.innerHTML = items.map((p) => {
      const cls = ['dv-card'];
      const isPlaying = !!(playing && playing.id === p.id);
      if (current && current.id === p.id) cls.push('cur');
      if (isPlaying) cls.push('playing');
      return '<button type="button" class="' + cls.join(' ') + '" data-id="' + esc(p.id) + '" title="' +
        esc(describe(p).join(', ')) + '"><span class="dv-thumb">' + (p.picture ? '<img alt="" src="' + p.picture + '">' : '') +
        '<i>' + (isPlaying ? ICON_STOP : ICON_PLAY) + '</i></span><span class="dv-card-text"><b>' +
        (p.scratch ? 'Something new' : 'Your take') + ' · ' + fmt(p.duration) + '</b><small>' + esc(ago(p.when)) +
        '</small></span></button>';
    }).join('');
  }
  function refresh() { renderCurrent(); renderShelf(); }
  async function playPiece(p, opts) {
    opts = opts || {};
    if (!opts.fresh && (state === 'listening' || state === 'thinking')) return;   // a tap during a take or a run
    stopPlayback();
    if (rec) pauseListening();
    current = p; playing = p; p.played = true;
    showPic(p.picture, 'piano');
    const words = p.note || (opts.fresh ? (p.scratch ? 'Here’s something new.' : 'Here it is on piano.')
                                        : (p.scratch ? 'Something new' : 'Your take on piano') + ', from ' + ago(p.when) + '.');
    setState('playing', words);
    refresh();
    sweep(p.duration);
    const onComputer = !!opts.alreadyOnComputer || (!opts.fresh && !!(spk.checked && cfg.speaker));
    if (onComputer) {
      if (!opts.alreadyOnComputer) {
        let ok = false;
        try { ok = (await server.device_play({id: p.id})).ok; } catch (e) {}
        if (!ok) { stopPlayback(); setState('idle', 'That piece is no longer on this computer.', true); return; }
      }
      if (playing !== p) return;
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
    player.play().catch(() => { endPlayback(); say('The browser blocked the sound. Press Play.'); });
  }
  function endPlayback() {
    clearTimeout(playTimer); playTimer = 0;
    if (player) player.onended = null;
    player = null;
    playing = null;
    head.classList.remove('on');
    refresh();
    if (state !== 'playing') return;
    if (hands.checked) startWaiting('Your turn.');
    else setState('idle', 'Play me something else, or hear it again.');
  }
  function stopPlayback() {
    const was = playing;
    clearTimeout(playTimer); playTimer = 0;
    if (player) { player.onended = null; player.pause(); player = null; }
    head.classList.remove('on');
    if (was) { playing = null; server.device_stop({}); refresh(); }
  }
  function stopAndRest(words) {
    stopPlayback();
    if (hands.checked) startWaiting(); else setState('idle', words || 'Stopped.');
  }

  // ---- controls --------------------------------------------------------------------------
  orb.addEventListener('click', () => {
    if (state === 'idle') { if (cfg.guided) startListening(); else compose(null); }
    else if (state === 'waiting') { if (rec) beginTake(); }
    else if (state === 'listening') finishTake('tap');
    else if (state === 'thinking') cancelJob();
    else if (state === 'playing') stopAndRest();
  });
  playBtn.addEventListener('click', () => {
    if (!current) return;
    if (playing && playing.id === current.id) stopAndRest();
    else playPiece(current);
  });
  shelfList.addEventListener('click', (e) => {
    const b = e.target.closest('.dv-card');
    if (!b || state === 'listening' || state === 'thinking') return;
    const p = items.find((x) => x.id === b.dataset.id);
    if (!p) return;
    if (playing && playing.id === p.id) stopAndRest();
    else playPiece(p);
  });
  newBtn.addEventListener('click', () => {
    if (state === 'listening' || state === 'thinking') return;
    if (rec) pauseListening();
    compose(null);
  });
  sampSeg.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    sampler = b.dataset.sampler;
    markSampler();
  });
  range.addEventListener('input', showStrength);
  hands.addEventListener('change', () => {
    if (hands.checked) { if (state === 'idle') startWaiting(); }
    else if (state === 'waiting') { pauseListening(); setState('idle', IDLE_WORDS); }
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
    if (t && t.closest && t.closest('input, textarea, select, button, [contenteditable="true"]')) return;
    e.preventDefault();
    orb.click();
  });
})();
"""
