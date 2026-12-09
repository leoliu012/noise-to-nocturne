"""The GUI. Two views of the same model:

Device   the whole window is one instrument: tap (or go hands-free), play a few notes, hear piano back
         through the computer's default audio output. Built for full screen. See device.py.
Studio   (open with ?studio after the address) every setting, for experiments: recording or upload, the
         Change slider, seed, sampler, both spectrograms and the numbers; plus Compare (model vs.
         baseline) and Samples when loaded.

Run locally:   python -m nocturne gui [--model module:factory --checkpoint ckpt.pt]
In Colab:      from nocturne.app import launch; launch(model=my_model, share=True)
"""

from __future__ import annotations

import html
import queue
import random
import threading
import time
from pathlib import Path

import gradio as gr
import numpy as np

from . import audio
from .device import CHANGE_WORDS, SCRATCH_WORDS, DeviceBackend, device_panel
from .engine import Generation, Request, Studio
from .model_api import Cancelled, PianoModel
from .theme import CSS, FORCE_DARK_JS, make_theme
from .viz import mel_image

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"

NOTE_MATCH_HELP = ("Chroma similarity: how well the notes over time agree with your recording. "
                   "1 means the same notes.")


# ---------------------------------------------------------------------------
# Speaker on the machine that runs the app (the embodied agent's voice)
# ---------------------------------------------------------------------------

class Speaker:
    def __init__(self):
        self.available = False
        try:
            import sounddevice as sd
            sd.query_devices(kind="output")
            self._sd = sd
            self.available = True
        except Exception:
            self._sd = None

    def play(self, y: np.ndarray, sr: int):
        if not self.available:
            return
        sd = self._sd

        def run():
            try:
                rate = int(sd.query_devices(kind="output")["default_samplerate"])
                sd.stop()
                sd.play(np.clip(audio.resample(y, sr, rate), -1, 1), rate)
            except Exception as exc:  # pragma: no cover - hardware dependent
                print(f"[speaker] could not play: {exc}")

        threading.Thread(target=run, daemon=True).start()

    def stop(self):
        if self.available:
            try:
                self._sd.stop()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Small HTML pieces
# ---------------------------------------------------------------------------

def topbar_html(studio: Studio) -> str:
    m = studio.model
    if getattr(m, "is_trained_model", True):
        model = f'<span class="nn-model"><i></i>{html.escape(m.name)}</span>'
    else:
        model = ('<span class="nn-model demo" title="Answers come from a simple synthesizer, not the diffusion '
                 'model."><i></i>Demo sound: no trained model loaded</span>')
    if studio.baseline is not None:
        model += f'<span class="nn-model"><i></i>Baseline: {html.escape(studio.baseline.name)}</span>'
    return (f'<div class="nn-title"><span class="mark">Noise to Nocturne</span><span class="sub">Studio</span>'
            f'{model}</div>')


def strength_html(studio: Studio, strength: float, has_input: bool = True) -> str:
    """One plain sentence about the Change slider, and the exact numbers underneath."""
    s = float(strength)
    guided = getattr(studio.model, "supports_guided", True)
    if not guided or not has_input or s >= 1.0:
        if not guided:
            text = "This model only makes new pieces, so a recording is not used."
        elif not has_input:
            text = "No recording, so the model makes something new from scratch."
        else:
            text = SCRATCH_WORDS
        d = studio.describe_strength(1.0)
        tech = "starts from pure noise" + (f" at t₀ = {d['T']}" if "T" in d else "")
    else:
        text = next((words for limit, words in CHANGE_WORDS if s <= limit), CHANGE_WORDS[-1][1])
        d = studio.describe_strength(s)
        tech = f"strength {s:.2f}"
        if "t0" in d:
            tech += f" · starts at t₀ = {d['t0']}" + (f" of {d['T']}" if "T" in d else "")
    return f'<div class="nn-readout">{text}<small>{tech}</small></div>'


def status_html(headline: str, fraction: float | None = None, detail: str = "", idle: bool = False) -> str:
    bar = ""
    if fraction is not None:
        bar = f'<div class="nn-progress"><span style="width:{max(0.0, min(1.0, fraction)) * 100:.0f}%"></span></div>'
    small = f"<small>{html.escape(detail)}</small>" if detail else ""
    return f'<div class="nn-status{" idle" if idle else ""}">{html.escape(headline)}{small}{bar}</div>'


def details_html(gen: Generation, saved: Path | None = None) -> str:
    info = dict(gen.info)
    info.pop("from_scratch", None)
    note = info.pop("note", None)
    if gen.from_scratch:
        made = "Scratch"
    else:
        made = "Your melody" if gen.route == "melody" else "Your recording"
    stats: list[tuple[str, str, str]] = [("Made from", made, ""), ("Seed", str(gen.seed), ""),
                                         ("Took", f"{gen.seconds:.1f} s", "")]
    if not gen.from_scratch:
        stats.append(("Change", f"{gen.strength:.2f}", "Share of the recording replaced by noise, 1 − ᾱ(t₀)"))
    if "t0" in info:
        t0, T = info.pop("t0"), info.pop("T", None)
        stats.append(("Start step", f"{t0} of {T}" if T else str(t0), "t₀, where the model starts removing noise"))
    else:
        info.pop("T", None)
    if gen.faithfulness is not None:
        stats.append(("Note match", f"{gen.faithfulness:.2f}", NOTE_MATCH_HELP))
    sampler = info.pop("sampler", None) or gen.sampler
    if sampler:
        stats.append(("Sampler", str(sampler), ""))
    tiles = "".join(f'<div title="{html.escape(tip)}"><span>{html.escape(k)}</span><b>{html.escape(v)}</b></div>'
                    for k, v, tip in stats)

    extra = [("Model", gen.model_name)]
    if gen.input_cut_to:
        extra.append(("Recording", f"cut to the first {gen.input_cut_to:.0f} s, the longest take used"))
    if info.get("sections"):
        extra.append(("Sections", f"{info.pop('sections')} of {float(info.pop('section_seconds', 0)):.1f} s, "
                                  f"crossfaded over {float(info.pop('section_overlap_seconds', 0)):.1f} s"))
    if "alpha_bar_t0" in info:
        extra.append(("Signal kept, ᾱ(t₀)", f"{float(info.pop('alpha_bar_t0')):.3g}"))
    for k, v in info.items():
        extra.append((str(k).replace("_", " ").capitalize(), f"{v:.3g}" if isinstance(v, float) else str(v)))
    rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>" for k, v in extra)

    notes = ""
    if not gen.is_trained_model:
        notes += ('<div class="nn-note">Demo sound: a simple synthesizer played the melody it found. '
                  'Connect the trained model to hear the diffusion model.</div>')
    if note:
        notes += f'<div class="nn-note">{html.escape(str(note))}</div>'
    saved_line = f'<p class="nn-saved">Saved in {html.escape(str(saved))}</p>' if saved else ""
    return (f'{notes}<div class="nn-stats">{tiles}</div>'
            f'<details class="nn-more"><summary>More numbers</summary><table>{rows}</table></details>{saved_line}')


def sampler_radio(studio: Studio) -> gr.Radio:
    """The model's sampler switch; hidden when the model offers no choice."""
    options = dict(getattr(studio.model, "samplers", None) or {})
    return gr.Radio([(label, key) for key, label in options.items()], value=studio.sampler_choice(studio.model),
                    label="Sampler", info=getattr(studio.model, "sampler_help", "") or None,
                    visible=len(options) > 1)


def parse_seed(value) -> int | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def gr_audio(y: np.ndarray | None, sr: int):
    return None if y is None else (int(sr), audio.to_int16(y))


def example_files() -> tuple[list[list[str]], list[str]]:
    names = {
        "twinkle_sine.wav": "Clean melody",
        "twinkle_rough.wav": "Rough hum with noise",
        "hummed_melody.wav": "Humming",
        "claps.wav": "Claps (no pitch)",
    }
    files, labels = [], []
    for name, label in names.items():
        p = EXAMPLES_DIR / name
        if p.exists():
            files.append([str(p)])
            labels.append(label)
    for p in sorted(EXAMPLES_DIR.glob("*.wav")):
        if p.name not in names:
            files.append([str(p)])
            labels.append(p.stem.replace("_", " ").capitalize())
    return files, labels


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------

def build_app(studio: Studio, speaker: Speaker | None = None) -> gr.Blocks:
    speaker = speaker or Speaker()
    model_lock = threading.Lock()   # the device and the Studio never run the model at the same time
    guided = getattr(studio.model, "supports_guided", True)
    limit = studio.input_limit(studio.model)

    def run_generation(request: Request, tag: str):
        """Run studio.generate in a thread and stream (kind, payload) events back."""
        events: "queue.Queue[tuple]" = queue.Queue()
        cancel = threading.Event()
        box: dict = {}

        def progress(fraction: float, message: str = "", preview=None):
            if cancel.is_set():
                raise Cancelled()
            events.put(("progress", float(fraction), str(message), preview))

        def work():
            try:
                with model_lock:
                    box["gen"] = studio.generate(request, progress)
            except Cancelled:
                box["cancelled"] = True
            except Exception as exc:  # shown to the user
                box["error"] = exc
            finally:
                events.put(("done",))

        threading.Thread(target=work, daemon=True).start()
        try:
            done = False
            while not done:
                batch = [events.get()]
                while not events.empty():
                    batch.append(events.get_nowait())
                latest = None
                for ev in batch:
                    if ev[0] == "done":
                        done = True
                    else:
                        latest = (ev[1], ev[2], ev[3] if ev[3] is not None else (latest[2] if latest else None))
                if latest and not done:
                    yield ("progress", latest)
                time.sleep(0.05)
        finally:
            cancel.set()  # also reached when the user presses Stop: the worker stops at its next progress call
        if "error" in box:
            raise gr.Error(f"Something went wrong: {box['error']}")
        if box.get("cancelled") or "gen" not in box:
            yield ("cancelled", None)
            return
        gen: Generation = box["gen"]
        saved = studio.log(gen, tag=tag)
        yield ("result", (gen, saved))

    def idle_buttons(audio_value, strength_value):
        """Main button label and the 'something new instead' button, for the current inputs."""
        has_input = audio_value is not None
        if guided and has_input and float(strength_value) < 1.0:
            return gr.update(value="Turn into piano", visible=True), gr.update(visible=True), gr.update(visible=False)
        return gr.update(value="Make something new", visible=True), gr.update(visible=False), gr.update(visible=False)

    BUSY = (gr.update(visible=False), gr.update(visible=False), gr.update(visible=True))

    # -- Studio handlers --------------------------------------------------------------

    def on_generate(audio_in, hum, strength, seed_text, play_on_speaker, sampler_key=None, scratch=False):
        request = Request(audio=None if scratch else audio_in, strength=float(strength), seed=parse_seed(seed_text),
                          route="melody" if hum else "direct", which="model", sampler=sampler_key or None)
        skip = gr.skip()
        speaker.stop()
        y_in, _ = (None, None) if scratch else studio.load_input(audio_in)
        from_scratch = y_in is None or not guided or float(strength) >= 1.0
        doing = "Writing something new" if from_scratch else "Making piano"
        sr = studio.model.sample_rate
        # Show the take right away, before the model starts.
        yield (gr.update(visible=True), gr.update(visible=y_in is not None),
               gr_audio(y_in, sr), mel_image(studio.picture(y_in, studio.model)) if y_in is not None else None,
               None, None, status_html(f"{doing}…", 0.0), "", *BUSY, gr.update(visible=False), skip)
        for kind, payload in run_generation(request, "studio"):
            if kind == "progress":
                fraction, message, preview = payload
                yield (skip, skip, skip, skip, skip, mel_image(preview) if preview is not None else skip,
                       status_html(f"{doing}… {fraction:.0%}", fraction, message), skip, skip, skip, skip, skip, skip)
            elif kind == "cancelled":
                yield (skip, skip, skip, skip, None, None, status_html("Stopped.", idle=True), "",
                       *idle_buttons(audio_in, strength), skip, skip)
            else:
                gen, saved = payload
                local = bool(play_on_speaker and speaker.available)
                if local:
                    speaker.play(gen.output_audio, gen.sample_rate)
                where = " Playing on this computer's speakers." if local else ""
                has_in = gen.input_audio is not None
                yield (skip, gr.update(visible=has_in),
                       gr_audio(gen.input_audio, gen.sample_rate) if has_in else None,
                       mel_image(gen.input_mel) if has_in else None,
                       gr.Audio(value=gr_audio(gen.output_audio, gen.sample_rate), autoplay=not local),
                       mel_image(gen.output_mel),
                       status_html(f"Done in {gen.seconds:.1f} s.{where}", idle=True),
                       details_html(gen, saved), *idle_buttons(audio_in, strength),
                       gr.update(visible=True), gen.seed)

    def on_stop(audio_value, strength_value):
        speaker.stop()
        return (status_html("Stopped.", idle=True), *idle_buttons(audio_value, strength_value))

    with gr.Blocks(title="Noise to Nocturne") as demo:
        # ---------------------------------------------------------------- Device view
        with gr.Column(elem_id="nn-device-view"):
            device_panel(DeviceBackend(studio, model_lock, check_build=True))

        # ---------------------------------------------------------------- Studio view
        with gr.Column(elem_id="nn-studio-view"):
            with gr.Row(elem_classes="nn-topbar", equal_height=True):
                gr.HTML(topbar_html(studio))
                back = gr.Button("Back to the device", size="sm", elem_id="nn-back", scale=0, min_width=170)

            with gr.Tabs():
                with gr.Tab("Make"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5):
                            gr.HTML('<div class="nn-card-title">Your recording</div>')
                            audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath",
                                                label="Record or upload", visible=guided)
                            gr.HTML(f'<p class="nn-hint">Piano, humming, whistling, anything. Up to '
                                    f'{limit:.0f} seconds. Leave it empty to make something new.</p>'
                                    if guided else '<p class="nn-hint">This model only makes new pieces.</p>')
                            hum = gr.Checkbox(False, label="It's humming or whistling: follow the melody first",
                                              visible=guided)
                            files, labels = example_files()
                            if files and guided:
                                gr.Examples(files, inputs=[audio_in], example_labels=labels, label="Or try one")
                        with gr.Column(scale=5):
                            gr.HTML('<div class="nn-card-title">How much to change it</div>')
                            strength = gr.Slider(0.0, 1.0, value=0.5, step=0.01, label="Change", visible=guided)
                            gr.HTML('<div class="nn-ends"><span>Stay close</span><span>All new</span></div>',
                                    visible=guided)
                            readout = gr.HTML(strength_html(studio, 0.5, has_input=False))
                            with gr.Row():
                                go = gr.Button("Make something new", variant="primary", elem_id="nn-go", scale=3)
                                scratch_btn = gr.Button("Something new instead", scale=2, visible=False)
                                stop = gr.Button("Stop", variant="stop", visible=False, scale=1)
                            status = gr.HTML(status_html("Ready when you are.", idle=True))
                            with gr.Accordion("More settings", open=False) as more:
                                seed = gr.Textbox(label="Seed", placeholder="Empty: a new one each time",
                                                  lines=1, max_lines=1)
                                sampler = sampler_radio(studio)
                                play_local = gr.Checkbox(value=speaker.available, visible=speaker.available,
                                                         label="Play through this computer's speakers")

                    with gr.Column(visible=False) as result_box:
                        with gr.Row(equal_height=False):
                            with gr.Column() as in_col:
                                in_player = gr.Audio(label="Your recording", interactive=False)
                                in_mel = gr.Image(label="What the model heard", interactive=False, height=190,
                                                  elem_classes="nn-mel", buttons=["download"])
                            with gr.Column():
                                out_player = gr.Audio(label="Piano", interactive=False, buttons=["download"])
                                out_mel = gr.Image(label="Piano spectrogram", interactive=False, height=190,
                                                   elem_classes="nn-mel", buttons=["download"])
                        details = gr.HTML("")
                        reuse = gr.Button("Use this seed again", size="sm", visible=False, scale=0)
                    last_seed = gr.State(None)

                    gen_outputs = [result_box, in_col, in_player, in_mel, out_player, out_mel, status, details,
                                   go, scratch_btn, stop, reuse, last_seed]
                    gen_inputs = [audio_in, hum, strength, seed, play_local, sampler]
                    ev1 = go.click(on_generate, gen_inputs, gen_outputs, show_progress="hidden",
                                   concurrency_limit=1, concurrency_id="model")

                    def on_scratch(audio_value, hum_value, strength_value, seed_text, play_value, sampler_value):
                        yield from on_generate(audio_value, hum_value, strength_value, seed_text, play_value,
                                               sampler_value, scratch=True)

                    ev2 = scratch_btn.click(on_scratch, gen_inputs, gen_outputs, show_progress="hidden",
                                            concurrency_limit=1, concurrency_id="model")
                    stop.click(on_stop, [audio_in, strength], [status, go, scratch_btn, stop], cancels=[ev1, ev2])

                    def update_controls(s, a):
                        main, other, _ = idle_buttons(a, s)
                        return strength_html(studio, s, has_input=a is not None), gr.update(value=main["value"]), other

                    strength.change(update_controls, [strength, audio_in], [readout, go, scratch_btn],
                                    show_progress="hidden")
                    audio_in.change(update_controls, [strength, audio_in], [readout, go, scratch_btn],
                                    show_progress="hidden")
                    reuse.click(lambda s: (gr.skip() if s is None else str(s), gr.update(open=True)), last_seed,
                                [seed, more], show_progress="hidden")

                # ------------------------------------------------------------ Compare
                if studio.baseline is not None:
                    with gr.Tab("Compare"):
                        gr.HTML('<p class="nn-hint">Both make something new from the same seed, so the only '
                                'difference you hear is the model.</p>')
                        with gr.Row(equal_height=True):
                            cmp_seed = gr.Textbox(label="Seed", placeholder="Empty: a new one", scale=3,
                                                  lines=1, max_lines=1)
                            cmp_go = gr.Button("Make both", variant="primary", scale=1)
                        cmp_sampler = sampler_radio(studio)
                        cmp_status = gr.HTML(status_html("Ready when you are.", idle=True))
                        with gr.Row():
                            with gr.Column():
                                cmp_a = gr.Audio(label=f"Diffusion model: {studio.model.name}", interactive=False)
                                cmp_a_mel = gr.Image(interactive=False, height=170, show_label=False,
                                                     elem_classes="nn-mel")
                            with gr.Column():
                                cmp_b = gr.Audio(label=f"Baseline: {studio.baseline.name}", interactive=False)
                                cmp_b_mel = gr.Image(interactive=False, height=170, show_label=False,
                                                     elem_classes="nn-mel")

                        def on_compare(seed_text, sampler_key):
                            seed_value = parse_seed(seed_text)
                            if seed_value is None:
                                seed_value = random.randint(0, 99999)
                            results = {}
                            for which, label, start in (("model", "diffusion model", 0.05), ("baseline", "baseline", 0.6)):
                                yield (status_html(f"Making the {label} version (seed {seed_value})…", start),
                                       *([gr.skip()] * 4))
                                request = Request(None, 1.0, seed_value, which=which,
                                                  sampler=(sampler_key or None) if which == "model" else None)
                                final = None
                                for kind, payload in run_generation(request, f"compare-{which}"):
                                    if kind == "result":
                                        final = payload[0]
                                results[which] = final
                            a, b = results.get("model"), results.get("baseline")
                            yield (status_html(f"Done. Seed {seed_value}.", idle=True),
                                   gr_audio(a.output_audio, a.sample_rate) if a else None,
                                   mel_image(a.output_mel) if a else None,
                                   gr_audio(b.output_audio, b.sample_rate) if b else None,
                                   mel_image(b.output_mel) if b else None)

                        cmp_go.click(on_compare, [cmp_seed, cmp_sampler], [cmp_status, cmp_a, cmp_a_mel, cmp_b, cmp_b_mel],
                                     show_progress="hidden", concurrency_limit=1, concurrency_id="model")

                # ------------------------------------------------------------ Samples
                bank = studio.bank
                if bank is not None and len(bank) > 0:
                    with gr.Tab("Samples"):
                        choices = [bank.label(i) for i in bank.items]
                        with gr.Row(equal_height=True):
                            pick = gr.Dropdown(choices, value=choices[0], label=f"{len(choices)} ready-made samples",
                                               scale=4)
                            rnd = gr.Button("Pick one at random", scale=1)
                        with gr.Row():
                            s_in = gr.Audio(label="What it started from", interactive=False)
                            s_out = gr.Audio(label="Sample", interactive=False, autoplay=True)
                        s_mel = gr.Image(interactive=False, height=170, show_label=False, elem_classes="nn-mel")
                        s_meta = gr.JSON(label="Details")

                        def on_pick(label):
                            item = bank.find(label)
                            if item is None:
                                return None, None, None, {}
                            y = audio.load_audio(item["path"], 22050)
                            meta = {k: v for k, v in item.items() if k not in ("path", "input_path")}
                            return (item.get("input_path"), item["path"], mel_image(audio.display_mel(y, 22050)), meta)

                        pick.change(on_pick, pick, [s_in, s_out, s_mel, s_meta])
                        rnd.click(lambda: random.choice(choices), None, pick)

                # ------------------------------------------------------------ About
                with gr.Tab("About"):
                    gr.Markdown(ABOUT, elem_classes="nn-about")

        # Switching views happens in the browser (a class on <body>), so the device keeps its state.
        back.click(None, None, None, js="() => { document.body.classList.remove('nn-studio-mode'); "
                                        "history.replaceState(null, '', location.pathname); }")

    return demo


ABOUT = """
### What this is
Noise to Nocturne turns a short sound into solo piano. It is a diffusion model trained on spectrograms of piano
recordings from the MAESTRO dataset, made for 07-380 (AI & ML II), Fall 2026.

### How it works
**With a recording**, the model first adds noise to the recording's spectrogram, then takes the noise away step by
step, the way it learned to on piano music. What comes out is piano that follows your recording
(the SDEdit method, Meng et al. 2022).

**Without a recording**, it starts from pure noise and writes something new.

**The Change setting** is how much noise goes in first. A little keeps your notes, your rhythm and also your
mistakes. More sounds more like real piano but follows you less. All the way up, nothing of the recording is left.

**Humming or whistling?** Tick the box and the app first finds the melody (pYIN pitch tracking) and plays it as
clean tones; the model works from those instead of the raw sound.

**Note match** compares which notes sound over time in your recording and in the result. 1 means the same notes.

### The device
The device view is the embodied agent: it listens through the microphone, makes the piano, and plays it on this
computer's speakers. Hands-free keeps it going: it waits for you to play, answers, then listens again.
The same agent runs without a screen: `python -m nocturne agent`.
"""


def launch(model: PianoModel | None = None, baseline: PianoModel | None = None, samples: str | None = None,
           sessions_dir: str | None = "sessions", sampler: str | None = None, **launch_kwargs):
    """Start the GUI. In Colab: launch(model=my_model, share=True)."""
    studio = Studio(model, baseline, samples=samples, sessions_dir=sessions_dir, sampler=sampler)
    demo = build_app(studio)
    # Gradio only serves files from the working directory and temp unless told otherwise.
    allowed = list(launch_kwargs.pop("allowed_paths", None) or [])
    allowed += [str(EXAMPLES_DIR)] + ([str(Path(samples).resolve())] if samples else [])
    launch_kwargs["allowed_paths"] = allowed
    launch_kwargs.setdefault("theme", make_theme())
    launch_kwargs.setdefault("css", CSS)
    launch_kwargs.setdefault("js", FORCE_DARK_JS)
    return demo.queue(default_concurrency_limit=4).launch(**launch_kwargs)
