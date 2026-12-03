"""Gradio GUI around one audio-in, audio-out flow (proposal Section 11).

Studio tab
  1  Your sound   record or upload any sound (or leave it empty to generate from scratch)
  2  Freedom      strength slider: "stay close to my recording" ... "generate from scratch";
                  seed field; optional melody-first route for humming
  3  Result       your sound and the generated piano side by side, both spectrograms,
                  live preview while the model works, numbers (t0, seed, chroma similarity)
Compare tab       model and GMM baseline from the same seed, side by side
Samples tab       precomputed samples for instant playback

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
from .engine import Generation, Request, Studio
from .model_api import Cancelled, PianoModel
from .viz import mel_image

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
STRENGTH_PRESETS = [0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0]   # 1 - alpha_bar of the experiment grid, plus scratch
ROUTE_CHOICES = [("Use the sound as it is", "direct"), ("Hum or whistle: track the melody first", "melody")]

CSS = """
.nn-header {padding: 18px 22px; border-radius: 14px; color: #f4f1ff;
  background: radial-gradient(circle at 15% 20%, #3b2a7a 0%, #1b1640 45%, #0d0b1f 100%);}
.nn-header h1 {margin: 0; font-size: 26px; letter-spacing: .2px; color: #fff;}
.nn-header p {margin: 4px 0 0; opacity: .82;}
.nn-pill {display: inline-block; margin-top: 10px; padding: 3px 10px; border-radius: 999px; font-size: 12.5px;}
.nn-ok {background: rgba(80, 200, 140, .18); color: #aef0cd; border: 1px solid rgba(80, 200, 140, .45);}
.nn-warn {background: rgba(255, 176, 32, .16); color: #ffd58a; border: 1px solid rgba(255, 176, 32, .5);}
.nn-step {font-weight: 600; font-size: 15px; margin: 2px 0 6px;}
.nn-scale {display: flex; justify-content: space-between; font-size: 12px; opacity: .75; margin-top: -6px;}
.nn-readout {font-size: 13.5px; line-height: 1.45; padding: 8px 10px; border-radius: 10px;
  background: var(--block-background-fill); border: 1px solid var(--border-color-primary);}
.nn-readout b {font-variant-numeric: tabular-nums;}
.nn-bar {height: 6px; border-radius: 3px; margin-top: 6px; position: relative;
  background: linear-gradient(90deg, #8fb6ff, #5b3cc4 60%, #1b1640);}
.nn-bar i {position: absolute; top: -4px; width: 3px; height: 14px; border-radius: 2px; background: #ff6b5b;}
.nn-status {font-size: 13.5px; padding: 8px 10px; border-radius: 10px; min-height: 22px;
  border: 1px solid var(--border-color-primary); background: var(--block-background-fill);}
.nn-progress {height: 5px; border-radius: 3px; background: var(--border-color-primary); margin-top: 6px; overflow: hidden;}
.nn-progress span {display: block; height: 100%; background: #5b3cc4; transition: width .2s;}
.nn-details table {width: 100%; border-collapse: collapse; font-size: 13.5px;}
.nn-details td {padding: 4px 6px; border-bottom: 1px solid var(--border-color-primary); vertical-align: top;}
.nn-details td:first-child {opacity: .7; width: 42%;}
.nn-warnbox {padding: 8px 10px; border-radius: 10px; font-size: 13px; margin-bottom: 8px;
  background: rgba(255, 176, 32, .12); border: 1px solid rgba(255, 176, 32, .5);}
.nn-presets button {min-width: 0 !important; padding: 4px 6px !important; font-size: 12.5px !important;}
.nn-mel img {image-rendering: auto; border-radius: 8px;}
#nn-generate {font-size: 16px;}
"""


# ---------------------------------------------------------------------------
# Speaker on the machine that runs the app (the embodied agent, inside the GUI)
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

def header_html(studio: Studio) -> str:
    m = studio.model
    if getattr(m, "is_trained_model", True):
        pill = f'<span class="nn-pill nn-ok">● {html.escape(m.name)}</span>'
    else:
        pill = ('<span class="nn-pill nn-warn">● Stand-in mode: no trained model connected. '
                'Results are synthesized placeholders, not diffusion output.</span>')
    extra = ""
    if studio.baseline is not None:
        extra = f' <span class="nn-pill nn-ok">● {html.escape(studio.baseline.name)}</span>'
    return (f'<div class="nn-header"><h1>Noise to Nocturne</h1>'
            f'<p>Record any sound, choose how much freedom the model gets, and hear it come back as piano.</p>'
            f'{pill}{extra}</div>')


def strength_html(studio: Studio, strength: float, has_input: bool = True) -> str:
    s = float(strength)
    d = studio.describe_strength(s)
    marker = f'<div class="nn-bar"><i style="left: calc({s * 100:.1f}% - 1px)"></i></div>'
    if not has_input:
        return ('<div class="nn-readout">No recording yet: the model will <b>generate from scratch</b> '
                '(start from pure noise, t<sub>0</sub> = T).' + marker + "</div>")
    if s >= 1.0:
        text = ("<b>Generate from scratch.</b> All of the recording is replaced by noise, so it has no influence"
                + (f" (t<sub>0</sub> = T = {d['T']})." if "T" in d else "."))
    else:
        text = f"Noise replaces <b>{s:.0%}</b> of the recording's signal power; <b>{1 - s:.0%}</b> is kept."
        if "t0" in d:
            text += f"<br>Starting step <b>t<sub>0</sub> = {d['t0']}</b>" + (f" of {d['T']}" if "T" in d else "") + "."
        if s < 0.3:
            text += " The output stays close to your recording, flaws included."
        elif s > 0.8:
            text += " The output sounds more like real piano but forgets more of your recording."
    return f'<div class="nn-readout">{text}{marker}</div>'


def status_html(message: str, fraction: float | None = None) -> str:
    bar = ""
    if fraction is not None:
        bar = f'<div class="nn-progress"><span style="width:{max(0.0, min(1.0, fraction)) * 100:.0f}%"></span></div>'
    return f'<div class="nn-status">{html.escape(message)}{bar}</div>'


def details_html(gen: Generation, saved: Path | None = None) -> str:
    rows: list[tuple[str, str]] = []
    rows.append(("Model", html.escape(gen.model_name)))
    if gen.from_scratch:
        rows.append(("Mode", "Generation from scratch (Function 1)"))
    else:
        mode = "Guided generation (Function 2)"
        if gen.route == "melody":
            mode += ", melody route (pYIN → sine rendering)"
        rows.append(("Mode", mode))
        rows.append(("Strength (1 − ᾱ<sub>t0</sub>)", f"{gen.strength:.2f}"))
    info = dict(gen.info)
    if "t0" in info:
        rows.append(("Starting step t<sub>0</sub>", f"{info.pop('t0')}" + (f" of {info.pop('T')}" if "T" in info else "")))
    if "alpha_bar_t0" in info:
        rows.append(("Kept signal power ᾱ<sub>t0</sub>", f"{float(info.pop('alpha_bar_t0')):.3g}"))
    if "sampler" in info:
        rows.append(("Sampler", html.escape(str(info.pop("sampler")))))
    elif gen.sampler:
        rows.append(("Sampler", html.escape(gen.sampler)))
    rows.append(("Seed", f"<b>{gen.seed}</b> (type it in the seed box to repeat this result)"))
    if gen.faithfulness is not None:
        rows.append(("Chroma similarity to your sound", f"<b>{gen.faithfulness:.2f}</b> (1 = same notes; live readout)"))
    rows.append(("Time", f"{gen.seconds:.1f} s"))
    if gen.input_cut_to:
        rows.append(("Input", f"cut to the first {gen.input_cut_to:.0f} s (the model's limit)"))
    note = info.pop("note", None)
    info.pop("from_scratch", None)
    for k, v in info.items():
        rows.append((html.escape(str(k).replace("_", " ")), html.escape(f"{v:.3g}" if isinstance(v, float) else str(v))))
    if saved:
        rows.append(("Saved to", html.escape(str(saved))))
    warn = ""
    if not gen.is_trained_model:
        warn = ('<div class="nn-warnbox">Stand-in output: synthesized from the tracked melody, not generated by '
                'the diffusion model. Connect the trained model to get real results.</div>')
    if note:
        warn += f'<div class="nn-warnbox">{html.escape(str(note))}</div>'
    body = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
    return f'<div class="nn-details">{warn}<table>{body}</table></div>'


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
        "twinkle_sine.wav": "Sine-wave melody",
        "twinkle_rough.wav": "Rough take (hum + noise)",
        "hummed_melody.wav": "Humming-like voice",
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
            labels.append(p.stem.replace("_", " "))
    return files, labels


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------

def build_app(studio: Studio, speaker: Speaker | None = None) -> gr.Blocks:
    speaker = speaker or Speaker()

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
            raise gr.Error(f"{type(box['error']).__name__}: {box['error']}")
        if box.get("cancelled") or "gen" not in box:
            yield ("cancelled", None)
            return
        gen: Generation = box["gen"]
        saved = studio.log(gen, tag=tag)
        yield ("result", (gen, saved))

    # -- Studio tab handlers ----------------------------------------------------------

    def on_generate(audio_in, route, strength, seed_text, play_on_speaker, sampler_key=None, scratch=False):
        request = Request(audio=None if scratch else audio_in, strength=float(strength),
                          seed=parse_seed(seed_text), route=route, which="model", sampler=sampler_key or None)
        skip = gr.skip()
        busy, idle = gr.update(interactive=False), gr.update(interactive=True)
        speaker.stop()
        # Show the take right away, before the model starts.
        y_in, _ = (None, None) if scratch else studio.load_input(audio_in)
        first_msg = "Generating from scratch…" if y_in is None else "Generating from your sound…"
        yield (gr_audio(y_in, studio.model.sample_rate) if y_in is not None else None,
               mel_image(studio.picture(y_in, studio.model)) if y_in is not None else None,
               None, None, status_html(first_msg, 0.0), "", busy, busy, gr.update(visible=True))
        for kind, payload in run_generation(request, "gui"):
            if kind == "progress":
                fraction, message, preview = payload
                yield (skip, skip, skip, mel_image(preview) if preview is not None else skip,
                       status_html(message or "Working…", fraction), skip, skip, skip, skip)
            elif kind == "cancelled":
                yield (skip, skip, None, None, status_html("Stopped."), "", idle, idle, gr.update(visible=False))
            else:
                gen, saved = payload
                local = bool(play_on_speaker and speaker.available)
                if local:
                    speaker.play(gen.output_audio, gen.sample_rate)
                where = "on this computer's speaker" if local else "below"
                yield (gr_audio(gen.input_audio, gen.sample_rate), mel_image(gen.input_mel),
                       gr.Audio(value=gr_audio(gen.output_audio, gen.sample_rate), autoplay=not local),
                       mel_image(gen.output_mel),
                       status_html(f"Done in {gen.seconds:.1f} s · playing {where}", 1.0),
                       details_html(gen, saved), idle, idle, gr.update(visible=False))

    def on_stop():
        speaker.stop()
        idle = gr.update(interactive=True)
        return status_html("Stopped."), idle, idle, gr.update(visible=False)

    with gr.Blocks(title="Noise to Nocturne") as demo:
        gr.HTML(header_html(studio))

        with gr.Tabs():
            # ------------------------------------------------------------------ Studio
            with gr.Tab("Studio"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        gr.HTML('<div class="nn-step">1 · Your sound <span style="opacity:.6;font-weight:400">'
                                '(optional)</span></div>')
                        audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath",
                                            label="Record or upload: piano, humming, whistling, any sound")
                        route = gr.Radio(ROUTE_CHOICES, value="direct", label="How to use the sound")
                        files, labels = example_files()
                        if files:
                            gr.Examples(files, inputs=[audio_in], example_labels=labels, label="Example sounds")
                    with gr.Column(scale=5):
                        gr.HTML('<div class="nn-step">2 · How much freedom the model gets</div>')
                        strength = gr.Slider(0.0, 1.0, value=0.5, step=0.01, label="Strength",
                                             info="Share of your recording's signal power replaced by noise")
                        gr.HTML('<div class="nn-scale"><span>← stay close to my recording</span>'
                                '<span>generate from scratch →</span></div>')
                        with gr.Row(elem_classes="nn-presets"):
                            preset_buttons = [gr.Button("scratch" if p >= 1 else f"{p:g}", size="sm")
                                              for p in STRENGTH_PRESETS]
                        readout = gr.HTML(strength_html(studio, 0.5, has_input=False))
                        with gr.Row():
                            seed = gr.Textbox(label="Seed", placeholder="empty = random", scale=3, lines=1, max_lines=1)
                            dice = gr.Button("🎲 New seed", scale=1, size="sm")
                        sampler = sampler_radio(studio)
                        play_local = gr.Checkbox(value=speaker.available, visible=speaker.available,
                                                 label="Play the result on this computer's speaker")
                        with gr.Row():
                            go = gr.Button("Generate", variant="primary", elem_id="nn-generate", scale=3)
                            scratch_btn = gr.Button("From scratch", scale=2)
                            stop = gr.Button("Stop", variant="stop", visible=False, scale=1)
                        status = gr.HTML(status_html("Ready."))

                gr.HTML('<div class="nn-step" style="margin-top:10px">3 · Result</div>')
                with gr.Row(equal_height=False):
                    with gr.Column():
                        in_player = gr.Audio(label="Your sound", interactive=False)
                        in_mel = gr.Image(label="Spectrogram the model started from", interactive=False,
                                          height=200, elem_classes="nn-mel", buttons=["download"])
                    with gr.Column():
                        out_player = gr.Audio(label="Generated piano", interactive=False, buttons=["download"])
                        out_mel = gr.Image(label="Generated spectrogram (live while generating)",
                                           interactive=False, height=200, elem_classes="nn-mel", buttons=["download"])
                details = gr.HTML("")

                gen_outputs = [in_player, in_mel, out_player, out_mel, status, details, go, scratch_btn, stop]
                ev1 = go.click(on_generate, [audio_in, route, strength, seed, play_local, sampler], gen_outputs,
                               show_progress="hidden", concurrency_limit=1, concurrency_id="model")
                def on_scratch(audio_value, route_value, strength_value, seed_text, play_value, sampler_value):
                    yield from on_generate(audio_value, route_value, strength_value, seed_text, play_value,
                                           sampler_value, scratch=True)

                ev2 = scratch_btn.click(on_scratch, [audio_in, route, strength, seed, play_local, sampler], gen_outputs,
                                        show_progress="hidden", concurrency_limit=1, concurrency_id="model")
                stop.click(on_stop, None, [status, go, scratch_btn, stop], cancels=[ev1, ev2])

                def update_readout(s, a):
                    return strength_html(studio, s, has_input=a is not None)

                strength.change(update_readout, [strength, audio_in], readout, show_progress="hidden")
                audio_in.change(update_readout, [strength, audio_in], readout, show_progress="hidden")
                for btn, value in zip(preset_buttons, STRENGTH_PRESETS):
                    btn.click(lambda v=value: v, None, strength, show_progress="hidden")
                dice.click(lambda: str(random.randint(0, 99999)), None, seed, show_progress="hidden")

            # ------------------------------------------------------------------ Compare
            with gr.Tab("Compare with baseline"):
                gr.Markdown("Generate from scratch with the **diffusion model** and the **GMM baseline** using the "
                            "same seed, and listen to them side by side (proposal Section 8.1).")
                with gr.Row():
                    cmp_seed = gr.Textbox(label="Seed", placeholder="empty = random", scale=3, lines=1, max_lines=1)
                    cmp_go = gr.Button("Generate both", variant="primary", scale=1)
                cmp_sampler = sampler_radio(studio)
                cmp_status = gr.HTML(status_html("Ready." if studio.baseline else
                                                 "No baseline connected: only the model column will be filled."))
                with gr.Row():
                    with gr.Column():
                        cmp_a = gr.Audio(label=f"Model: {studio.model.name}", interactive=False)
                        cmp_a_mel = gr.Image(interactive=False, height=180, show_label=False, elem_classes="nn-mel")
                    with gr.Column():
                        cmp_b = gr.Audio(label="Baseline" + (f": {studio.baseline.name}" if studio.baseline else ""),
                                         interactive=False)
                        cmp_b_mel = gr.Image(interactive=False, height=180, show_label=False, elem_classes="nn-mel")

                def on_compare(seed_text, sampler_key):
                    seed_value = parse_seed(seed_text)
                    if seed_value is None:
                        seed_value = random.randint(0, 99999)
                    results = {}
                    for which in ["model"] + (["baseline"] if studio.baseline else []):
                        yield (status_html(f"Generating with the {which} (seed {seed_value})…", 0.1 if which == "model" else 0.6),
                               *([gr.skip()] * 4))
                        final = None
                        request = Request(None, 1.0, seed_value, which=which,
                                          sampler=(sampler_key or None) if which == "model" else None)
                        for kind, payload in run_generation(request, f"compare-{which}"):
                            if kind == "result":
                                final = payload[0]
                        results[which] = final
                    a, b = results.get("model"), results.get("baseline")
                    yield (status_html(f"Done · seed {seed_value}", 1.0),
                           gr_audio(a.output_audio, a.sample_rate) if a else None, mel_image(a.output_mel) if a else None,
                           gr_audio(b.output_audio, b.sample_rate) if b else None, mel_image(b.output_mel) if b else None)

                cmp_go.click(on_compare, [cmp_seed, cmp_sampler], [cmp_status, cmp_a, cmp_a_mel, cmp_b, cmp_b_mel],
                             show_progress="hidden", concurrency_limit=1, concurrency_id="model")

            # ------------------------------------------------------------------ Samples
            with gr.Tab("Precomputed samples"):
                bank = studio.bank
                if bank is None or len(bank) == 0:
                    gr.Markdown("No precomputed samples loaded. Generating a clip from scratch takes many network "
                                "evaluations, so the team can prepare samples ahead of time: put WAV files in a "
                                "folder (names starting with `diffusion_`, `baseline_` or `guided_`, or an "
                                "`index.json`, see `nocturne/samples.py`) and start the app with `--samples <folder>`.")
                else:
                    choices = [bank.label(i) for i in bank.items]
                    with gr.Row():
                        pick = gr.Dropdown(choices, value=choices[0], label=f"{len(choices)} samples", scale=4)
                        rnd = gr.Button("🎲 Random", scale=1)
                    with gr.Row():
                        with gr.Column():
                            s_in = gr.Audio(label="Input (guided samples)", interactive=False)
                        with gr.Column():
                            s_out = gr.Audio(label="Sample", interactive=False, autoplay=True)
                    s_mel = gr.Image(interactive=False, height=180, show_label=False, elem_classes="nn-mel")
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

            # ------------------------------------------------------------------ About
            with gr.Tab("How it works"):
                gr.Markdown(ABOUT)

    return demo


ABOUT = """
**Noise to Nocturne** turns any sound into solo piano with a denoising diffusion model trained on
mel-spectrograms of MAESTRO piano recordings (07-380, Fall 2026).

**Two functions, one flow.** With no recording, the model starts from pure Gaussian noise and generates a new
clip from scratch (Function 1). With a recording, noise is added to its spectrogram first, and the model
generates a new version from that point (Function 2, after SDEdit, Meng et al. 2022).

**The strength slider** is the share of the recording's signal power replaced by noise, 1 − ᾱ(t₀), which the model
converts to a starting step t₀. Small values keep your notes, rhythm and also the flaws of the recording. Large values
give the model more freedom: the result sounds more like real piano but follows the recording less. At 1 the recording
has no influence at all: this is generation from scratch. The preset buttons are the noise levels of our experiment.

**Hum or whistle?** The melody route first tracks the pitch of your sound (pYIN, Mauch & Dixon 2014) and renders it
as clean sine tones, which then go to the model instead of the raw recording.

**Chroma similarity** compares the pitch classes of your sound and of the result frame by frame
(1 = the same notes), a live version of the faithfulness measure in our experiment.

**The embodied agent.** The computer listens through its microphone and plays the generated piano on its speaker:
tick "Play the result on this computer's speaker" here, or run the hands-free agent with `python -m nocturne agent`.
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
    launch_kwargs.setdefault("theme", gr.themes.Soft(primary_hue="indigo", secondary_hue="violet"))
    launch_kwargs.setdefault("css", CSS)
    return demo.queue(default_concurrency_limit=4).launch(**launch_kwargs)
