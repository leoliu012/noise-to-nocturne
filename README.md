# Noise to Nocturne: GUI and speaker agent

07-380 AI & ML II (Fall 2026) group project: generating solo piano audio with mel-spectrogram diffusion.
This repository is the user-facing part (GUI, UX, and the embodied agent: a computer that listens and
plays the generated piano on its speaker). The diffusion model, the GMM baseline and the vocoder are
built by the rest of the team and plug in through one interface, `PianoModel`
(see [docs/INTEGRATION.md](docs/INTEGRATION.md)).

Until the trained model is connected, a clearly labelled **stand-in** (pitch tracking plus a simple
synthesizer, nothing learned) lets everything run end to end.

## What it does

* **GUI** (Gradio, runs locally or in Colab), following proposal Section 11:
  * record or upload any sound, or skip it to generate from scratch;
  * strength slider from "stay close to my recording" to "generate from scratch", with the starting
    step t₀ shown live and preset buttons for the experiment's noise levels;
  * seed field (every result reports its seed, so it can be repeated);
  * input and output side by side, both mel-spectrograms, a live preview while the model works, and a
    Stop button;
  * optional "hum or whistle" route: pYIN pitch tracking into a clean sine rendering first;
  * chroma similarity between input and output (live readout of the faithfulness measure);
  * Compare tab (model vs GMM baseline from the same seed), Precomputed samples tab;
  * every result is saved under `sessions/` (input, output, metadata), so the team's takes can join
    the experiment's input set.
* **Agent** (`python -m nocturne agent`): hands-free loop. It measures the room's noise, starts
  recording when someone plays or hums, stops after a pause, generates, and plays the piano on the
  speaker. The microphone is closed while the speaker plays, so it never hears itself. Short chimes
  tell people when it listens and when it got the take.

## Install

```bash
conda create -p ./.venv python=3.12 -y      # or: python3.12 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python examples/make_examples.py  # synthetic example inputs
```

Phone recordings in M4A need ffmpeg (`brew install ffmpeg`); WAV, FLAC, OGG and MP3 work without it.
On macOS the first microphone use asks for permission for the terminal app.

## Run

```bash
./.venv/bin/python -m nocturne gui                         # opens http://127.0.0.1:7860
./.venv/bin/python -m nocturne agent --strength 0.5 --echo  # listen, think, play (Ctrl+C to quit)
./.venv/bin/python -m nocturne agent --file examples/twinkle_rough.wav   # no microphone needed
./.venv/bin/python -m nocturne devices                      # microphones and speakers
```

With the trained model (the team's module that returns a `PianoModel`):

```bash
./.venv/bin/python -m nocturne gui   --model team_model:load --checkpoint ckpt/ema.pt
./.venv/bin/python -m nocturne agent --model team_model:load --checkpoint ckpt/ema.pt --strength 0.5
```

Useful agent options: `--push-to-talk` (Enter starts and stops a take, for noisy rooms), `--route melody`
(for humming), `--seed 7`, `--input-device` / `--output-device`, `--no-cues`, `--scratch`.
`python -m nocturne agent --help` lists everything.

In Colab, see [notebooks/gui_colab.ipynb](notebooks/gui_colab.ipynb): it pulls this code and calls
`launch(model=..., share=True)`. The agent needs a real microphone and speaker, so it runs on a laptop,
which is why the final notebook links to it (the spec allows embodied-agent code via a link).

## Layout

```
nocturne/
  model_api.py   PianoModel interface + load_model("module:factory")   <- the model team's entry point
  engine.py      Studio: take + strength + seed -> generation (shared by GUI and agent)
  app.py         Gradio GUI
  agent.py       voice activity detection, chimes, the listen / think / play loop
  standin.py     placeholder model (not the diffusion model)
  melody.py      pYIN note tracking, simple synthesizer
  audio.py       loading, loudness, display spectrograms, chroma similarity
  samples.py     precomputed samples folder
  viz.py         spectrogram pictures
  cli.py         python -m nocturne {gui, agent, devices}
docs/            INTEGRATION.md (for the model team), model_template.py, GUIDE_zh.md
examples/        make_examples.py and the synthetic example inputs
notebooks/       gui_colab.ipynb
tests/           pytest suite (no audio hardware needed)
```

## Tests

```bash
./.venv/bin/python -m pytest -q
```
