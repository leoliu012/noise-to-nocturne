# Connecting the trained model

The GUI and the speaker agent talk to the model through one small interface,
`nocturne.model_api.PianoModel`. The model team implements it once; nothing else in
the app needs to change when the model, its settings or its vocoder change.

## The interface

```python
from nocturne.model_api import PianoModel, ModelOutput

class MyModel(PianoModel):
    name = "Mel-spectrogram DDPM"   # shown in the GUI
    sample_rate = 22050             # audio in and out
    max_input_seconds = 11.9        # longer takes are cut before generate() is called
    supports_guided = True          # False for the GMM baseline

    def generate(self, recording, strength, seed, progress=None) -> ModelOutput:
        ...
```

| Argument | Meaning |
|---|---|
| `recording` | mono `float32` numpy array at `sample_rate`, already cut to `max_input_seconds`; `None` means generation from scratch (Function 1) |
| `strength` | 0 to 1: the share of the recording's signal power replaced by noise, 1 − ᾱ(t₀) (proposal Section 11). 1 means from scratch |
| `seed` | int. The same seed and inputs must give the same output |
| `progress` | optional `progress(fraction, message, preview_mel)`. Call it every few steps. `preview_mel` can be the current guess of x₀ as an `(n_mels, frames)` array in [−1, 1]; the GUI draws it live. It raises `nocturne.Cancelled` when the user presses Stop, so let that exception propagate |

`ModelOutput(audio, mel=None, info={})`: `audio` is the generated waveform at `sample_rate`.
`mel` is optional (the GUI draws its own picture if missing). `info` is shown in the details
table; the GUI knows `t0`, `T`, `alpha_bar_t0` and `from_scratch`, and shows any other keys as they are.

Optional methods that make the GUI more informative:

* `describe_strength(strength) -> {"t0": 496, "T": 1000, "alpha_bar": 0.5}`: shown next to the slider.
* `to_mel(audio) -> (n_mels, frames)` in [−1, 1]: used to draw the input spectrogram with the model's own settings.

[`model_template.py`](model_template.py) is a skeleton with the four places that need code.

## Handing the model to the app

From the command line, give a `module:name` that returns the model. The app passes
`checkpoint=` and `device=` if the function or class accepts them:

```bash
python -m nocturne gui --model team_model:load --checkpoint ckpt/ema.pt --device mps
python -m nocturne agent --model team_model:load --checkpoint ckpt/ema.pt
python -m nocturne gui --model team_model:load --checkpoint ckpt/ema.pt \
                       --baseline team_baseline:load --baseline-checkpoint ckpt/gmm.npz
```

The module must be importable from the folder you run the command in (a `.py` file, not a notebook cell).
`team_model/` is a worked example: the v6 latent diffusion model, run with
`--model team_model:load --checkpoint models/v6`.

A model that can run in more than one way (for example two samplers) can say so. The GUI then shows a
switch, and `--sampler <key>` picks the default:

```python
class MyModel(PianoModel):
    samplers = {"ddpm": "DDPM, 1000 steps", "ddim": "DDIM, 50 steps"}   # first key = default
    sampler_help = "One line shown under the switch."

    def generate(self, recording, strength, seed, progress=None, sampler="ddpm"):
        ...
```

Models without `samplers` are called exactly as before.

In Python or Colab, pass the objects directly (a class defined in a notebook cell works here):

```python
from nocturne.app import launch
launch(model=my_model, baseline=my_gmm, samples="samples/", share=True)
```

## Precomputed samples

A 12-second clip from scratch takes 1000 network evaluations, so the GUI also plays
precomputed samples. Put WAV files in a folder, named `diffusion_*.wav`, `baseline_*.wav`,
`guided_*.wav`, or describe them in an `index.json` (format in `nocturne/samples.py`), and
start the app with `--samples <folder>`.

## Checking a model without the GUI

```python
from nocturne.engine import Studio, Request
studio = Studio(my_model)
gen = studio.generate(Request("examples/twinkle_rough.wav", strength=0.5, seed=0))
gen.save("check/")   # input.wav, output.wav, meta.json
print(gen.info, gen.faithfulness)
```
