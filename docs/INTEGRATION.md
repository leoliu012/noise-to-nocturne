# Model interface

The application (the GUI and the embodied agent) does not depend on any particular generative model. It
communicates with models through a single interface, `nocturne.model_api.PianoModel`, so a model, its
sampler or its vocoder can change without changes to the application. The project's latent diffusion model
is connected this way in [`team_model/`](../team_model/README.md), which serves as the reference
implementation. This document describes the interface for connecting further models, such as the GMM
baseline.

## The interface

```python
from nocturne.model_api import PianoModel, ModelOutput

class MyModel(PianoModel):
    name = "Mel-spectrogram DDPM"   # shown in the GUI
    sample_rate = 22050             # audio in and out
    max_input_seconds = 11.9        # longer recordings are cut before generate() is called
    supports_guided = True          # False for models that only generate from scratch, such as the GMM baseline

    def generate(self, recording, strength, seed, progress=None) -> ModelOutput:
        ...
```

| Argument | Meaning |
|---|---|
| `recording` | mono `float32` NumPy array at `sample_rate`, already cut to `max_input_seconds`; `None` means generation from scratch (Function 1) |
| `strength` | 0 to 1: the share of the recording's signal power replaced by noise, 1 − ᾱ(t₀). 1 means generation from scratch |
| `seed` | integer; the same seed and inputs must give the same output |
| `progress` | optional `progress(fraction, message, preview_mel)`, to be called every few steps. `preview_mel` can be the current estimate of x₀ as an `(n_mels, frames)` array in [−1, 1], which the GUI draws live. It raises `nocturne.Cancelled` when the user presses Stop; the exception should propagate |

`ModelOutput(audio, mel=None, info={})`: `audio` is the generated waveform at `sample_rate`. `mel` is
optional (the GUI computes its own picture if it is missing). `info` is shown in the details table; the GUI
recognises `t0`, `T`, `alpha_bar_t0` and `from_scratch` and shows any other keys as they are.

Two optional methods make the GUI more informative:

* `describe_strength(strength) -> {"t0": 496, "T": 1000, "alpha_bar": 0.5}`: shown next to the slider.
* `to_mel(audio) -> (n_mels, frames)` in [−1, 1]: used to draw the input spectrogram with the model's own
  settings.

[`model_template.py`](model_template.py) is a skeleton with the four places that need model code.

## Loading a model

From the command line, pass a `module:name` that returns the model. The application passes `checkpoint=`
and `device=` when the function or class accepts them:

```bash
python -m nocturne gui --model my_model:load --checkpoint path/to/weights.pt --device mps
python -m nocturne agent --model my_model:load --checkpoint path/to/weights.pt
python -m nocturne gui --model my_model:load --checkpoint path/to/weights.pt \
                       --baseline my_baseline:load --baseline-checkpoint path/to/gmm.joblib
```

The module must be importable from the working directory (a `.py` file or a package, not a notebook cell).
The latent diffusion model, for example, is started with `--model team_model:load --checkpoint models/v6`.

A model that can run in more than one way, for example with two samplers, can declare it. The GUI then
shows a switch, and `--sampler <key>` selects the default:

```python
class MyModel(PianoModel):
    samplers = {"ddpm": "DDPM, 1000 steps", "ddim": "DDIM, 50 steps"}   # first key = default
    sampler_help = "One line shown under the switch."

    def generate(self, recording, strength, seed, progress=None, sampler="ddpm"):
        ...
```

Models without `samplers` are called without the `sampler` argument.

In Python or Colab, the objects can be passed directly, which also works for a class defined in a notebook
cell:

```python
from nocturne.app import launch
launch(model=my_model, baseline=my_gmm, samples="samples/", share=True)
```

## Precomputed samples

A 12-second clip from scratch takes 1000 network evaluations, so the GUI can also play precomputed samples.
Place WAV files in a folder, named `diffusion_*.wav`, `baseline_*.wav` or `guided_*.wav`, or describe them in
an `index.json` (format in `nocturne/samples.py`), and start the application with `--samples <folder>`.

## Checking a model without the GUI

```python
from nocturne.engine import Studio, Request
studio = Studio(my_model)
gen = studio.generate(Request("examples/twinkle_rough.wav", strength=0.5, seed=0))
gen.save("check/")   # input.wav, output.wav, meta.json
print(gen.info, gen.faithfulness)
```
