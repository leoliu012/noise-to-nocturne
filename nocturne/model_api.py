"""The interface between generative models and the application (GUI and agent).

A model implements PianoModel (guide: docs/INTEGRATION.md; skeleton: docs/model_template.py).
Everything else in this package (recording, the strength slider, playback,
spectrogram pictures, the speaker agent, saving results) only calls the methods
below, so a model can change without changes to the application.

    recording (mono float32 at model.sample_rate) or None
          |  strength in [0, 1], seed
          v
    model.generate(...)  ->  ModelOutput(audio, mel, info)

Two ways to hand a model to the app:
  * in Python or a Colab cell:   nocturne.app.launch(model=MyModel(...))
  * from the command line:       python -m nocturne gui --model my_module:load_model --checkpoint ckpt.pt
    where my_module.load_model(checkpoint=..., device=...) returns a PianoModel.
"""

from __future__ import annotations

import importlib
import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np


class Cancelled(Exception):
    """Raised by the progress callback when the user presses Stop. Let it propagate."""


# progress(fraction_done, message, preview_mel)
#   fraction_done: 0..1
#   message:       short text for the status line, e.g. "step t = 412"
#   preview_mel:   optional (n_mels, frames) array in [-1, 1], e.g. the current guess of x0;
#                  the GUI draws it so people can watch the piano appear out of the noise.
# The callback may raise Cancelled.
ProgressFn = Callable[[float, str, Optional[np.ndarray]], None]


@dataclass
class ModelOutput:
    audio: np.ndarray                       # mono float32 at the model's sample_rate
    mel: np.ndarray | None = None           # (n_mels, frames) in [-1, 1], shown in the GUI if given
    info: dict[str, Any] = field(default_factory=dict)
    # info keys the GUI knows how to show (all optional):
    #   "t0", "T", "alpha_bar_t0", "from_scratch", "network_evaluations", "vocoder", "note"
    # anything else is shown as-is in the details table.


class PianoModel(ABC):
    """What the GUI and the agent need from a trained model (diffusion model or baseline)."""

    #: shown in the GUI header and in saved metadata
    name: str = "Piano model"
    #: sample rate of the audio passed to generate() and returned by it
    sample_rate: int = 22050
    #: longer recordings are cut to this length before generate() is called (None: no limit)
    max_input_seconds: float | None = 12.0
    #: False for models that only generate from scratch (e.g. the GMM baseline)
    supports_guided: bool = True
    #: False only for the app's stand-in; the GUI then warns that output is not from a trained model
    is_trained_model: bool = True
    #: optional ways to run the model, {key: label}; the first is the default. When there is more than
    #: one, the GUI shows a switch. When not empty, generate() is called with sampler=<key>.
    samplers: dict[str, str] = {}
    #: optional one-line explanation shown under the switch
    sampler_help: str = ""

    @abstractmethod
    def generate(self, recording: np.ndarray | None, strength: float, seed: int,
                 progress: ProgressFn | None = None) -> ModelOutput:
        """Make one piano clip.

        recording  mono float32 at self.sample_rate, already cut to max_input_seconds,
                   or None for generation from scratch (Function 1).
        strength   0..1, the share of the recording's signal power replaced by noise,
                   1 - alpha_bar(t0). 1 means generation from scratch.
        seed       the same seed and inputs must give the same output.
        progress   call it now and then; it raises Cancelled if the user pressed Stop.
        A model with `samplers` also receives sampler=<key> as a keyword argument.
        """

    # -- optional: makes the GUI more informative ------------------------------------

    def describe_strength(self, strength: float) -> dict[str, Any]:
        """Numbers shown next to the slider, e.g. {"t0": 496, "T": 1000, "alpha_bar": 0.5}."""
        return {}

    def to_mel(self, audio: np.ndarray) -> np.ndarray | None:
        """The model's own mel-spectrogram of some audio, (n_mels, frames) in [-1, 1].

        If not implemented, the GUI draws input spectrograms with nocturne.audio.display_mel,
        which uses the proposal's Table 2 settings.
        """
        return None


def load_model(spec: str, checkpoint: str | None = None, device: str | None = None, **kwargs) -> PianoModel:
    """'package.module:factory' -> factory(checkpoint=..., device=..., **kwargs).

    The factory can be a PianoModel subclass or a function returning one. Only the
    keyword arguments it accepts are passed.
    """
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"--model expects 'module:name', got {spec!r}")
    obj: Any = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    offered = {"checkpoint": checkpoint, "device": device, **kwargs}
    try:
        params = inspect.signature(obj).parameters
        takes_all = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        call_kwargs = {k: v for k, v in offered.items() if v is not None and (takes_all or k in params)}
    except (TypeError, ValueError):
        call_kwargs = {k: v for k, v in offered.items() if v is not None}
    model = obj(**call_kwargs)
    check_model(model)
    return model


def check_model(model: Any) -> None:
    """Fail early, with a clear message, if an object cannot be used as a PianoModel."""
    if not callable(getattr(model, "generate", None)):
        raise TypeError(f"{type(model).__name__} has no generate(recording, strength, seed, progress) method")
    if not isinstance(getattr(model, "sample_rate", None), (int, np.integer)):
        raise TypeError(f"{type(model).__name__}.sample_rate must be an int")
