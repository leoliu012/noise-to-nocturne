"""Noise to Nocturne: GUI and speaker agent for mel-spectrogram piano diffusion (07-380, Fall 2026).

The trained model is provided by the model team through one interface,
nocturne.model_api.PianoModel. This package is everything around it:

  model_api  the interface the model implements, and load_model for --model module:factory
  engine     Studio: one request in (take, strength, seed), one generation out; used by GUI and agent
  app        the Gradio GUI (Studio, Compare with baseline, Precomputed samples, How it works)
  agent      the embodied agent: listens on the microphone, plays the piano on the speaker
  standin    a placeholder PianoModel so everything runs before the model is trained
  melody     pYIN pitch tracking and a simple synthesizer (melody route, examples, stand-in)
  audio      loading takes, loudness, display spectrograms, chroma-similarity readout
  samples    folder of precomputed samples
  viz        spectrogram pictures
  cli        python -m nocturne {gui, agent, devices}
"""

from .model_api import Cancelled, ModelOutput, PianoModel, load_model

__all__ = ["PianoModel", "ModelOutput", "Cancelled", "load_model"]
__version__ = "0.1.0"
