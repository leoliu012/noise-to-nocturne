"""Noise to Nocturne: the interactive application and embodied agent for piano diffusion (07-380, Fall 2026).

Generative models connect through one interface, nocturne.model_api.PianoModel; this package provides
everything around it:

  model_api  the PianoModel interface, and load_model for --model module:factory
  engine     Studio: one request in (recording, strength, seed), one generation out; shared by GUI and agent
  app        the Gradio application and its Studio view
  device     the Device view
  theme      the visual theme
  agent      the embodied agent: listens on the microphone, plays the piano on the speaker
  standin    a placeholder PianoModel for running the application without model weights
  melody     pYIN pitch tracking and a simple synthesizer (melody route, examples, placeholder)
  audio      loading recordings, loudness, display spectrograms, chroma similarity
  samples    folder of precomputed samples
  viz        spectrogram pictures
  cli        python -m nocturne {gui, agent, devices}
"""

from .model_api import Cancelled, ModelOutput, PianoModel, load_model

__all__ = ["PianoModel", "ModelOutput", "Cancelled", "load_model"]
__version__ = "0.1.0"
