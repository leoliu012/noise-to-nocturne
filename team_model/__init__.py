"""The model team's v6 latent diffusion model, wrapped as a PianoModel for the app.

    python -m nocturne gui --model team_model:load --checkpoint models/v6
"""

from .adapter import LatentDiffusionPiano, load

__all__ = ["LatentDiffusionPiano", "load"]
