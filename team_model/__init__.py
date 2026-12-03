"""The project's latent diffusion model (Mel-VAE and latent U-Net, design version 6) as a PianoModel.

    python -m nocturne gui --model team_model:load --checkpoint models/v6
"""

from .adapter import LatentDiffusionPiano, load

__all__ = ["LatentDiffusionPiano", "load"]
