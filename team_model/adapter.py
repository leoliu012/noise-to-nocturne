"""Connects the latent diffusion model (design version 6) to the application as a PianoModel.

The networks, the noise schedule, the reverse process and the project decoder are the
training notebook's own code (v6_notebook.py, copied from Train_LatentDiffusion_Colab.ipynb).
This file implements the pipeline around them:

    recording -> level (-20 dBFS RMS, peak 0.99) -> mel exactly as the data notebook makes it
              -> pad to 1024 frames with silence -> Mel-VAE posterior mean -> z0 = (mu - m) / s
              -> q_sample at t0 (from the strength slider) -> reverse_process from t0 to 1
              -> Mel-VAE decode of z * s + m -> cut to the recording's length -> decode_mel

From scratch (no recording, or strength 1) it starts from pure noise at t = 1000, as the
notebook's Function 1 does.

The application samples with x0_clipped: the notebook's update written through x0, with the
predicted clean latent clamped to the range of real latents each step (clip_denoised in the DDPM
and Improved DDPM code). It is identical to the notebook's reverse_process whenever nothing is
clamped, and it is needed for generation from scratch, which otherwise ends in silence or noise
(see team_model/README.md). The notebook's reverse_process stays available to code as
generate(..., sampler="notebook"), for comparisons; the GUI offers no switch. Without the range of
real latents, the model falls back to the notebook's sampler and warns.

    python -m nocturne gui --model team_model:load --checkpoint models/v6
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import librosa
import numpy as np
import torch

from nocturne.model_api import ModelOutput, PianoModel, ProgressFn

from . import v6_notebook as nb

DEFAULT_DIR = Path(os.environ.get("NOCTURNE_V6_DIR", Path(__file__).resolve().parent.parent / "models" / "v6"))

SAMPLERS = {                 # key -> name recorded with every result
    "x0_clipped": "Clipped",
    "notebook": "Original",
}
RANGE_FILE = "latent_range.json"
RANGE_QUANTILE = 0.0005  # per channel, both tails: the clamp keeps the middle 99.9% of real values


def pick_device(device: str | None = None) -> str:
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _paths(checkpoint: str | os.PathLike | None) -> tuple[Path, Path]:
    p = Path(checkpoint) if checkpoint else DEFAULT_DIR
    unet = p if p.is_file() else p / "latent_unet.pt"
    vae = unet.parent / "mel_vae.pt"
    for f in (unet, vae):
        if not f.exists():
            raise FileNotFoundError(
                f"{f} not found. --checkpoint should be the folder with latent_unet.pt and mel_vae.pt "
                f"(the notebook's checkpoints/v6 folder), or the path of latent_unet.pt.")
    return unet, vae


class LatentDiffusionPiano(PianoModel):
    sample_rate = nb.SR
    max_input_seconds = (nb.FRAMES - 1) * nb.HOP / nb.SR   # 11.88 s: one 128 x 1024 crop
    supports_guided = True
    is_trained_model = True

    def __init__(self, checkpoint: str | os.PathLike | None = None, device: str | None = None):
        unet_path, vae_path = _paths(checkpoint)
        self.folder = unet_path.parent
        self.device = pick_device(device)
        # weights_only: tensors, numbers, strings and plain containers only, no code from the files.
        v = torch.load(vae_path, map_location="cpu", weights_only=True)
        u = torch.load(unet_path, map_location="cpu", weights_only=True)
        if u.get("vae_setting") != v.get("setting"):
            raise ValueError(f"latent_unet.pt was trained on {u.get('vae_setting')} latents, "
                             f"but mel_vae.pt is {v.get('setting')}")
        if u.get("schedule", {}) != {"T": nb.T_STEPS, "s": nb.COSINE_S}:
            raise ValueError(f"latent_unet.pt has schedule {u.get('schedule')}, the notebook code uses "
                             f"T = {nb.T_STEPS}, s = {nb.COSINE_S}")
        nb.use(v["config"], self.device)
        self.config = v["config"]
        self.setting = v.get("setting")

        self.vae = nb.MelVAE(**v["hparams"])
        self.vae.load_state_dict(v["model"])          # strict: every weight must fit the notebook's class
        self.unet = nb.LatentUNet(**u["hparams"])
        self.unet.load_state_dict(u["ema"])           # the EMA weights, as the notebook samples with
        self.vae.to(self.device).eval().requires_grad_(False)
        self.unet.to(self.device).eval().requires_grad_(False)
        self.m = v["m"].to(self.device).float()       # (1, c, 1, 1) per-channel mean of training latents
        self.s = v["s"].to(self.device).float()       # global standard deviation
        self.latent_shape = tuple(u["latent_shape"])  # (8, 32, 256)
        self.T = nb.T_STEPS
        self.name = f"Latent diffusion v6 ({u.get('steps', '?')} steps, {v.get('setting')})"
        self.files = {"unet": str(unet_path), "vae": str(vae_path)}

        # The clipped sampler needs the range of real latents; without it the notebook's sampler is used.
        # One sampler is offered, so the GUI shows no switch; the key still goes with every request.
        self.clip_range = latent_range(self.folder, self)
        if self.clip_range is None:
            warnings.warn(f"{RANGE_FILE} not found in {self.folder}: the model falls back to the training "
                          "notebook's sampler, and generation from scratch will give silence or noise. "
                          "Add the file from the release.", stacklevel=2)
        key = "x0_clipped" if self.clip_range is not None else "notebook"
        self.samplers = {key: SAMPLERS[key]}
        self.sampler_help = ""

    # -- slider ------------------------------------------------------------------------

    def t0_for_strength(self, strength: float) -> int:
        # Same rule as the notebook's T0_GRID: the t whose alpha_bar is closest to 1 - strength.
        if strength >= 1.0:
            return self.T
        return int(np.argmin(np.abs(nb.alpha_bar[1:] - (1.0 - strength)))) + 1

    def describe_strength(self, strength: float) -> dict:
        t0 = self.t0_for_strength(strength)
        return {"t0": t0, "T": self.T, "alpha_bar": float(nb.alpha_bar[t0])}

    # -- audio <-> model space -----------------------------------------------------------

    def level(self, audio: np.ndarray) -> np.ndarray:
        """The data notebook's loudness rule (rms_dbfs, peak_limit), applied to the whole take."""
        y = np.asarray(audio, dtype=np.float32)
        rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
        if rms < 1e-8:
            return y
        gain = 10 ** (self.config["rms_dbfs"] / 20) / rms
        peak = float(np.max(np.abs(y)))
        gain = min(gain, self.config["peak_limit"] / max(peak, 1e-8))
        return y * np.float32(gain)

    def to_mel(self, audio: np.ndarray) -> np.ndarray:
        """Normalized mel as in the training data, (128, frames) in [-1, 1].

        Matches the stored evaluation crops to 0.002 dB on average (float16 rounding);
        see tests/test_team_model.py.
        """
        c = self.config
        S = np.abs(librosa.stft(np.asarray(audio, dtype=np.float32), n_fft=c["fft"], hop_length=c["hop"],
                                window=c["window"], center=c["center"], pad_mode=c["pad_mode"]))
        db = 20 * np.log10(np.maximum(nb.filters @ S, 1e-10) / c["fft_ref"])
        lo, hi = c["db_floor"], c["db_ceiling"]
        return (np.clip(db, lo, hi) - lo) / (hi - lo) * 2 - 1

    @torch.no_grad()
    def encode(self, mel: np.ndarray) -> torch.Tensor:
        """Scaled latent z0 of a mel crop, padded with silence to 1024 frames like the notebook's latent cache."""
        x = torch.full((1, 1, nb.MELS, nb.FRAMES), -1.0, device=self.device)
        piece = torch.from_numpy(np.ascontiguousarray(mel[:, : nb.FRAMES], dtype=np.float32)).to(self.device)
        x[0, 0, :, : piece.shape[-1]] = piece
        with torch.autocast(**nb.AMP):
            mu = self.vae.encode(x)[0].float()
        return (mu - self.m) / self.s

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> np.ndarray:
        """Same as the notebook's to_mel: (128, 1024) in [-1, 1]."""
        with torch.autocast(**nb.AMP):
            return self.vae.decode(z * self.s + self.m).float().clamp(-1, 1)[0, 0].cpu().numpy()

    # -- generation ----------------------------------------------------------------------

    def generate(self, recording, strength, seed, progress: ProgressFn | None = None,
                 sampler: str | None = None) -> ModelOutput:
        sampler = sampler or next(iter(self.samplers))      # Clipped when the latent range is known
        usable = [k for k in SAMPLERS if k != "x0_clipped" or self.clip_range is not None]
        if sampler not in usable:
            raise ValueError(f"unknown sampler {sampler!r}; this model can use {usable}")
        started = time.time()
        report = progress or (lambda *a: None)
        seed = int(seed)
        t0 = self.T if recording is None else self.t0_for_strength(float(strength))
        from_scratch = recording is None or t0 >= self.T

        if from_scratch:
            t0, frames = self.T, nb.FRAMES
            gen = torch.Generator(device=self.device).manual_seed(seed)
            z = torch.randn((1, *self.latent_shape), device=self.device, generator=gen)
        else:
            report(0.01, "reading your recording", None)
            mel_in = self.to_mel(self.level(recording))
            frames = min(mel_in.shape[1], nb.FRAMES)
            z0 = self.encode(mel_in)
            gen = torch.Generator(device=self.device).manual_seed(seed)
            noise = torch.randn(z0.shape, device=self.device, generator=gen)
            z = nb.q_sample(z0, torch.tensor([t0], device=self.device), noise)

        if sampler == "x0_clipped":
            lo, hi = self.clip_range
            stepper = _Stepper(self, t0, frames, report, clamp=(lo, hi))
            z = reverse_process_clipped(stepper, z, [t0], seed, lo, hi)
        else:
            stepper = _Stepper(self, t0, frames, report)
            z = nb.reverse_process(stepper, z, [t0], seed)

        report(0.9, "turning the spectrogram into sound", None)
        mel_out = self.decode(z)[:, :frames]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # librosa 1.0 renamed griffinlim's random_state
            audio = nb.decode_mel(mel_out).astype(np.float32)
        if recording is not None:
            audio = audio[: len(recording)]

        return ModelOutput(audio, mel_out, {
            "t0": t0, "T": self.T, "alpha_bar_t0": float(nb.alpha_bar[t0]), "from_scratch": from_scratch,
            "sampler": SAMPLERS[sampler], "network_evaluations": t0, "vocoder": "project decoder (Griffin-Lim + mel refinement)",
            "device": self.device, "model_seconds": round(time.time() - started, 1),
        })


class _Stepper:
    """Stands in for the U-Net inside reverse_process: runs it, reports progress, raises Cancelled on Stop."""

    def __init__(self, owner: LatentDiffusionPiano, t0: int, frames: int, report, clamp=None):
        self.owner, self.t0, self.frames, self.report, self.clamp = owner, t0, frames, report, clamp
        self.done = 0
        self.every = max(1, t0 // 25)  # about 25 preview pictures per run

    def __call__(self, z, t):
        eps = self.owner.unet(z, t)
        self.done += 1
        step = int(t[0])
        preview = None
        ab = float(nb.alpha_bar[step])
        if (self.done % self.every == 0 or step == 1) and ab >= 0.01:
            # Current guess of the clean latent, for the picture only; sampling itself is untouched.
            x0 = (z - (1 - ab) ** 0.5 * eps.float()) / ab ** 0.5
            if self.clamp is not None:
                x0 = x0.clamp(*self.clamp)
            preview = self.owner.decode(x0)[:, : self.frames]
        self.report(0.03 + 0.85 * self.done / self.t0, f"step {self.done} of {self.t0}", preview)
        return eps


@torch.no_grad()
def reverse_process_clipped(model, z, t_start, seed, lo, hi):
    """The notebook's reverse_process (cell 31) with one change: clip_denoised.

    The posterior mean is computed from x0_hat = (z - sqrt(1 - abar_t) eps) / sqrt(abar_t), clamped to
    [lo, hi], as mu = sqrt(abar_{t-1}) beta_t / (1 - abar_t) x0_hat + sqrt(alpha_t) (1 - abar_{t-1}) / (1 - abar_t) z.
    Without the clamp this equals the notebook's mean; the random draws are the same. The coefficients
    are computed in float64 first (as the Improved DDPM code does): in float32, 1 - abar_t loses most of
    its digits near t = 1.
    """
    S, DEVICE, AMP = nb.sched, nb.DEVICE, nb.AMP
    b, ab = nb.betas, nb.alpha_bar
    ab_prev = np.concatenate([[1.0], ab[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        coef = {name: torch.tensor(np.nan_to_num(v), dtype=torch.float32, device=DEVICE) for name, v in dict(
            recip=1 / np.sqrt(ab),                              # x0 = recip * z - recipm1 * eps
            recipm1=np.sqrt(1 / ab - 1),
            c1=b * np.sqrt(ab_prev) / (1 - ab),                 # mu = c1 * x0 + c2 * z
            c2=(1 - ab_prev) * np.sqrt(1 - b) / (1 - ab)).items()}
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    t_start = torch.as_tensor(t_start, device=DEVICE)
    for t in range(int(t_start.max()), 0, -1):
        with torch.autocast(**AMP):
            eps = model(z, torch.full((len(z),), t, device=DEVICE)).float()
        x0 = (coef["recip"][t] * z - coef["recipm1"][t] * eps).clamp(lo, hi)
        mean = coef["c1"][t] * x0 + coef["c2"][t] * z
        if t > 1:
            mean = mean + S["post_var"][t].sqrt() * torch.randn(z.shape, device=DEVICE, generator=gen)
        z = torch.where((t_start >= t)[:, None, None, None], mean, z)
    return z


def latent_range(folder: Path, model: LatentDiffusionPiano):
    """Per-channel (lo, hi) of real scaled latents, shaped (1, c, 1, 1), or None if there is nothing to measure.

    Measured once from the notebook's latents_train.pt (the training latents) or, failing that, from
    eval_crops.npz (encoded with the Mel-VAE), then cached in latent_range.json next to the weights.
    """
    def as_tensors(lo, hi):
        shape = (1, -1, 1, 1)
        return (torch.tensor(lo, device=model.device).view(shape), torch.tensor(hi, device=model.device).view(shape))

    m, s = model.m.flatten().tolist(), float(model.s)
    cache = folder / RANGE_FILE
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if np.allclose(saved.get("m", []), m) and abs(saved.get("s", 0) - s) < 1e-6:
            return as_tensors(saved["lo"], saved["hi"])

    values, source = None, None
    if (folder / "latents_train.pt").exists():
        d = torch.load(folder / "latents_train.pt", map_location="cpu", weights_only=True, mmap=True)
        if d.get("setting") == model.setting:
            mu = torch.cat([x.float().flatten(1)[:, ::11] for x in d["mus"]], dim=1)   # every 11th position
            values = ((mu - model.m.cpu().view(-1, 1)) / model.s.cpu()).numpy()
            source = "latents_train.pt"
    if values is None and (folder / "eval_crops.npz").exists():
        mels = np.load(folder / "eval_crops.npz", allow_pickle=False)["mels"]
        values = torch.cat([model.encode(x).cpu() for x in mels]).permute(1, 0, 2, 3).flatten(1).numpy()
        source = "eval_crops.npz"
    if values is None:
        return None
    lo = np.quantile(values, RANGE_QUANTILE, axis=1).tolist()
    hi = np.quantile(values, 1 - RANGE_QUANTILE, axis=1).tolist()
    try:
        cache.write_text(json.dumps(dict(lo=lo, hi=hi, quantile=RANGE_QUANTILE, source=source,
                                         positions=int(values.shape[1]), m=m, s=s), indent=1), encoding="utf-8")
    except OSError:
        pass  # read-only folder: measure again next time
    return as_tensors(lo, hi)


def load(checkpoint: str | None = None, device: str | None = None) -> LatentDiffusionPiano:
    """Factory for --model team_model:load."""
    return LatentDiffusionPiano(checkpoint, device)
