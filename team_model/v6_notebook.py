"""Model code from the training notebook Train_LatentDiffusion_Colab.ipynb (design version 6).

Everything between the "copied unchanged" markers is the notebook's own code, so the
weights load into exactly the networks they were trained in, and sampling and decoding
match the notebook's Stage F. When the training notebook changes, copy the cells here again.

Only this header is new. It stands in for the notebook's setup cell (cell 4): the
imports, the constants the notebook reads from its data manifest (it asserts these
values), and use(), which sets the device and the manifest config once the weights are
loaded. On a CUDA GPU it uses bfloat16 like the notebook; elsewhere it runs in float32.
"""

from __future__ import annotations

import math

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Values from the data manifest; the notebook asserts exactly these.
SR, FFT, HOP, MELS, FRAMES = 22050, 1024, 256, 128, 1024
SEED = 7380
config: dict = {"fft_ref": 256.0, "seed": SEED}
DEVICE = "cpu"
AMP = dict(device_type="cpu", dtype=torch.bfloat16, enabled=False)
sched: dict = {}


def use(manifest_config: dict, device: str) -> None:
    """Point the copied code at a device and at the manifest config saved in mel_vae.pt."""
    global config, SEED, DEVICE, AMP, sched
    for key, value in (("sr", SR), ("fft", FFT), ("hop", HOP), ("mels", MELS), ("frames", FRAMES)):
        if manifest_config.get(key) != value:
            raise ValueError(f"mel_vae.pt has {key} = {manifest_config.get(key)}, the notebook expects {value}")
    config, SEED, DEVICE = dict(manifest_config), int(manifest_config["seed"]), device
    cuda = str(device).startswith("cuda")
    AMP = dict(device_type="cuda" if cuda else "cpu", dtype=torch.bfloat16,
               enabled=cuda and torch.cuda.is_bf16_supported())
    # From cell 28, moved here because it needs the device:
    sched = {k: torch.tensor(v, dtype=torch.float32, device=DEVICE) for k, v in
             dict(beta=betas, alpha_bar=alpha_bar, post_var=posterior_var).items()}


# ======================= copied unchanged: cell 10 (shared code) =======================
from scipy.sparse import csr_matrix  # noqa: E402

filters = librosa.filters.mel(sr=SR, n_fft=FFT, n_mels=MELS, htk=True, norm=1)
_bank = csr_matrix(filters)
_weights = np.maximum(np.asarray(_bank.sum(axis=0)).ravel()[:, None], 1e-8)


def decode_mel(mel):
    # Project decoder: normalized (mel band, time) array -> mono waveform.
    mel = np.asarray(mel, dtype=np.float32)
    target = 10 ** ((mel - 1) * 2) * config["fft_ref"]
    target[mel == -1] *= 0.2
    magnitude = librosa.feature.inverse.mel_to_stft(target, sr=SR, n_fft=FFT, power=1, htk=True, norm=1)
    length = (target.shape[1] - 1) * HOP
    audio = librosa.griffinlim(magnitude, n_iter=32, n_fft=FFT, hop_length=HOP, window="hann",
                               center=True, length=length, random_state=SEED)
    previous = None
    for _ in range(48):
        amplitude, phase = librosa.magphase(librosa.stft(audio, n_fft=FFT, hop_length=HOP))
        for _ in range(2):
            ratio = target / np.maximum(_bank @ amplitude, 1e-8)
            amplitude *= (_bank.T @ ratio) / _weights
        candidate = amplitude * phase
        step = candidate if previous is None else candidate + 0.8 * (candidate - previous)
        audio = librosa.istft(step, n_fft=FFT, hop_length=HOP, length=length)
        previous = candidate
    return audio


def groups(c):
    return 32 if c % 32 == 0 else 8


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim=None):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(groups(cin), cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.time = nn.Linear(tdim, cout) if tdim else None
        self.norm2, self.conv2 = nn.GroupNorm(groups(cout), cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb=None):
        h = self.conv1(F.silu(self.norm1(x)))
        if self.time is not None:
            h = h + self.time(temb)[:, :, None, None]
        return self.conv2(F.silu(self.norm2(h))) + self.skip(x)


class Attention(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.heads, self.norm = heads, nn.GroupNorm(groups(c), c)
        self.qkv, self.proj = nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)

    def forward(self, x, temb=None):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).transpose(-1, -2).unbind(1)
        o = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj(o.transpose(-1, -2).reshape(b, c, h, w))


class Upsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x, temb=None):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class Downsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x, temb=None):
        return self.conv(x)


class MelVAE(nn.Module):
    # v6 Section 5.2: KL-regularized conv autoencoder, no attention. f = 2 ** (len(widths) - 1).
    def __init__(self, widths=(64, 128, 256), z_ch=4, enc_blocks=2, dec_blocks=3, mid_blocks=2):
        super().__init__()
        self.hparams = dict(widths=tuple(widths), z_ch=z_ch, enc_blocks=enc_blocks, dec_blocks=dec_blocks, mid_blocks=mid_blocks)
        enc, c = [nn.Conv2d(1, widths[0], 3, padding=1)], widths[0]
        for i, w in enumerate(widths):
            for _ in range(enc_blocks):
                enc.append(ResBlock(c, w))
                c = w
            if i < len(widths) - 1:
                enc.append(Downsample(c))
        enc += [ResBlock(c, c) for _ in range(mid_blocks)]
        enc += [nn.GroupNorm(groups(c), c), nn.SiLU(), nn.Conv2d(c, 2 * z_ch, 3, padding=1)]
        dec = [nn.Conv2d(z_ch, c, 3, padding=1)] + [ResBlock(c, c) for _ in range(mid_blocks)]
        for i in reversed(range(len(widths))):
            for _ in range(dec_blocks):
                dec.append(ResBlock(c, widths[i]))
                c = widths[i]
            if i > 0:
                dec.append(Upsample(c))
        dec += [nn.GroupNorm(groups(c), c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1)]
        self.enc, self.dec = nn.ModuleList(enc), nn.ModuleList(dec)
        self.factor = 2 ** (len(widths) - 1)

    def encode(self, x):
        for m in self.enc:
            x = m(x)
        mu, logvar = x.chunk(2, dim=1)
        return mu, logvar.clamp(-30, 20)

    def decode(self, z):
        for m in self.dec:
            z = m(z)
        return z

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)), mu, logvar


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class LatentUNet(nn.Module):
    # v6 Section 7.1: skip connections, sinusoidal time embedding, attention at the two smallest levels.
    def __init__(self, in_ch=4, widths=(128, 256, 256, 512), blocks=2, attn=(False, False, True, True)):
        super().__init__()
        self.hparams = dict(in_ch=in_ch, widths=tuple(widths), blocks=blocks, attn=tuple(attn))
        ch = widths[0]
        self.ch, tdim = ch, 4 * ch
        self.time_mlp = nn.Sequential(nn.Linear(ch, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv2d(in_ch, ch, 3, padding=1)
        self.down, skip_ch, c = nn.ModuleList(), [ch], ch
        for i, w in enumerate(widths):
            for _ in range(blocks):
                self.down.append(nn.ModuleList([ResBlock(c, w, tdim)] + ([Attention(w)] if attn[i] else [])))
                c = w
                skip_ch.append(c)
            if i < len(widths) - 1:
                self.down.append(nn.ModuleList([Downsample(c)]))
                skip_ch.append(c)
        self.mid = nn.ModuleList([ResBlock(c, c, tdim), Attention(c), ResBlock(c, c, tdim)])
        self.up = nn.ModuleList()
        for i in reversed(range(len(widths))):
            for _ in range(blocks + 1):
                self.up.append(nn.ModuleList([ResBlock(c + skip_ch.pop(), widths[i], tdim)] + ([Attention(widths[i])] if attn[i] else [])))
                c = widths[i]
            if i > 0:
                self.up.append(nn.ModuleList([Upsample(c)]))
        self.out = nn.Sequential(nn.GroupNorm(groups(c), c), nn.SiLU(), nn.Conv2d(c, in_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t):
        temb = self.time_mlp(timestep_embedding(t, self.ch))
        h = self.inp(x)
        hs = [h]
        for layers in self.down:
            for m in layers:
                h = m(h, temb)
            hs.append(h)
        for m in self.mid:
            h = m(h, temb)
        for layers in self.up:
            if not isinstance(layers[0], Upsample):
                h = torch.cat([h, hs.pop()], dim=1)
            for m in layers:
                h = m(h, temb)
        return self.out(h)
# ======================= end of cell 10 =======================


# ======================= copied unchanged: cell 28 (schedule; `sched` is built in use()) =======================
T_STEPS, COSINE_S = 1000, 0.008
_t = np.arange(T_STEPS + 1)
_f = np.cos((_t / T_STEPS + COSINE_S) / (1 + COSINE_S) * np.pi / 2) ** 2
betas = np.concatenate([[0.0], np.clip(1 - (_f[1:] / _f[0]) / (_f[:-1] / _f[0]), 0, 0.999)])
alpha_bar = np.cumprod(1 - betas)
posterior_var = np.concatenate([[0.0], betas[1:] * (1 - alpha_bar[:-1]) / (1 - alpha_bar[1:])])
T0_GRID = {lvl: int(np.argmin(np.abs(alpha_bar[1:] - lvl))) + 1 for lvl in (0.9, 0.7, 0.5, 0.3, 0.1, 0.01)}
assert list(T0_GRID.values()) == [199, 364, 496, 628, 794, 936] and (alpha_bar[1:] < 1e-3).sum() == 21


def q_sample(z0, t, eps):
    ab = sched["alpha_bar"][t][:, None, None, None]
    return ab.sqrt() * z0 + (1 - ab).sqrt() * eps
# ======================= end of cell 28 =======================


# ======================= copied unchanged: cell 31 (reverse process) =======================
@torch.no_grad()
def reverse_process(model, z, t_start, seed):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    t_start = torch.as_tensor(t_start, device=DEVICE)
    for t in range(int(t_start.max()), 0, -1):
        with torch.autocast(**AMP):
            eps = model(z, torch.full((len(z),), t, device=DEVICE)).float()
        beta, ab = sched["beta"][t], sched["alpha_bar"][t]
        mean = (z - beta / (1 - ab).sqrt() * eps) / (1 - beta).sqrt()
        if t > 1:
            mean = mean + sched["post_var"][t].sqrt() * torch.randn(z.shape, device=DEVICE, generator=gen)
        z = torch.where((t_start >= t)[:, None, None, None], mean, z)
    return z
# ======================= end of cell 31 =======================
