"""Checks of the latent diffusion adapter against the trained weights.

Skipped unless torch is installed and models/v6 (or $NOCTURNE_V6_DIR) holds latent_unet.pt
and mel_vae.pt from the notebook's checkpoints/v6 folder. The weights are not in git.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nocturne.model_api import Cancelled  # noqa: E402
from team_model.adapter import DEFAULT_DIR  # noqa: E402

needs_weights = pytest.mark.skipif(
    not ((DEFAULT_DIR / "latent_unet.pt").exists() and (DEFAULT_DIR / "mel_vae.pt").exists()),
    reason=f"team weights not found in {DEFAULT_DIR}")


@pytest.fixture(scope="module")
def model():
    from team_model import load
    return load()


@needs_weights
def test_weights_fit_the_notebook_networks(model):
    # load() uses strict load_state_dict, so getting here means every weight matched.
    assert model.latent_shape == (8, 32, 256)
    assert model.describe_strength(0.5)["t0"] == 496      # proposal Table: alpha_bar 0.5 -> t0 = 496
    assert model.describe_strength(0.9)["t0"] == 794
    assert model.describe_strength(1.0)["t0"] == 1000


@needs_weights
@pytest.mark.skipif(not (DEFAULT_DIR / "eval_crops.npz").exists(), reason="eval_crops.npz not present")
def test_mel_matches_the_training_data(model):
    ev = np.load(DEFAULT_DIR / "eval_crops.npz", allow_pickle=False)
    for mel, audio in list(zip(ev["mels"], ev["audio"]))[:6]:
        ours = model.to_mel(audio)
        assert ours.shape == mel.shape
        # Interior frames (the crop's audio has no context at its edges); float16 storage rounding only.
        assert np.abs(ours[:, 4:-4] - mel[:, 4:-4]).mean() * 40 < 0.01   # dB


@needs_weights
def test_guided_generation_end_to_end(model):
    sr = model.sample_rate
    t = np.arange(int(3.0 * sr)) / sr
    take = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    calls = []
    out = model.generate(take, 0.01, seed=3, progress=lambda f, msg, prev: calls.append((f, prev)))
    assert out.info["t0"] == model.describe_strength(0.01)["t0"] and not out.info["from_scratch"]
    assert out.audio.dtype == np.float32 and abs(len(out.audio) - len(take)) < 256
    assert np.isfinite(out.audio).all() and np.abs(out.audio).max() > 0
    assert out.mel.shape == (128, 1 + len(take) // 256) and out.mel.min() >= -1 and out.mel.max() <= 1
    assert calls and all(0 <= f <= 1 for f, _ in calls)
    assert any(p is not None for _, p in calls)            # live preview pictures


@needs_weights
def test_same_seed_same_result(model):
    sr = model.sample_rate
    take = (0.2 * np.sin(2 * np.pi * 330 * np.arange(sr) / sr)).astype(np.float32)
    a = model.generate(take, 0.01, seed=5).mel
    b = model.generate(take, 0.01, seed=5).mel
    np.testing.assert_allclose(a, b, atol=1e-4)


@needs_weights
def test_stop_interrupts_sampling(model):
    seen = []

    def progress(fraction, message, preview):
        seen.append(message)
        if len(seen) >= 5:
            raise Cancelled()

    with pytest.raises(Cancelled):
        model.generate(None, 1.0, seed=1, progress=progress)
    assert len(seen) == 5


@needs_weights
def test_clipped_sampler_equals_the_notebook_when_nothing_is_clamped(model, monkeypatch):
    from team_model import v6_notebook as nb
    from team_model.adapter import reverse_process_clipped

    # Compare the two formulas in plain float32. On a CUDA GPU the UNet otherwise runs under bfloat16
    # autocast (about three significant digits) and cuDNN may use TF32; either one rounds the samplers'
    # tiny float32 differences apart, and after 30 steps they differ by about 2e-3.
    monkeypatch.setattr(nb, "AMP", {**nb.AMP, "enabled": False})
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    z = torch.randn((1, *model.latent_shape), device=model.device, generator=torch.Generator(device=model.device).manual_seed(0))
    inf = torch.tensor(float("inf"), device=model.device)
    a = nb.reverse_process(model.unet, z, [30], seed=4)
    b = reverse_process_clipped(model.unet, z, [30], 4, -inf, inf)
    assert float((a - b).abs().max()) < 2e-4   # float32 rounding of the notebook formula only


@needs_weights
def test_only_the_clipped_sampler_is_offered(model):
    assert model.samplers == {"x0_clipped": "Clipped"} and not model.sampler_help      # no switch in the GUI
    lo, hi = model.clip_range
    assert lo.shape == hi.shape == (1, 8, 1, 1) and bool((lo < -2.5).all() and (hi > 2.5).all())
    sr = model.sample_rate
    take = (0.3 * np.sin(2 * np.pi * 440 * np.arange(2 * sr) / sr)).astype(np.float32)
    out = model.generate(take, 0.01, seed=3)
    assert out.info["sampler"] == "Clipped" and np.isfinite(out.audio).all()
    assert model.generate(take, 0.01, seed=3, sampler="notebook").info["sampler"] == "Original"   # for comparisons
    with pytest.raises(ValueError, match="unknown sampler"):
        model.generate(take, 0.01, seed=3, sampler="ddim")
