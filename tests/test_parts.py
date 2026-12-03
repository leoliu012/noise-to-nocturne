"""Model interface loading, audio helpers, melody tracking, samples and GUI construction."""

import json
import sys
import textwrap

import numpy as np
import pytest
from conftest import SR, TWINKLE, FakeModel, FakeSamplerModel

from nocturne import audio, melody
from nocturne.engine import Studio
from nocturne.model_api import load_model
from nocturne.samples import SampleBank


# -- model interface ---------------------------------------------------------------

def test_load_model_passes_only_accepted_arguments(tmp_path, monkeypatch):
    (tmp_path / "fake_team_model.py").write_text(textwrap.dedent("""
        import numpy as np
        from nocturne.model_api import ModelOutput, PianoModel

        class Diffusion(PianoModel):
            name = "Team diffusion"
            def __init__(self, checkpoint):
                self.checkpoint = checkpoint
            def generate(self, recording, strength, seed, progress=None):
                return ModelOutput(np.zeros(100, np.float32))

        def load(checkpoint=None, device=None):
            m = Diffusion(checkpoint)
            m.device = device
            return m
    """))
    monkeypatch.syspath_prepend(str(tmp_path))
    m = load_model("fake_team_model:Diffusion", checkpoint="ema.pt", device="cuda")   # class takes no device
    assert m.checkpoint == "ema.pt"
    m = load_model("fake_team_model:load", checkpoint="ema.pt", device="mps")
    assert m.device == "mps"
    sys.modules.pop("fake_team_model", None)


def test_load_model_rejects_non_models(tmp_path, monkeypatch):
    (tmp_path / "not_model.py").write_text("class Thing:\n    sample_rate = 22050\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(TypeError, match="generate"):
        load_model("not_model:Thing")
    with pytest.raises(ValueError):
        load_model("no_colon_here")


# -- audio -----------------------------------------------------------------------------

def test_load_audio_from_int16_stereo():
    stereo = (np.random.default_rng(0).normal(0, 0.1, (44100, 2)) * 32767).astype(np.int16)
    y = audio.load_audio((44100, stereo), 22050)
    assert y.dtype == np.float32 and y.ndim == 1 and abs(len(y) - 22050) <= 1
    assert np.abs(y).max() <= 1.0


def test_chroma_similarity(twinkle):
    assert audio.chroma_similarity(twinkle, twinkle, SR) == pytest.approx(1.0, abs=1e-4)
    shifted = melody.render_notes([melody.Note(0.5 * i, 0.45, p + 6, 0.8) for i, p in enumerate(TWINKLE)],
                                  SR, timbre="sine")
    assert audio.chroma_similarity(twinkle, shifted, SR) < 0.5


def test_display_mel_range(twinkle):
    m = audio.display_mel(twinkle, SR)
    assert m.shape[0] == 128 and m.min() >= -1.0 and m.max() <= 1.0 + 1e-6


# -- melody ---------------------------------------------------------------------------

def test_track_notes_on_sine_melody(twinkle):
    assert [n.midi for n in melody.track_notes(twinkle, SR)] == TWINKLE


def test_random_phrase_is_deterministic():
    a, b = melody.random_phrase(4, 6.0), melody.random_phrase(4, 6.0)
    assert [(n.start, n.midi) for n in a] == [(n.start, n.midi) for n in b]
    assert all(n.start < 6.0 for n in a)


# -- samples and GUI ---------------------------------------------------------------------

def test_sample_bank(tmp_path):
    y = np.zeros(SR, np.float32)
    audio.save_wav(tmp_path / "diffusion_seed0.wav", y, SR)
    audio.save_wav(tmp_path / "baseline_seed0.wav", y, SR)
    assert {i["kind"] for i in SampleBank(tmp_path).items} == {"diffusion", "baseline"}
    (tmp_path / "index.json").write_text(json.dumps({"items": [
        {"file": "diffusion_seed0.wav", "kind": "diffusion", "title": "seed 0"},
        {"file": "missing.wav", "kind": "diffusion"}]}))
    bank = SampleBank(tmp_path)
    assert len(bank) == 1 and bank.find("[diffusion] seed 0")["path"].endswith("diffusion_seed0.wav")


def test_build_app(tmp_path):
    import gradio as gr

    from nocturne.app import build_app, sampler_radio, strength_html

    audio.save_wav(tmp_path / "diffusion_a.wav", np.zeros(SR, np.float32), SR)
    for studio in (Studio(), Studio(FakeModel(), FakeModel(guided=False), samples=tmp_path),
                   Studio(FakeSamplerModel(), sampler="fixed")):
        assert isinstance(build_app(studio), gr.Blocks)
    radio = sampler_radio(Studio(FakeSamplerModel(), sampler="fixed"))
    assert radio.visible and radio.value == "fixed" and [c[1] for c in radio.choices] == ["plain", "fixed"]
    assert not sampler_radio(Studio()).visible
    html = strength_html(Studio(), 0.5)
    assert "t₀ = 496 of 1000" in html  # the proposal's cosine schedule: alpha_bar = 0.5 -> t0 = 496
    assert "from scratch" in strength_html(Studio(), 1.0)
    assert "from scratch" in strength_html(Studio(), 0.5, has_input=False)
