import json

import numpy as np
import pytest
from conftest import SR, FakeModel, FakeSamplerModel

from nocturne.engine import Request, Studio
from nocturne.model_api import Cancelled, ModelOutput, PianoModel
from nocturne.standin import StandIn


def test_recording_reaches_model_at_its_rate_and_length_limit(fake_model, twinkle):
    studio = Studio(fake_model)
    gen = studio.generate(Request((SR, twinkle), strength=0.3, seed=5))
    call = fake_model.calls[-1]
    assert call["strength"] == pytest.approx(0.3)
    assert call["seed"] == 5
    # resampled to the model's 16 kHz and cut to its 5 s limit
    assert len(call["recording"]) == 5 * fake_model.sample_rate
    assert gen.input_cut_to == 5.0
    assert gen.sample_rate == fake_model.sample_rate
    assert gen.faithfulness is not None and -1.0 <= gen.faithfulness <= 1.0
    assert not gen.from_scratch


def test_no_recording_means_from_scratch(fake_model):
    gen = Studio(fake_model).generate(Request(None, strength=0.2, seed=1))
    assert fake_model.calls[-1]["recording"] is None
    assert fake_model.calls[-1]["strength"] == 1.0
    assert gen.from_scratch and gen.faithfulness is None and gen.input_mel is None
    assert gen.output_mel is not None  # drawn by the app since the model gave none


def test_silent_recording_is_treated_as_none(fake_model):
    Studio(fake_model).generate(Request((SR, np.zeros(SR * 2, np.float32)), 0.5, seed=1))
    assert fake_model.calls[-1]["recording"] is None


def test_random_seed_is_reported_and_reproducible():
    studio = Studio(StandIn())
    a = studio.generate(Request(None))
    b = studio.generate(Request(None, seed=a.seed))
    assert np.allclose(a.output_audio, b.output_audio)


def test_baseline_without_guided_ignores_recording(fake_model, twinkle):
    baseline = FakeModel(guided=False)
    baseline.name = "Baseline"
    studio = Studio(fake_model, baseline)
    gen = studio.generate(Request((SR, twinkle), 0.5, seed=3, which="baseline"))
    assert baseline.calls[-1]["recording"] is None
    assert "only generates from scratch" in gen.info["note"]


def test_melody_route_sends_a_rendering(fake_model, twinkle):
    rough = twinkle + 0.05 * np.sin(2 * np.pi * 60 * np.arange(len(twinkle)) / SR).astype(np.float32)
    gen = Studio(fake_model).generate(Request((SR, rough), 0.5, seed=3, route="melody"))
    assert gen.info["melody_notes"] == 10  # the fake model takes 5 s: the first 10 notes
    sent = fake_model.calls[-1]["recording"]
    assert not np.allclose(sent, gen.input_audio)  # the rendering, not the raw take


def test_progress_and_cancel(fake_model):
    seen = []
    Studio(fake_model).generate(Request(None, seed=1), progress=lambda f, m="", p=None: seen.append(f))
    assert seen[-1] == 1.0 and len(seen) >= fake_model.steps

    def stop(f, m="", p=None):
        if f > 0.3:
            raise Cancelled()

    with pytest.raises(Cancelled):
        Studio(fake_model).generate(Request(None, seed=1), progress=stop)


def test_bad_model_output_is_reported():
    class Broken(PianoModel):
        name = "Broken"

        def generate(self, recording, strength, seed, progress=None):
            return ModelOutput(np.zeros(0, np.float32))

    with pytest.raises(RuntimeError, match="empty"):
        Studio(Broken()).generate(Request(None, seed=0))


def test_generation_save_and_log(tmp_path, fake_model, twinkle):
    studio = Studio(fake_model, sessions_dir=tmp_path)
    gen = studio.generate(Request((SR, twinkle), 0.4, seed=9))
    folder = studio.log(gen, tag="test")
    meta = json.loads((folder / "meta.json").read_text())
    assert (folder / "input.wav").exists() and (folder / "output.wav").exists()
    assert meta["seed"] == 9 and meta["strength"] == pytest.approx(0.4) and meta["model_name"] == "Fake model"


def test_standin_follows_strength(twinkle):
    studio = Studio(StandIn())
    close = studio.generate(Request((SR, twinkle), 0.05, seed=2)).faithfulness
    free = studio.generate(Request((SR, twinkle), 0.95, seed=2)).faithfulness
    assert close > free


def test_sampler_switch_reaches_the_model():
    model = FakeSamplerModel()
    Studio(model).generate(Request(None, seed=1))
    assert model.calls[-1]["sampler"] == "plain"                       # the model's first sampler
    gen = Studio(model, sampler="fixed").generate(Request(None, seed=1))
    assert model.calls[-1]["sampler"] == "fixed" and gen.sampler == "fixed"   # the studio's default (--sampler)
    gen = Studio(model, sampler="fixed").generate(Request(None, seed=1, sampler="plain"))
    assert model.calls[-1]["sampler"] == "plain" and gen.metadata()["sampler"] == "plain"   # the GUI switch
    assert gen.info["sampler"] == "Plain sampler"
    with pytest.raises(ValueError, match="no sampler"):
        Studio(model).generate(Request(None, seed=1, sampler="nope"))
    with pytest.raises(ValueError, match="choose one of"):
        Studio(model, sampler="nope")


def test_models_without_samplers_get_no_sampler_argument(fake_model):
    gen = Studio(fake_model).generate(Request(None, seed=1))   # FakeModel.generate has no sampler parameter
    assert gen.sampler is None
    with pytest.raises(ValueError, match="offers no choice"):
        Studio(fake_model, sampler="x0_clipped")
