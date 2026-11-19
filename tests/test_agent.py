import numpy as np
from conftest import FakeModel

from nocturne.agent import Agent, AgentSettings, VADSettings, VoiceActivityDetector
from nocturne.engine import Studio

SR = 16000
BLOCK = 800  # 50 ms


def blocks(signal: np.ndarray):
    for i in range(0, len(signal) - BLOCK + 1, BLOCK):
        yield signal[i:i + BLOCK]


def room(seconds: float, rng) -> np.ndarray:
    return rng.normal(0, 0.002, int(seconds * SR)).astype(np.float32)


def tone(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (0.2 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)


def run_vad(signal, settings=None, rng=None):
    rng = rng or np.random.default_rng(0)
    vad = VoiceActivityDetector(SR, BLOCK, settings or VADSettings(end_silence_s=1.0))
    vad.calibrate(list(blocks(room(1.0, rng))))
    states = [vad.feed(b) for b in blocks(signal)]
    return vad, states


def test_vad_finds_one_take():
    rng = np.random.default_rng(1)
    signal = np.concatenate([room(1.0, rng), tone(2.0), room(2.0, rng)])
    vad, states = run_vad(signal, rng=rng)
    assert "recording" in states and states[-1] == "done"
    take = vad.take()
    # about 2 s of tone, plus a little pre-roll and tail
    assert 2.0 <= len(take) / SR <= 2.8


def test_vad_ignores_clicks():
    rng = np.random.default_rng(2)
    signal = np.concatenate([room(1.0, rng), tone(0.1), room(2.0, rng)])
    _, states = run_vad(signal, rng=rng)
    assert "done" not in states


def test_vad_stops_at_max_length():
    rng = np.random.default_rng(3)
    signal = np.concatenate([room(0.5, rng), tone(6.0)])
    vad, states = run_vad(signal, VADSettings(max_seconds=3.0), rng)
    assert "done" in states
    assert len(vad.take()) / SR <= 3.05


def test_interact_without_hardware(tmp_path):
    model = FakeModel()
    studio = Studio(model, sessions_dir=tmp_path)
    seen = []
    agent = Agent(studio, AgentSettings(strength=0.4, seed=11, play=False, cues=False, cooldown_s=0),
                  on_state=lambda s, m: seen.append(s.value))
    y = np.concatenate([np.zeros(SR // 2, np.float32), tone(2.0), np.zeros(SR // 2, np.float32)])
    gen = agent.interact((y, SR))
    assert model.calls[-1]["strength"] == 0.4 and model.calls[-1]["seed"] == 11
    assert seen[:1] == ["thinking"] and "playing" in seen
    assert len(list(tmp_path.iterdir())) == 1
    assert gen.input_audio is not None and len(gen.input_audio) < len(y)  # silence trimmed
