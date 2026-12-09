"""The device view's backend: what the page sends, what it gets back, the kept pieces, Stop and the shared lock.

The browser plays every piece itself, on the computer's default audio output, so each result carries its WAV."""

import base64
import json
import threading
import time

import numpy as np
from conftest import FakeModel, FakeSamplerModel

from nocturne.device import CHANGE_WORDS, DEVICE_MAX_SECONDS, RETRIES, SCRATCH_WORDS, DeviceBackend, looks_empty
from nocturne.engine import Request, Studio


def pcm(y: np.ndarray) -> str:
    """What the page sends: 16-bit little-endian PCM, base64."""
    return base64.b64encode((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()).decode()


def wait(backend, job_id, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end:
        r = backend.poll({"job": job_id, "seen": 0})
        if r["state"] not in ("waiting", "working"):
            return r
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def tone(seconds=1.5, rate=48000, f=440.0):
    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_a_take_reaches_the_model_and_comes_back_for_the_browser(tmp_path):
    model = FakeModel()
    backend = DeviceBackend(Studio(model, sessions_dir=tmp_path))
    cfg = backend.config()
    assert cfg["guided"] and "speaker" not in cfg and cfg["strength"] == 0.5 and cfg["history_size"] == 10
    # the slider runs 0 to 1 like the Studio's and reads out t0 for every step of 0.01
    assert len(cfg["t0"]) == 101 and cfg["t0"][50] == 500 and cfg["t0"][100] == cfg["T"] == 1000
    assert len(cfg["change_words"]) == len(CHANGE_WORDS) and cfg["scratch_words"] == SCRATCH_WORDS
    assert cfg["samplers"] == [] and cfg["sampler"] is None      # FakeModel offers no choice
    assert cfg["max_seconds"] == DEVICE_MAX_SECONDS == 30.0 and cfg["window_seconds"] == model.max_input_seconds

    r = backend.start({"pcm": pcm(tone()), "rate": 48000, "strength": 0.3})
    assert r["job"] and r["picture"].startswith("data:image/jpeg;base64,")
    done = wait(backend, r["job"])
    assert done["state"] == "done"
    res = done["result"]
    assert res["audio"].startswith("data:audio/wav;base64,") and "on_computer" not in res
    assert not res["scratch"] and res["picture"] and abs(res["duration"] - 1.5) < 0.05
    assert res["strength"] == 0.3 and res["t0"] == 300 and res["id"]
    assert [p["id"] for p in backend.recent({})] == [res["id"]] and "audio" not in backend.recent({})[0]
    assert backend.audio_of({"id": res["id"]})["audio"].startswith("data:audio/wav;base64,")
    call = model.calls[-1]
    assert call["strength"] == 0.3 and abs(len(call["recording"]) - 1.5 * model.sample_rate) < 2
    assert any(p.name.endswith("-device") for p in tmp_path.iterdir())


def test_something_new_comes_back_with_its_sound():
    model = FakeModel()
    backend = DeviceBackend(Studio(model, sessions_dir=None))
    r = backend.start({"pcm": None, "strength": 0.3, "speaker": True})     # an old page's extra field is ignored
    res = wait(backend, r["job"])["result"]
    assert res["scratch"] and res["audio"].startswith("data:audio/wav;base64,")
    assert model.calls[-1]["recording"] is None and model.calls[-1]["strength"] == 1.0
    assert res["t0"] is None and res["strength"] is None
    assert backend.audio_of({"id": res["id"]})["audio"] == res["audio"]      # PLAY again, after a reload
    assert backend.audio_of({"id": "nope"})["audio"] is None
    assert not hasattr(backend, "play")


def test_long_takes_stop_at_30_s_unless_no_limit_and_are_made_in_sections():
    model = FakeModel(steps=2)                                          # 5 s window
    backend = DeviceBackend(Studio(model, sessions_dir=None))
    r = backend.start({"pcm": pcm(tone(40.0)), "rate": 48000, "strength": 0.5})
    messages = set()
    while True:
        p = backend.poll({"job": r["job"], "seen": 0})
        messages.add(p["message"])
        if p["state"] not in ("waiting", "working"):
            break
        time.sleep(0.005)
    res = p["result"]
    assert abs(res["duration"] - DEVICE_MAX_SECONDS) < 0.05                 # cut at the 30 s cap
    assert len(model.calls) == 7 and all(len(c["recording"]) == 5 * model.sample_rate for c in model.calls)

    model.calls.clear()
    r = backend.start({"pcm": pcm(tone(40.0)), "rate": 48000, "strength": 0.5, "no_limit": True})
    res = wait(backend, r["job"])["result"]
    assert abs(res["duration"] - 40.0) < 0.05 and len(model.calls) == 9    # the whole take, ceil(39.5 / 4.5)


def stream_take(backend, y, rate=48000, strength=0.4, step=1.0):
    """What the page does while LISTEN runs: open a stream, then send the take a second at a time."""
    s = backend.stream_open({"rate": rate, "strength": strength})["stream"]
    n = int(step * rate)
    for i in range(0, len(y), n):
        assert backend.stream_push({"stream": s, "rate": rate, "pcm": pcm(y[i:i + n])})["ok"]
    return s


def until(condition, seconds=10.0):
    end = time.time() + seconds
    while not condition():
        assert time.time() < end, "timed out"
        time.sleep(0.01)


def test_sections_are_composed_while_recording_and_the_rest_after_stop():
    model = FakeModel(steps=2)                                          # 5 s window: sections at 0, 4.5, 9, ... s
    backend = DeviceBackend(Studio(model, sessions_dir=None))
    y = tone(17.0)
    s = stream_take(backend, y)
    stream = backend.streams[s]
    until(lambda: len(stream.done) == 3)                                # 0, 4.5 and 9 s fit in 17 s; 13.5 does not
    assert len(model.calls) == 3
    r = backend.start({"stream": s, "pcm": "", "rate": 48000, "total": len(y), "strength": 0.4})
    done = wait(backend, r["job"])
    assert done["state"] == "done" and abs(done["result"]["duration"] - 17.0) < 0.05
    assert len(model.calls) == 4                                        # only the section ending at 17 s was left
    assert [c["seed"] - stream.seed for c in model.calls] == [0, 1, 2, 3] and s not in backend.streams
    # the same take composed after STOP in one go gives the same piece
    whole = Studio(FakeModel(steps=2)).generate(
        Request((48000, y), strength=0.4, seed=stream.seed, max_seconds=float("inf")))
    assert np.allclose(backend.history[0]["audio"], whole.output_audio, atol=2e-3)


def test_a_dropped_or_new_take_stops_composing_and_a_lost_stream_asks_for_the_whole_take():
    model = FakeModel(steps=2)
    backend = DeviceBackend(Studio(model, sessions_dir=None))
    first = stream_take(backend, tone(3.0))
    old = backend.streams[first]
    second = backend.stream_open({"rate": 48000, "strength": 0.4})["stream"]     # LISTEN again
    assert old.cancel.is_set() and first not in backend.streams and second in backend.streams
    assert backend.stream_cancel({"stream": second})["ok"] and not backend.streams
    assert backend.start({"stream": second, "pcm": "", "rate": 48000, "total": 1})["error"] == "stream_gone"
    assert backend.stream_open({"rate": 48000, "strength": 1.0})["stream"] is None   # ALL NEW: nothing ahead


def test_moving_the_slider_while_recording_composes_the_take_again():
    model = FakeModel(steps=2)
    backend = DeviceBackend(Studio(model, sessions_dir=None))
    y = tone(12.0)
    s = stream_take(backend, y, strength=0.4)
    until(lambda: len(backend.streams[s].done) == 2)
    model.calls.clear()
    r = backend.start({"stream": s, "pcm": "", "rate": 48000, "total": len(y), "strength": 0.7})
    assert wait(backend, r["job"])["state"] == "done"
    assert len(model.calls) == 3 and all(c["strength"] == 0.7 for c in model.calls)


def test_a_page_from_before_a_restart_is_told_to_reload():
    backend = DeviceBackend(Studio(FakeModel(), sessions_dir=None), check_build=True)
    build = backend.config()["build"]
    old = backend.start({"pcm": pcm(tone()), "rate": 48000})                    # an old page sends no build
    assert old["error"] == "stale" and "Reload" in old["message"]
    assert backend.stream_open({"rate": 48000, "strength": 0.4, "build": "1-2"})["error"] == "stale"
    r = backend.start({"pcm": pcm(tone()), "rate": 48000, "build": build})
    assert wait(backend, r["job"])["state"] == "done"


def test_silence_and_garbage_are_refused():
    backend = DeviceBackend(Studio(FakeModel()))
    assert backend.start({"pcm": pcm(np.zeros(48000, np.float32)), "rate": 48000})["error"] == "quiet"
    assert backend.start({"pcm": "not base64!", "rate": 48000})["error"] == "bad_audio"
    assert backend.start({"pcm": pcm(tone()), "rate": 12})["error"] == "bad_audio"
    assert backend.poll({"job": "nope"})["state"] == "error"


def test_stop_cancels_and_the_lock_is_shared():
    lock = threading.Lock()
    backend = DeviceBackend(Studio(FakeModel(steps=50)), lock)
    lock.acquire()                      # the Studio is busy
    r = backend.start({"pcm": None})
    assert r["waiting"] and backend.poll({"job": r["job"]})["state"] == "waiting"
    backend.stop({"job": r["job"]})
    lock.release()
    assert wait(backend, r["job"])["state"] == "stopped"


def test_the_sampler_switch_reaches_the_model():
    model = FakeSamplerModel()
    backend = DeviceBackend(Studio(model, sampler="fixed"))
    cfg = backend.config()
    assert cfg["samplers"] == [["plain", "Plain sampler"], ["fixed", "Fixed sampler"]]
    assert cfg["sampler"] == "fixed" and cfg["sampler_help"]     # starts on the --sampler default
    for asked, used in (("plain", "plain"), ("fixed", "fixed"), ("ddim", "fixed"), (None, "fixed")):
        r = backend.start({"pcm": None, "sampler": asked})
        res = wait(backend, r["job"])["result"]
        assert model.calls[-1]["sampler"] == used and res["sampler"] == model.samplers[used]


def test_the_last_pieces_are_kept_and_come_back_after_a_restart(tmp_path):
    model = FakeModel(steps=1)
    backend = DeviceBackend(Studio(model, sessions_dir=tmp_path), history_size=3)
    assert backend.recent({}) == []
    ids = []
    for strength in (0.2, 0.4, 0.6, 0.8):
        r = backend.start({"pcm": pcm(tone()), "rate": 48000, "strength": strength})
        ids.append(wait(backend, r["job"])["result"]["id"])
    kept = backend.recent({})
    assert [p["id"] for p in kept] == ids[:0:-1]                 # newest first; the oldest was dropped
    assert [p["strength"] for p in kept] == [0.8, 0.6, 0.4]
    assert backend.audio_of({"id": ids[0]})["audio"] is None
    assert backend.audio_of({"id": ids[-1]})["audio"].startswith("data:audio/wav;base64,")

    (tmp_path / "29990101-000000-000-device").mkdir()          # the newest folder is damaged: skipped
    (tmp_path / "29990101-000000-000-device" / "output.wav").write_bytes(b"not a wav")
    again = DeviceBackend(Studio(model, sessions_dir=tmp_path), history_size=3)
    back = again.recent({})
    assert [p["strength"] for p in back] == [0.8, 0.6, 0.4] and [p["t0"] for p in back] == [800, 600, 400]
    assert all(p["picture"] and not p["scratch"] and abs(p["duration"] - 1.5) < 0.05 for p in back)
    assert all(abs(p["when"] - time.time()) < 60 for p in back)
    assert again.audio_of({"id": back[0]["id"]})["audio"].startswith("data:audio/wav;base64,")


def test_regenerate_runs_the_same_take_with_the_new_setting(tmp_path):
    model = FakeModel(steps=1)
    backend = DeviceBackend(Studio(model, sessions_dir=tmp_path))
    first = wait(backend, backend.start({"pcm": pcm(tone()), "rate": 48000, "strength": 0.3})["job"])["result"]
    assert first["take"]
    r = backend.start({"again": first["id"], "strength": 0.7})
    assert r["picture"].startswith("data:image/jpeg;base64,")     # the take on the screen while it works
    second = wait(backend, r["job"])["result"]
    assert second["take"] and second["id"] != first["id"] and second["strength"] == 0.7 and second["t0"] == 700
    np.testing.assert_array_equal(model.calls[-1]["recording"], model.calls[-2]["recording"])
    assert model.calls[-1]["strength"] == 0.7
    assert [p["id"] for p in backend.recent({})] == [second["id"], first["id"]]

    # The take comes back from input.wav after a restart (16-bit, so to within rounding).
    again = DeviceBackend(Studio(model, sessions_dir=tmp_path))
    kept = again.recent({})[0]
    assert kept["take"] and kept["strength"] == 0.7
    assert wait(again, again.start({"again": kept["id"], "strength": 0.5})["job"])["state"] == "done"
    np.testing.assert_allclose(model.calls[-1]["recording"], model.calls[-2]["recording"], atol=1e-4)

    # Something new has no take to make again.
    new = wait(backend, backend.start({"pcm": None})["job"])["result"]
    assert not new["take"]
    assert backend.start({"again": new["id"], "strength": 0.5})["error"] == "gone"
    assert backend.start({"again": "nope", "strength": 0.5})["error"] == "gone"


class EmptyStartModel(FakeSamplerModel):
    """Offers the team model's two samplers; the previews of its first `empty` runs are silent."""

    samplers = {"notebook": "Original", "x0_clipped": "Clipped"}

    def __init__(self, empty):
        super().__init__(steps=10)              # previews at 20, 40, ... 100 %
        self.empty = empty

    def generate(self, recording, strength, seed, progress=None, sampler="notebook"):
        silent = len(self.calls) < self.empty

        def report(fraction, message, preview):
            if progress:
                progress(fraction, message, None if preview is None else np.full((8, 16), -1.0) if silent else preview)

        return super().generate(recording, strength, seed, report, sampler)


def test_a_nearly_silent_start_is_tried_again_with_a_new_seed(tmp_path):
    assert looks_empty(np.full((8, 16), -1.0)) and not looks_empty(np.zeros((8, 16)))
    model = EmptyStartModel(empty=1)
    backend = DeviceBackend(Studio(model, sessions_dir=tmp_path, sampler="x0_clipped"))
    r = backend.start({"pcm": None})
    done = wait(backend, r["job"])
    assert done["state"] == "done" and done["attempt"] == 2 and done["tries"] == 1 + RETRIES
    assert len(model.calls) == 2 and done["result"]["tries"] == 2 and done["result"]["seed"] == model.calls[-1]["seed"]
    meta = json.loads(next(tmp_path.iterdir()).joinpath("meta.json").read_text())
    assert meta["info"]["device_tries"] == 2 and meta["info"]["device_seconds"] >= 0
    assert DeviceBackend(Studio(model, sessions_dir=tmp_path)).recent({})[0]["tries"] == 2   # after a restart


def test_retries_stop_after_two_and_only_for_something_new_with_clipped():
    model = EmptyStartModel(empty=99)                       # every start is silent
    backend = DeviceBackend(Studio(model, sampler="x0_clipped"))
    done = wait(backend, backend.start({"pcm": None})["job"])
    assert done["state"] == "done" and len(model.calls) == 1 + RETRIES and done["result"]["tries"] == 3   # the last runs to the end

    model.calls.clear()                                     # Original: silence from scratch anyway, no retries
    assert wait(backend, backend.start({"pcm": None, "sampler": "notebook"})["job"])["result"]["tries"] == 1
    assert len(model.calls) == 1

    model.calls.clear()                                     # a take is not checked ...
    done = wait(backend, backend.start({"pcm": pcm(tone()), "rate": 48000, "strength": 0.5})["job"])
    assert done["result"]["tries"] == 1 and len(model.calls) == 1

    model.calls.clear()                                     # ... unless the slider is at All new
    done = wait(backend, backend.start({"pcm": pcm(tone()), "rate": 48000, "strength": 1.0})["job"])
    assert done["result"]["tries"] == 3 and len(model.calls) == 3
