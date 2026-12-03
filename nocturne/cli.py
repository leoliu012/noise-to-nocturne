"""Command line: python -m nocturne {gui,agent,devices} [options]

Examples
  python -m nocturne gui                                   # stand-in model, opens in the browser
  python -m nocturne gui --model team_model:load --checkpoint models/v6 --sampler x0_clipped
  python -m nocturne agent --strength 0.5 --echo           # hands-free: listen, think, play
  python -m nocturne agent --file examples/twinkle_rough.wav --once
  python -m nocturne devices                               # list microphones and speakers
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .engine import Studio
from .model_api import load_model
from .standin import StandIn


def add_model_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("model")
    g.add_argument("--model", help="module:factory returning a PianoModel (default: the stand-in)")
    g.add_argument("--checkpoint", help="passed to the model factory as checkpoint=...")
    g.add_argument("--baseline", help="module:factory returning the GMM baseline as a PianoModel")
    g.add_argument("--baseline-checkpoint", help="passed to the baseline factory as checkpoint=...")
    g.add_argument("--device", default=None, help="passed to the factories as device=... (e.g. cuda, mps, cpu)")
    g.add_argument("--sampler", default=None,
                   help="for models that offer several samplers, the default one "
                        "(team_model: notebook or x0_clipped; default: the model's first)")
    g.add_argument("--samples", help="folder of precomputed samples (see nocturne/samples.py)")
    g.add_argument("--sessions-dir", default="sessions", help="where takes and results are saved ('' = off)")
    g.add_argument("--standin-delay", type=float, default=0.0,
                   help="stand-in only: pretend to work this many seconds (to test progress and Stop)")


def build_studio(args) -> Studio:
    # Make modules in the current folder importable (e.g. --model team_model:load).
    if str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    model = (load_model(args.model, checkpoint=args.checkpoint, device=args.device) if args.model
             else StandIn(simulate_seconds=args.standin_delay))
    baseline = (load_model(args.baseline, checkpoint=args.baseline_checkpoint, device=args.device)
                if args.baseline else None)
    return Studio(model, baseline, samples=args.samples, sessions_dir=args.sessions_dir or None,
                  sampler=args.sampler)


def prepare_windows_console() -> None:
    """On Windows, let the console understand the escape codes the agent uses to redraw its status line,
    and print UTF-8 (the level meter uses block characters) where the output is not a console window,
    for example in Git Bash. Does nothing on other systems."""
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)              # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)   # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass


def main(argv=None) -> int:
    prepare_windows_console()
    parser = argparse.ArgumentParser(prog="python -m nocturne", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    gui = sub.add_parser("gui", help="start the Gradio GUI")
    add_model_args(gui)
    gui.add_argument("--port", type=int, default=7860)
    gui.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow other computers on the network")
    gui.add_argument("--share", action="store_true", help="public Gradio link (needed on Colab)")
    gui.add_argument("--no-browser", action="store_true")

    agent = sub.add_parser("agent", help="hands-free agent: microphone in, speaker out")
    add_model_args(agent)
    agent.add_argument("--strength", type=float, default=0.5, help="0 = stay close to the take, 1 = from scratch")
    agent.add_argument("--seed", type=int, default=None, help="fixed seed (default: a new one each time)")
    agent.add_argument("--route", choices=["direct", "melody"], default="direct",
                       help="melody: track the pitch first (for humming and whistling)")
    agent.add_argument("--which", choices=["model", "baseline"], default="model")
    agent.add_argument("--once", action="store_true", help="one take, one answer, then exit")
    agent.add_argument("--file", help="use this recording instead of the microphone")
    agent.add_argument("--scratch", action="store_true", help="do not listen: generate from scratch and play")
    agent.add_argument("--echo", action="store_true", help="play the take back before the answer")
    agent.add_argument("--push-to-talk", action="store_true", help="Enter starts and stops a take")
    agent.add_argument("--no-cues", action="store_true", help="no chimes")
    agent.add_argument("--no-play", action="store_true", help="do not use the speaker (results are still saved)")
    agent.add_argument("--input-device", default=None, help="microphone index or name (see: devices)")
    agent.add_argument("--output-device", default=None, help="speaker index or name")
    agent.add_argument("--max-seconds", type=float, default=12.0, help="longest take")
    agent.add_argument("--silence", type=float, default=1.5, help="seconds of quiet that end a take")

    sub.add_parser("devices", help="list microphones and speakers")

    args = parser.parse_args(argv)
    if args.command == "devices":
        from .agent import _sd
        print(_sd().query_devices())
        return 0
    try:
        studio = build_studio(args)
    except ValueError as exc:  # e.g. a --sampler the model does not offer
        parser.error(str(exc))
    if args.command == "gui":
        from .app import launch
        launch(studio.model, studio.baseline, samples=args.samples, sessions_dir=args.sessions_dir or None,
               sampler=studio.sampler, server_name=args.host, server_port=args.port, share=args.share,
               inbrowser=not args.no_browser)
        return 0
    from .agent import run_agent
    return run_agent(args, studio)
