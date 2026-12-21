"""Command line:
  python -m pilot.cli say   "打开设置"                  # typed instruction
  python -m pilot.cli voice "打开设置，把深色模式打开"   # full streaming ASR + early-action loop
"""
from __future__ import annotations

import argparse
import json
import queue
import time
from pathlib import Path

from .agent import Config, Pilot, Recorder, typed
from .device import Device
from .model import DEFAULT_MODEL, Model

RUNS = Path(__file__).resolve().parents[1] / "runs"


def main() -> None:
    parser = argparse.ArgumentParser(prog="pilot")
    sub = parser.add_subparsers(dest="command", required=True)
    say_p = sub.add_parser("say", help="one instruction as typed text")
    voice_p = sub.add_parser("voice", help="one spoken instruction fed through streaming Whisper")
    voice_p.add_argument("--lang", default="zh", choices=["zh", "en"])
    for p in (say_p, voice_p):
        p.add_argument("text")
        p.add_argument("--serial", default=None, help="adb serial (default: first connected device)")
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--no-precache", action="store_true")
        p.add_argument("--no-programs", action="store_true")
        p.add_argument("--no-tap-text", action="store_true")
        p.add_argument("--no-grammar", action="store_true")
        p.add_argument("--thinking", action="store_true")
        p.add_argument("--home", action="store_true", help="press Home first")
    args = parser.parse_args()
    device = Device(args.serial)
    device.prepare()
    if args.home:
        device.key("home")
        device.settle()
    config = Config(
        precache=not args.no_precache,
        streaming=(args.command == "voice"),
        programs=not args.no_programs,
        tap_text=not args.no_tap_text,
        grammar=not args.no_grammar,
        thinking=args.thinking,
    )
    folder = RUNS / time.strftime("%m%d-%H%M%S")
    recorder = Recorder(folder, verbose=True)
    pilot = Pilot(device, Model(args.model, thinking=args.thinking), config, recorder)
    pilot.idle()
    if args.command == "voice":
        from .asr import Listener
        from .voice import synth

        listener = Listener()
        listener.warm(args.lang)
        utt = synth(args.text, args.lang)
        heard: queue.Queue = queue.Queue()
        t0 = time.perf_counter()
        recorder.start(t0)
        thread = listener.listen(utt, heard, t0, streaming=True)
        result = pilot.run(heard)
        thread.join(timeout=10)
    else:
        recorder.start()
        result = pilot.run(typed(args.text))
    recorder.save(pilot.turns, **result)
    print(json.dumps(result, ensure_ascii=False), "->", folder)
    device.close()


if __name__ == "__main__":
    main()
