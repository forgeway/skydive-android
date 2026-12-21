"""Run spoken tasks on the phone under different settings and write what was measured.

    python -m pilot.bench --tasks dark-theme,airplane --configs A,E --reps 2 --out results/x.jsonl

Every run starts from a reset instance, a system prompt and frames the server has never seen (so no run is
helped by the cache of another), and the words come from a synthesized voice fed in at the pace of speech.
"""
from __future__ import annotations

import argparse
import json
import queue
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

from .agent import Config, Pilot, Recorder
from .asr import Listener
from .device import Device
from .model import DEFAULT_MODEL, Model
from .tasks import BY_ID, TASKS
from .voice import synth

ROOT = Path(__file__).resolve().parents[1]
#: The video's methods, added one at a time.
CONFIGS = {
    "A": ("baseline: the whole utterance, then one action a reply", Config(precache=False, streaming=False, programs=False, tap_text=False)),
    "B": ("A + the idle frame is pre-cached", Config(precache=True, streaming=False, programs=False, tap_text=False)),
    "C": ("B + streaming recognition, acting on partial words", Config(precache=True, streaming=True, programs=False, tap_text=False)),
    "D": ("C + several actions a reply", Config(precache=True, streaming=True, programs=True, tap_text=False)),
    "E": ("D + tap_text (finds a label by itself): the full pilot", Config(precache=True, streaming=True, programs=True, tap_text=True)),
    "F": ("E + note(...): the model keeps its own line on what is done and what is left", Config(notes=True)),
    "G": ("E without the loop guard", Config(guard=False)),
}


def run_one(task, name: str, config: Config, model_name: str, device: Device, listener: Listener, rep: int = 0,
            verbose: bool = False, thinking: bool = False) -> dict:
    stamp = time.strftime("%m%d-%H%M%S")
    folder = ROOT / "runs" / f"{stamp}-{task.id}-{name}"
    device.reset()
    device.salt = random.randrange(1, 10_000_000)
    if task.setup:
        task.setup(device)
    device.key("home") if not task.setup else None
    device.settle(min_wait=0.4)
    config = replace(config, session=f"{stamp}-{random.randrange(10**6)}", thinking=thinking)
    recorder = Recorder(folder, verbose=verbose)
    model = Model(model_name, thinking=thinking, temperature=0.6 if thinking else 0.0)
    pilot = Pilot(device, model, config, recorder)
    pilot.idle()
    utterance = synth(task.say, task.language)
    heard: queue.Queue = queue.Queue()
    listener.decodes.clear()
    t0 = time.perf_counter()
    recorder.start(t0)
    recorder.event("speech", at=0.0, text=task.say, ends=round(utterance.speech_end, 2))
    thread = listener.listen(utterance, heard, t0, streaming=config.streaming)
    result = pilot.run(heard, timeout=task.timeout)
    thread.join(timeout=10)
    ok, found = task.check(device)
    decides = [e for e in recorder.events if e["kind"] == "decide"]
    hears = [e for e in recorder.events if e["kind"] == "heard"]
    row = {
        "task": task.id, "level": task.level, "config": name, "model": model_name, "rep": rep, "thinking": thinking,
        "ok": bool(ok), "found": found, "outcome": result["outcome"], "heard": result["heard"],
        "speech_end": round(utterance.speech_end, 2),
        "first_partial": hears[0]["t"] if hears and not hears[0]["final"] else None,
        "final_at": next((e["t"] for e in hears if e["final"]), None),
        "first_action": result["first_action"],
        "lead": round(result["first_action"] - utterance.speech_end, 2) if result["first_action"] else None,
        "ended": result["ended"], "after_speech": round(result["ended"] - utterance.speech_end, 2),
        "decisions": result["decisions"],
        "actions": sum(1 for e in recorder.events if e["kind"] == "act"),
        "decide_ms": [e["ms"] for e in decides], "decide_why": [e["why"] for e in decides],
        "decide_cached": [e["cached"] for e in decides], "decide_prompt": [e["prompt"] for e in decides],
        "model_ms": sum(e["ms"] for e in decides),
        "asr_decodes": len(listener.decodes), "asr_ms": round(sum(d[1] for d in listener.decodes) * 1000),
        "folder": folder.name,
    }
    recorder.save(pilot.turns, **row, config_detail=asdict(config))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(prog="pilot.bench")
    parser.add_argument("--tasks", default="all", help="ids separated by commas, a level (simple, medium, complex, duplex) or all")
    parser.add_argument("--configs", default="E")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--out", default="")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--asr-step", type=float, default=0.3)
    args = parser.parse_args()
    wanted = args.tasks.split(",")
    tasks = [t for t in TASKS if args.tasks == "all" or t.id in wanted or t.level in wanted]
    unknown = [w for w in wanted if w != "all" and w not in BY_ID and w not in {t.level for t in TASKS}]
    if unknown:
        raise SystemExit(f"no such task or level: {unknown}")
    out = Path(args.out) if args.out else ROOT / "results" / f"bench-{time.strftime('%m%d-%H%M%S')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    device = Device(args.serial)
    listener = Listener(step=args.asr_step)
    listener.warm("zh")
    Model(args.model).chat([{"role": "user", "content": "hi"}], max_tokens=1)      # loads the model
    for rep in range(args.reps):
        for task in tasks:
            for name in args.configs.split(","):
                description, config = CONFIGS[name]
                try:
                    row = run_one(task, name, config, args.model, device, listener, rep, args.verbose, args.thinking)
                except Exception as error:  # noqa: BLE001 - one broken run does not end the series
                    row = {"task": task.id, "level": task.level, "config": name, "model": args.model, "rep": rep,
                           "ok": False, "outcome": f"error: {type(error).__name__}: {error}"}
                with out.open("a") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                lead = row.get("lead")
                print(f"{row['task']:14s} {name} {'PASS' if row['ok'] else 'FAIL'}  first action {row.get('first_action')}s "
                      f"({'%+.2f' % lead if lead is not None else '-'} s vs end of speech)  done {row.get('ended')}s  "
                      f"decisions {row.get('decisions')}  {row.get('outcome')} | {str(row.get('found'))[:70]}", flush=True)
    device.close()
    print("->", out)


if __name__ == "__main__":
    main()
