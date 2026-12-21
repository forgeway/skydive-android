"""Micro-benchmark of single-step VLM decision latency with and without visual pre-caching.

Follows qwen4-omlx benchmarking rules:
- warms the model on the same server with two vision requests first;
- warms the system-prompt prefix so both arms measure a fresh screenshot + user command (not cold rules);
- runs N paired fresh frames back-to-back on the same server and reports median / p90 / token counts.
"""
from __future__ import annotations

import argparse
import io
import json
import statistics
import time
from pathlib import Path

from PIL import Image, ImageDraw

from . import actions as act
from .agent import Config, Turn, render, system_prompt
from .device import APPS, Device, Frame
from .model import DEFAULT_MODEL, Model, image_part


def salted_png(base: Image.Image, seed: int) -> bytes:
    im = base.copy()
    draw = ImageDraw.Draw(im)
    draw.rectangle([2 + (seed * 7) % 300, 782, 10 + (seed * 7) % 300, 792],
                   fill=((seed * 53) % 251, (seed * 97) % 251, (seed * 149) % 251))
    out = io.BytesIO()
    im.save(out, format="PNG")
    return out.getvalue()


def warm_rules(model: Model, system: str) -> None:
    for shade in (64, 128, 192):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (shade, shade, shade)).save(buf, format="PNG")
        model.precache([{"role": "system", "content": system},
                        {"role": "user", "content": [image_part(buf.getvalue())]}])


def measure(model_name: str, base_png: bytes, n: int = 10, thinking: bool = False) -> dict:
    model = Model(model_name, thinking=thinking, temperature=0.6 if thinking else 0.0)
    cfg = Config(session=f"micro-{model_name}-{int(time.time())}", thinking=thinking)
    system = system_prompt(cfg)
    grammar = act.grammar(cfg.max_steps, tuple(k for k in act.SPEC if k != act.NOTE), tuple(APPS))
    base = Image.open(io.BytesIO(base_png)).convert("RGB")
    w, h = base.size

    # Two full vision requests to warm weights + Metal kernels + xgrammar, then establish system prefix
    for k in (9001, 9002):
        f = Frame(salted_png(base, k), 0.0, w, h)
        turns = [Turn("frame", frame=f), Turn("assistant", "wait()"), Turn("user", 'User: "打开设置，把深色模式打开"')]
        model.chat(render(system, turns), grammar=grammar, max_tokens=512 if thinking else 48, thinking=thinking)
    warm_rules(model, system)

    prompts = [
        'User: "打开设置"',
        'User: "打开设置，然后把深色模式打开"',
        'User (still speaking): "打开时钟"',
        'User: "把飞行模式打开"',
        'User: "打开浏览器，访问 example.com"',
    ]
    cold_rows, warm_rows, pre_ms = [], [], []
    for i in range(n):
        ask = prompts[i % len(prompts)]
        # Arm 1: cold frame (rules cached, screenshot NOT pre-cached)
        f_cold = Frame(salted_png(base, 100 + i), 0.0, w, h)
        turns_cold = [Turn("frame", frame=f_cold), Turn("assistant", "wait()"), Turn("user", ask)]
        r_cold = model.chat(render(system, turns_cold), grammar=grammar,
                            max_tokens=512 if thinking else 48, thinking=thinking)

        # Arm 2: visual pre-cache while idle/listening, then user's words arrive
        f_warm = Frame(salted_png(base, 500 + i), 0.0, w, h)
        r_pre = model.precache(render(system, [Turn("frame", frame=f_warm)]))
        pre_ms.append(r_pre.total * 1000)
        turns_warm = [Turn("frame", frame=f_warm), Turn("assistant", "wait()"), Turn("user", ask)]
        r_warm = model.chat(render(system, turns_warm), grammar=grammar,
                            max_tokens=512 if thinking else 48, thinking=thinking)

        for bucket, r in ((cold_rows, r_cold), (warm_rows, r_warm)):
            u = r.usage or {}
            bucket.append({
                "ttft_ms": round(r.ttft * 1000, 1),
                "total_ms": round(r.total * 1000, 1),
                "prefill_ms": round(float(u.get("prompt_eval_duration") or 0) * 1000, 1),
                "gen_ms": round(float(u.get("generation_duration") or 0) * 1000, 1),
                "prompt_tokens": r.prompt_tokens,
                "cached_tokens": r.cached_tokens,
                "output_tokens": r.output_tokens,
                "thinking_chars": len(r.thinking),
                "reply": r.text.strip(),
            })

    def stat(rows: list, key: str) -> dict:
        xs = sorted(r[key] for r in rows)
        return {
            "median": round(statistics.median(xs), 1),
            "min": round(xs[0], 1),
            "p90": round(xs[min(len(xs) - 1, int(len(xs) * 0.9))], 1),
            "mean": round(statistics.mean(xs), 1),
        }

    return {
        "model": model_name,
        "thinking": thinking,
        "n": n,
        "frame_size": [w, h],
        "precache_call_ms_median": round(statistics.median(pre_ms), 1),
        "without_precache": {
            "ttft_ms": stat(cold_rows, "ttft_ms"),
            "total_ms": stat(cold_rows, "total_ms"),
            "prefill_ms": stat(cold_rows, "prefill_ms"),
            "gen_ms": stat(cold_rows, "gen_ms"),
            "cached_tokens": cold_rows[0]["cached_tokens"],
            "prompt_tokens": cold_rows[0]["prompt_tokens"],
            "median_output_tokens": round(statistics.median(r["output_tokens"] for r in cold_rows), 1),
            "samples": cold_rows,
        },
        "with_precache": {
            "ttft_ms": stat(warm_rows, "ttft_ms"),
            "total_ms": stat(warm_rows, "total_ms"),
            "prefill_ms": stat(warm_rows, "prefill_ms"),
            "gen_ms": stat(warm_rows, "gen_ms"),
            "cached_tokens": warm_rows[0]["cached_tokens"],
            "prompt_tokens": warm_rows[0]["prompt_tokens"],
            "median_output_tokens": round(statistics.median(r["output_tokens"] for r in warm_rows), 1),
            "samples": warm_rows,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(prog="pilot.microbench")
    ap.add_argument("--models", default=f"{DEFAULT_MODEL},Qwen3.5-4B-4bit")
    ap.add_argument("--serial", default=None)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--out", default="results/microbench.json")
    args = ap.parse_args()

    dev = Device(args.serial)
    dev.open_app("Settings")
    shot = dev.settle(min_wait=0.8).png
    dev.key("home")
    dev.close()

    results = []
    for name in args.models.split(","):
        res = measure(name.strip(), shot, args.n, args.thinking)
        results.append(res)
        wo, wi = res["without_precache"], res["with_precache"]
        print(
            f"{name:22s} thinking={args.thinking} | "
            f"no-precache: TTFT {wo['ttft_ms']['median']:5.0f} ms, total {wo['total_ms']['median']:5.0f} ms "
            f"(cached {wo['cached_tokens']}/{wo['prompt_tokens']}) -> "
            f"with-precache: TTFT {wi['ttft_ms']['median']:5.0f} ms, total {wi['total_ms']['median']:5.0f} ms "
            f"(cached {wi['cached_tokens']}/{wi['prompt_tokens']}), pre-cache call {res['precache_call_ms_median']:.0f} ms",
            flush=True,
        )
        Model(name.strip()).unload()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print("->", out)


if __name__ == "__main__":
    main()
