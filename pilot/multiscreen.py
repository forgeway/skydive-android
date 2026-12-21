"""Two side-by-side Android emulators seen as one dual-screen workspace (`CompositeDevice`), plus dual-screen tasks.

Screen 1 (`devices[0]`) sits on the left (`x < 500`), Screen 2 (`devices[1]`) on the right (`x >= 500`), separated
by a 12-px divider and topped with a 24-px header bar ("SCREEN 1" / "SCREEN 2"). `Pilot` drives `CompositeDevice`
with the same loop as a single phone (`Config(screens=2)`).
"""
from __future__ import annotations

import base64
import concurrent.futures
import io
import queue
import random
import re
import time
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw

from .agent import Config, Pilot, Recorder
from .asr import Listener
from .device import Device, Frame
from .model import DEFAULT_MODEL, Model
from .voice import synth

HEADER = 24
GAP = 12


def stitch(left: Frame, right: Frame, active: int = 1, salt: int = 0) -> Frame:
    """Two 360x800 frames side by side with clear screen headers -> one 732x824 PNG."""
    im1, im2 = left.image(), right.image()
    w, h = im1.size
    canvas = Image.new("RGB", (w * 2 + GAP, h + HEADER), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    for idx, x0 in ((1, 0), (2, w + GAP)):
        bar = (46, 108, 220) if idx == active else (52, 58, 70)
        draw.rectangle([x0, 0, x0 + w - 1, HEADER - 1], fill=bar)
        draw.text((x0 + 12, 6), f"SCREEN {idx} ({'LEFT' if idx == 1 else 'RIGHT'})", fill=(255, 255, 255))
    canvas.paste(im1, (0, HEADER))
    canvas.paste(im2, (w + GAP, HEADER))
    if salt:
        canvas.putpixel((0, 0), (salt % 251, salt // 251 % 251, salt // 63001 % 251))
    out = io.BytesIO()
    canvas.save(out, format="PNG")
    return Frame(out.getvalue(), time.perf_counter(), canvas.width, canvas.height)


class CompositeDevice:
    """Two `Device` instances presented to `Pilot` as one dual-monitor surface."""

    def __init__(self, left: Device, right: Device):
        self.devices = (left, right)
        self.active = 1
        self.sub_w, self.sub_h = left.width, left.height
        self.width = self.sub_w * 2 + GAP
        self.height = self.sub_h + HEADER
        self.salt = 0
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    @property
    def current(self) -> Device:
        return self.devices[self.active - 1]

    def focus(self, index: int) -> None:
        self.active = 1 if index <= 1 else 2

    def frame(self) -> Frame:
        f1 = self._pool.submit(self.devices[0].frame)
        f2 = self._pool.submit(self.devices[1].frame)
        left, right = f1.result(), f2.result()
        self.sub_w, self.sub_h = left.width, left.height
        self.width, self.height = self.sub_w * 2 + GAP, self.sub_h + HEADER
        return stitch(left, right, self.active, self.salt)

    def settle(self, min_wait: float = 0.1, quiet: float = 0.05, timeout: float = 1.5) -> Frame:
        f1 = self._pool.submit(self.devices[0].settle, min_wait, quiet, timeout)
        f2 = self._pool.submit(self.devices[1].settle, min_wait, quiet, timeout)
        return stitch(f1.result(), f2.result(), self.active, self.salt)

    def px(self, x: int, y: int) -> tuple:
        return (min(self.width - 1, max(0, round(x * self.width / 1000))),
                min(self.height - 1, max(0, round(y * self.height / 1000))))

    def _route_px(self, x: int, y: int) -> tuple:
        """Composite pixel `(x, y)` -> `(sub_device, local_x, local_y)` and updates `active`."""
        if x < self.sub_w + GAP // 2:
            self.active = 1
            lx = min(self.sub_w - 1, max(0, x))
        else:
            self.active = 2
            lx = min(self.sub_w - 1, max(0, x - (self.sub_w + GAP)))
        ly = min(self.sub_h - 1, max(0, y - HEADER))
        return self.current, lx, ly

    def tap(self, x: int, y: int) -> None:
        dev, lx, ly = self._route_px(x, y)
        dev.tap(lx, ly)

    def long_press(self, x: int, y: int, ms: int = 700) -> None:
        dev, lx, ly = self._route_px(x, y)
        dev.long_press(lx, ly, ms)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, ms: int = 250) -> None:
        dev, lx1, ly1 = self._route_px(x1, y1)
        _, lx2, ly2 = self._route_px(x2, y2)
        dev.swipe(lx1, ly1, lx2, ly2, ms)

    def scroll(self, direction: str) -> None:
        self.current.scroll(direction)

    def type(self, text: str) -> None:
        self.current.type(text)

    def key(self, name: str) -> None:
        self.current.key(name)

    def open_app(self, name: str) -> str:
        return self.current.open_app(name)

    def reset(self) -> None:
        f1 = self._pool.submit(self.devices[0].reset)
        f2 = self._pool.submit(self.devices[1].reset)
        f1.result()
        f2.result()
        self.active = 1

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        for d in self.devices:
            d.close()


def _show_card(device: Device, html: str) -> None:
    uri = "data:text/html;base64," + base64.b64encode(html.encode()).decode()
    device.sh(f"am start -a android.intent.action.VIEW -n org.chromium.webview_shell/.WebViewBrowserActivity -d '{uri}' >/dev/null 2>&1")
    device.settle(min_wait=1.2)


def dual_tasks() -> list:
    """Three two-screen tasks: two parallel apps, dual-screen settings + stopwatch, and cross-screen visual reading."""
    code = "7392614"

    def setup_home_both(comp: CompositeDevice) -> None:
        for d in comp.devices:
            d.key("home")
        comp.settle(min_wait=0.4)

    def setup_code_card(comp: CompositeDevice) -> None:
        html = (
            "<html><body style='font-family:sans-serif;padding:28px;background:#fff;color:#111'>"
            "<h2 style='margin:0 0 16px'>Directory Card</h2>"
            "<p style='font-size:22px;margin:8px 0'>Name: <b>Leo</b></p>"
            f"<p style='font-size:26px;margin:8px 0'>Phone: <b>{code}</b></p>"
            "</body></html>"
        )
        _show_card(comp.devices[0], html)
        comp.devices[1].key("home")
        comp.settle(min_wait=0.6)

    def check_two_apps(comp: CompositeDevice) -> tuple:
        t1, t2 = comp.devices[0].top(), comp.devices[1].top()
        ok = t1.startswith("com.android.settings/") and t2.startswith("com.android.deskclock/")
        return ok, f"screen1={t1}, screen2={t2}"

    def check_dark_and_files(comp: CompositeDevice) -> tuple:
        night = "yes" in comp.devices[0].sh("cmd uimode night")
        t2 = comp.devices[1].top()
        return night and t2.startswith("com.android.documentsui/"), f"screen1 night={night}, screen2={t2}"

    def check_cross_contact(comp: CompositeDevice) -> tuple:
        rows = comp.devices[1].sh("content query --uri content://com.android.contacts/data --projection data1")
        digits = re.sub(r"[^0-9\n]", "", rows)
        ok = "Leo" in rows and code in digits
        return ok, f"screen2 Leo={'Leo' in rows}, {code}={code in digits}"

    return [
        ("dual-open", "左边屏幕打开设置，右边屏幕打开时钟", "zh", setup_home_both, check_two_apps, 60.0),
        ("dual-dark-files", "把左边屏幕调成深色模式，右边屏幕打开文件管理", "zh", setup_home_both, check_dark_and_files, 90.0),
        ("dual-cross-read", "On Screen 2, create a contact named Leo with the phone number shown on Screen 1",
         "en", setup_code_card, check_cross_contact, 120.0),
    ]


def main() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(prog="pilot.multiscreen")
    ap.add_argument("--left", default="emulator-5600")
    ap.add_argument("--right", default="emulator-5602")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--out", default="results/multiscreen.jsonl")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    comp = CompositeDevice(Device(args.left), Device(args.right))
    listener = Listener(step=0.3)
    listener.warm("zh")
    Model(args.model).chat([{"role": "user", "content": "hi"}], max_tokens=1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]

    for tid, say, lang, setup, check, timeout in dual_tasks():
        if args.tasks != "all" and tid not in args.tasks.split(","):
            continue
        stamp = time.strftime("%m%d-%H%M%S")
        folder = root / "runs" / f"{stamp}-{tid}"
        comp.reset()
        comp.salt = random.randrange(1, 10_000_000)
        setup(comp)
        cfg = Config(screens=2, session=f"{stamp}-{random.randrange(10**6)}")
        rec = Recorder(folder, verbose=args.verbose)
        pilot = Pilot(comp, Model(args.model), cfg, rec)
        pilot.idle()
        utt = synth(say, lang)
        heard: queue.Queue = queue.Queue()
        listener.decodes.clear()
        t0 = time.perf_counter()
        rec.start(t0)
        rec.event("speech", at=0.0, text=say, ends=round(utt.speech_end, 2))
        th = listener.listen(utt, heard, t0, streaming=True)
        res = pilot.run(heard, timeout=timeout)
        th.join(timeout=10)
        ok, found = check(comp)
        decides = [e for e in rec.events if e["kind"] == "decide"]
        row = {
            "task": tid, "screens": 2, "model": args.model, "ok": bool(ok), "found": found,
            "outcome": res["outcome"], "speech_end": round(utt.speech_end, 2),
            "first_action": res["first_action"],
            "lead": round(res["first_action"] - utt.speech_end, 2) if res["first_action"] else None,
            "ended": res["ended"], "decisions": res["decisions"],
            "decide_ms": [e["ms"] for e in decides], "folder": folder.name,
        }
        rec.save(pilot.turns, **row, config_detail=asdict(cfg))
        with out.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{tid:16s} {'PASS' if ok else 'FAIL'}  first={row['first_action']}s ({row['lead']:+.2f}s)  "
              f"done={row['ended']}s  decisions={row['decisions']} | {found}", flush=True)
    comp.close()
    print("->", out)


if __name__ == "__main__":
    main()
