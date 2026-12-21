"""Android ADB device driver: frames in, actions out.

Works with any standard Android Studio AVD, standalone SDK emulator, or physical ADB phone. High-DPI frames
(e.g. 1080x2400) are downscaled before VLM/OCR inference while touch events map back to physical pixels.
"""
from __future__ import annotations

import hashlib
import io
import os
import shlex
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from . import settings as cfg_mod

#: What `open_app` knows: the name the model uses -> (package, other names people say)
APPS = {
    "Settings": ("com.android.settings", ("设置", "settings")),
    "Files": ("com.android.documentsui", ("文件", "文件管理", "files")),
    "Browser": ("org.chromium.webview_shell", ("浏览器", "browser")),
    "Clock": ("com.android.deskclock", ("时钟", "闹钟", "clock")),
    "Contacts": ("com.android.contacts", ("联系人", "通讯录", "contacts")),
}
#: Packages a trimmed AOSP image may disable to save memory; `prepare()` ensures they are enabled.
ENABLE = ("com.android.deskclock", "com.android.contacts")
KEYCODES = {"back": 4, "home": 3, "enter": 66}


def find_adb(explicit: str = "adb") -> str:
    """Find `adb` on PATH or inside standard Android SDK locations."""
    if explicit != "adb" or shutil.which(explicit):
        return explicit
    roots = [
        os.environ.get("ANDROID_HOME", ""),
        os.environ.get("ANDROID_SDK_ROOT", ""),
        os.path.expanduser("~/.local/share/skydive-android/android-sdk"),
        os.path.expanduser("~/Library/Android/sdk"),
        os.path.expanduser("~/Android/Sdk"),
    ]
    for root in roots:
        if root:
            cand = Path(root) / "platform-tools" / "adb"
            if cand.is_file():
                return str(cand)
    return explicit


def connected_serials(adb: str = "adb") -> list[str]:
    """Serials of online `adb` devices, in order."""
    exe = find_adb(adb)
    try:
        out = subprocess.run([exe, "devices"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    serials = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            serials.append(parts[0])
    return serials


def default_serial(adb: str = "adb") -> str:
    """First connected adb serial, or 'emulator-5554' when none is up yet."""
    found = connected_serials(adb)
    return found[0] if found else "emulator-5554"


@dataclass
class Frame:
    png: bytes
    at: float                      # time.perf_counter() when it was taken
    width: int = 0
    height: int = 0

    @property
    def key(self) -> str:
        return hashlib.sha1(self.png).hexdigest()[:16]

    def image(self) -> Image.Image:
        return Image.open(io.BytesIO(self.png)).convert("RGB")


class DeviceError(RuntimeError):
    pass


class Device:
    def __init__(self, serial: str | None = None, adb: str | None = None, adb_server_socket: str | None = None,
                 max_frame_side: int = 800):
        acfg = cfg_mod.load().android
        self.adb = find_adb(adb or acfg.adb)
        self.adb_socket = acfg.adb_server_socket if adb_server_socket is None else adb_server_socket
        self.serial = serial or acfg.serial or default_serial(self.adb)
        self.width, self.height = 360, 800
        self.phys_w, self.phys_h = 360, 800   # physical screen pixels on the AVD/phone (e.g. 1080x2400 on a stock AVD)
        self.max_frame_side = max_frame_side  # caps VLM image tokens while preserving exact touch coordinate scaling
        self.salt = 0                  # benchmarks: marks one pixel, so a frame of this run was never seen before
        self._shell = None
        self._lock = threading.Lock()

    def _env(self) -> dict[str, str] | None:
        if not self.adb_socket:
            return None
        env = dict(os.environ)
        env["ADB_SERVER_SOCKET"] = self.adb_socket
        return env

    # -- plumbing --
    def _run(self, *args: str, binary: bool = False, timeout: float = 30):
        out = subprocess.run([self.adb, "-s", self.serial, *args], capture_output=True, timeout=timeout, env=self._env())
        return out.stdout if binary else out.stdout.decode(errors="replace")

    def sh(self, command: str, timeout: float = 30) -> str:
        """One command in a kept `adb shell` (8 ms instead of 27 for an `adb shell ...` of its own)."""
        with self._lock:
            if self._shell is None or self._shell.poll() is not None:
                self._shell = subprocess.Popen([self.adb, "-s", self.serial, "shell"], stdin=subprocess.PIPE,
                                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                               env=self._env())
            marker = f"__vp_{time.monotonic_ns()}__"
            self._shell.stdin.write(f"{command}; echo {marker}\n")
            self._shell.stdin.flush()
            lines, deadline = [], time.monotonic() + timeout
            while time.monotonic() < deadline:
                line = self._shell.stdout.readline()
                if not line:
                    raise DeviceError(f"the adb shell of {self.serial} ended")
                if line.strip() == marker:
                    return "".join(lines)
                lines.append(line)
            raise DeviceError(f"no answer to {command[:60]!r} in {timeout:.0f} s")

    def close(self) -> None:
        if self._shell is not None:
            try:
                self._shell.stdin.close()
                self._shell.terminate()
            except OSError:
                pass
            self._shell = None

    # -- looking --
    def _grab(self) -> bytes:
        png = self._run("exec-out", "screencap", "-p", binary=True)
        if not png.startswith(b"\x89PNG"):
            raise DeviceError(f"no frame from {self.serial}: {png[:60]!r}")
        return png

    def _frame(self, png: bytes) -> Frame:
        image = Image.open(io.BytesIO(png))
        self.phys_w, self.phys_h = image.size
        resized = False
        if self.max_frame_side and max(self.phys_w, self.phys_h) > self.max_frame_side:
            scale = self.max_frame_side / max(self.phys_w, self.phys_h)
            new_size = (max(1, round(self.phys_w * scale)), max(1, round(self.phys_h * scale)))
            image = image.convert("RGB").resize(new_size, Image.Resampling.BILINEAR)
            resized = True
        self.width, self.height = image.size
        if self.salt or resized:
            image = image.convert("RGB")
            if self.salt:
                image.putpixel((0, 0), (self.salt % 251, self.salt // 251 % 251, self.salt // 63001 % 251))
            out = io.BytesIO()
            image.save(out, format="PNG")
            png = out.getvalue()
        return Frame(png, time.perf_counter(), self.width, self.height)

    def frame(self) -> Frame:
        return self._frame(self._grab())

    def settle(self, min_wait: float = 0.1, quiet: float = 0.05, timeout: float = 1.5) -> Frame:
        """The frame once the screen stopped changing: two frames in a row that are the same."""
        time.sleep(min_wait)
        start, last = time.monotonic(), self._grab()
        while time.monotonic() - start < timeout:
            time.sleep(quiet)
            now = self._grab()
            if now == last:
                break
            last = now
        return self._frame(last)

    def top(self) -> str:
        """The package and activity in front, e.g. `com.android.settings/.Settings`."""
        out = self.sh("dumpsys activity activities | grep -m1 -E 'topResumedActivity|mResumedActivity'")
        parts = [p for p in out.split() if "/" in p]
        return parts[0].rstrip("}") if parts else ""

    # -- acting --
    def px(self, x: int, y: int) -> tuple:
        """A point the model named (0..1000 on both axes) as pixels of this screen."""
        return (min(self.width - 1, max(0, round(x * self.width / 1000))),
                min(self.height - 1, max(0, round(y * self.height / 1000))))

    def _phys(self, x: int, y: int) -> tuple[int, int]:
        """Scale frame pixel `(x, y)` to the device's physical touch resolution (`phys_w x phys_h`)."""
        px = min(self.phys_w - 1, max(0, round(x * self.phys_w / max(1, self.width))))
        py = min(self.phys_h - 1, max(0, round(y * self.phys_h / max(1, self.height))))
        return px, py

    def tap(self, x: int, y: int) -> None:
        px, py = self._phys(x, y)
        self.sh(f"input tap {px} {py}")

    def long_press(self, x: int, y: int, ms: int = 700) -> None:
        px, py = self._phys(x, y)
        self.sh(f"input swipe {px} {py} {px} {py} {ms}")

    def swipe(self, x1: int, y1: int, x2: int, y2: int, ms: int = 250) -> None:
        px1, py1 = self._phys(x1, y1)
        px2, py2 = self._phys(x2, y2)
        self.sh(f"input swipe {px1} {py1} {px2} {py2} {ms}")

    def scroll(self, direction: str) -> None:
        """Show what is further `down` or `up`: the finger moves the other way."""
        x, top, bottom = self.width // 2, int(self.height * 0.3), int(self.height * 0.72)
        if direction == "down":
            self.swipe(x, bottom, x, top)
        else:
            self.swipe(x, top, x, bottom)

    def type(self, text: str) -> None:
        if not text.isascii():
            raise DeviceError("only ASCII can be typed (adb `input text`)")
        self.sh("input text " + shlex.quote(text.replace(" ", "%s")))

    def key(self, name: str) -> None:
        self.sh(f"input keyevent {KEYCODES[name]}")

    def open_app(self, name: str) -> str:
        """Start the app called `name` (or one of its other names). Returns its package, '' when unknown."""
        wanted = name.strip().lower()
        for app, (package, others) in APPS.items():
            if wanted == app.lower() or wanted in others:
                self.sh(f"monkey -p {package} -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1")
                return package
        return ""

    def reset(self) -> None:
        """Restore the device to a clean baseline via emulator snapshot ('skydive_clean') or adb state cleanup."""
        self.close()
        snap = self._run("emu", "avd", "snapshot", "load", "skydive_clean", timeout=30)
        if "OK" in snap:
            time.sleep(1.0)
            self.prepare()
            return
        self.prepare()
        self.sh("cmd uimode night no; settings put global airplane_mode_on 0")
        for pkg in ("com.android.contacts", "com.android.deskclock", "org.chromium.webview_shell"):
            self.sh(f"pm clear {pkg} >/dev/null 2>&1 || true")
        for _, (pkg, _) in APPS.items():
            self.sh(f"am force-stop {pkg} >/dev/null 2>&1 || true")
        self.key("home")

    def prepare(self) -> None:
        """Once per fresh instance: the apps the image disabled, no animations (a frame settles sooner)."""
        for package in ENABLE:
            self.sh(f"pm enable {package} >/dev/null 2>&1")
        for name in ("window_animation_scale", "transition_animation_scale", "animator_duration_scale"):
            self.sh(f"settings put global {name} 0")
