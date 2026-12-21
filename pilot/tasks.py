"""Spoken instructions with a check of the phone afterwards. Each starts from a freshly reset instance."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Callable

from . import ocr
from .device import Device

LAUNCHER = "com.android.launcher3"


@dataclass
class Task:
    id: str
    level: str                       # simple | medium | complex | duplex
    say: str
    check: Callable                  # (Device) -> (ok, what was found)
    language: str = "zh"
    setup: Callable | None = None    # (Device) -> None, after the reset
    timeout: float = 75.0


def _top_is(package: str) -> Callable:
    def check(device: Device) -> tuple:
        top = device.top()
        return top.startswith(package + "/"), f"in front: {top}"
    return check


def _night(device: Device) -> bool:
    return "yes" in device.sh("cmd uimode night")


def _setting(device: Device, name: str) -> str:
    return device.sh(f"settings get global {name}").strip()


def _screen_text(device: Device) -> str:
    frame = device.settle(min_wait=0.3)
    return " | ".join(t.text for t in ocr.read(frame.png, frame.width, frame.height))


def dark(device: Device) -> tuple:
    return _night(device), f"night mode: {'yes' if _night(device) else 'no'}"


def airplane(device: Device) -> tuple:
    value = _setting(device, "airplane_mode_on")
    return value == "1", f"airplane_mode_on={value}"


def stopwatch_runs(device: Device) -> tuple:
    top = device.top()
    first = device.frame()
    time.sleep(0.8)
    moving = device.frame().png != first.png
    text = _screen_text(device)
    return top.startswith("com.android.deskclock/") and moving, f"in front: {top}; display moving: {moving}; text: {text[:80]}"


def alarm_0730(device: Device) -> tuple:
    rows = device.sh("content query --uri content://com.android.deskclock/alarms")
    found = [r for r in rows.splitlines() if re.search(r"hour=7, minutes=30,", r)]
    return bool(found) and "enabled=1" in found[0], f"alarms at 7:30: {len(found)}" + (f" ({'on' if 'enabled=1' in found[0] else 'off'})" if found else "")


def contact_tom(device: Device) -> tuple:
    rows = device.sh("content query --uri content://com.android.contacts/data --projection data1")
    digits = re.sub(r"[^0-9\n]", "", rows)
    return "Tom" in rows and "5551234" in digits, f"Tom in contacts: {'Tom' in rows}; number: {'5551234' in digits}"


def example_page(device: Device) -> tuple:
    text = _screen_text(device)
    return "Example Domain" in text, f"on screen: {text[:90]}"


def airplane_dark_home(device: Device) -> tuple:
    a, n, top = _setting(device, "airplane_mode_on"), _night(device), device.top()
    return a == "1" and n and top.startswith(LAUNCHER + "/"), f"airplane={a}, night={'yes' if n else 'no'}, in front: {top}"


def alarm_tab(device: Device) -> tuple:
    top, text = device.top(), _screen_text(device)
    return top.startswith("com.android.deskclock/") and ("8:30" in text or "9:00" in text), f"in front: {top}; text: {text[:90]}"


def open_settings_first(device: Device) -> None:
    device.open_app("Settings")
    device.settle(min_wait=0.6)


TASKS = [
    Task("open-settings", "simple", "打开设置", _top_is("com.android.settings")),
    Task("open-clock", "simple", "打开时钟", _top_is("com.android.deskclock")),
    Task("open-files", "simple", "Open the files app", _top_is("com.android.documentsui"), language="en"),
    Task("go-home", "simple", "回到主屏幕", _top_is(LAUNCHER), setup=open_settings_first),
    Task("dark-theme", "medium", "打开设置，然后把深色模式打开", dark),
    Task("airplane", "medium", "把飞行模式打开", airplane),
    Task("stopwatch", "medium", "打开时钟，切换到秒表，然后开始计时", stopwatch_runs),
    Task("browse", "medium", "打开浏览器，访问 example.com", example_page),
    Task("alarm", "complex", "打开时钟，新建一个早上七点半的闹钟", alarm_0730, timeout=120),
    Task("contact", "complex", "Create a new contact named Tom, with the phone number 5551234", contact_tom, language="en", timeout=120),
    Task("three-things", "complex", "打开设置，把飞行模式打开，再把深色模式打开，最后回到主屏幕", airplane_dark_home, timeout=120),
    Task("change-mind", "duplex", "打开设置，不对，打开时钟", _top_is("com.android.deskclock")),
    Task("two-clauses", "duplex", "打开时钟，然后切换到闹钟页面", alarm_tab),
]
BY_ID = {task.id: task for task in TASKS}
