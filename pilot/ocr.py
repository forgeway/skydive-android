"""Text on a frame, with where it is: macOS's own recognizer (Vision), 65 ms for a 360x800 frame.

`tap_text("Dark theme")` is resolved here, on the frame the phone shows when the action runs, so a program can
name things on a screen the model has not seen yet.
"""
from __future__ import annotations

import difflib
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

try:
    import Vision
    from Foundation import NSData
except ImportError:          # non-macOS or pyobjc missing: falls back to uiautomator XML when a device is provided
    Vision = None


@dataclass
class Text:
    text: str
    x: float          # center, pixels
    y: float
    width: float
    height: float
    confidence: float


def read(png: bytes, width: int, height: int) -> list:
    """Every line of text on the frame, top to bottom."""
    if Vision is None:
        return []
    data = NSData.dataWithBytes_length_(png, len(png))
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setRecognitionLanguages_(["en-US", "zh-Hans", "ko-KR"])
    request.setUsesLanguageCorrection_(False)
    handler.performRequests_error_([request], None)
    found = []
    for observation in request.results() or []:
        best = observation.topCandidates_(1)[0]
        box = observation.boundingBox()          # 0..1, origin at the bottom left
        found.append(Text(str(best.string()), (box.origin.x + box.size.width / 2) * width,
                          (1 - box.origin.y - box.size.height / 2) * height,
                          box.size.width * width, box.size.height * height, float(best.confidence())))
    return sorted(found, key=lambda t: (t.y, t.x))


_BOUNDS = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")


def parse_uiautomator_xml(xml_text: str) -> list:
    """Pure-stdlib fallback for non-macOS hosts: extract visible labels and centers from `uiautomator dump` XML."""
    start = xml_text.find("<hierarchy")
    if start < 0:
        return []
    try:
        root = ET.fromstring(xml_text[start:])
    except ET.ParseError:
        return []
    found = []
    for node in root.iter("node"):
        label = (node.attrib.get("text") or node.attrib.get("content-desc") or "").strip()
        m = _BOUNDS.search(node.attrib.get("bounds", ""))
        if label and m:
            x1, y1, x2, y2 = (int(g) for g in m.groups())
            found.append(Text(label, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 1.0))
    return sorted(found, key=lambda t: (t.y, t.x))


def find(texts: list, label: str) -> Text | None:
    """The line that is `label`: the same words first, then a line that holds them, then the closest spelling."""
    want = " ".join(label.lower().split())
    if not want:
        return None
    norm = lambda t: " ".join(t.text.lower().split())       # noqa: E731
    same = [t for t in texts if norm(t) == want]
    if same:
        return same[0]
    holds = [t for t in texts if want in norm(t)]
    if holds:
        return min(holds, key=lambda t: len(t.text))
    scored = [(difflib.SequenceMatcher(None, want, norm(t)).ratio(), t) for t in texts]
    scored = [s for s in scored if s[0] >= 0.8]
    return max(scored, key=lambda s: s[0])[1] if scored else None
