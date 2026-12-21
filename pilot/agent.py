"""The pilot: what was heard and what the screen shows go in, actions on the phone come out.

One conversation with the model, only ever added to at its end, so that the server's cache holds what comes
before the newest message:

    system                      the rules and the action language
    user   [frame]              the screen while idle        <- read into the cache before anyone speaks
    assistant  wait()
    user   User (still speaking): "打开设置，然后"            <- a partial transcript: may be acted on at once
    assistant  open_app("Settings")
    user   [frame] (+ what was heard meanwhile, + notes about actions that failed)
    assistant  tap_text("Display") ...

Only the newest frame is sent as a picture; an older one is the words "[screenshot]". With eight frames in the
conversation the model tapped the wrong row of the newest one (measured, README "What went wrong"); with one
it does not, and a step costs the same, because a new frame has to be read in either case.

The four methods of the video are switches in `Config`, so each can be measured on its own.
"""
from __future__ import annotations

import difflib
import io
import json
import queue
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from . import actions as act
from . import ocr
from .device import APPS, Device, DeviceError, Frame
from .model import Model, image_part

PUNCTUATION = "，。！？、,.!?;；:： \t\n"


@dataclass
class Config:
    precache: bool = True       # the idle frame is read into the model's cache before the user speaks
    streaming: bool = True      # partial transcripts are acted on (off: only the finished utterance)
    programs: bool = True       # a reply may hold several actions (off: one action a reply)
    max_steps: int = 4
    tap_text: bool = True       # the action that finds a label on the screen by itself
    grammar: bool = True        # the reply is forced into the action grammar
    thinking: bool = False
    guard: bool = True          # an action that was already run on the same screen is not run again
    notes: bool = False         # a program may end with note("..."): the model's own line on what is done and what is left
    early: bool = True          # the first action runs as soon as its line is written, while the model writes the rest
    screens: int = 1            # 1 for one phone, 2 for two side-by-side screens (Screen 1 left, Screen 2 right)
    max_decisions: int = 24     # per utterance
    max_tokens: int = 96
    session: str = ""           # benchmarks: named in the system prompt, so nothing of an earlier run is in the cache


@dataclass
class Heard:
    """What the recognizer has for the utterance so far."""
    text: str
    final: bool = False
    at: float = 0.0             # seconds since the utterance began


@dataclass
class Turn:
    """One message of the conversation. A frame is rendered as a picture only while it is the newest one."""
    role: str                       # frame | user | assistant
    text: str = ""
    frame: Frame | None = None


def system_prompt(config: Config) -> str:
    apps = ", ".join(f'"{name}"' for name in APPS)
    lines = [
        "You are the hands of a voice assistant. You see "
        + ("two Android phone screens side by side (Screen 1 on the left, Screen 2 on the right; English interface)"
           if config.screens > 1 else "the screen of an Android phone (English interface)")
        + " and you get what the user says, sometimes before they have finished the sentence. You act on the phone.",
        "",
        "Reply with a program and nothing else: " + ("one to %d actions, one per line." % config.max_steps
                                                     if config.programs else "exactly one action."),
        "",
        "Actions",
        "tap(x, y)              tap a point of the newest screenshot: x 0 (left) to 1000 (right), y 0 (top) to 1000 (bottom)",
    ]
    if config.screens > 1:
        lines.append("focus(1)               or focus(2): choose Screen 1 (left) or Screen 2 (right) BEFORE open_app, tap_text, scroll, type or key (for example: focus(2) on the line before open_app(\"Clock\")); tap(x, y) chooses its screen by x (< 500 is Screen 1, >= 500 is Screen 2)")
    if config.tap_text:
        lines.append('tap_text("label")      tap the text with these words; it is looked for on the screen at that moment and '
                     "scrolled to if needed, so it also works on a screen you have not seen yet")
    lines += [
        "long_press(x, y)",
        "swipe(x1, y1, x2, y2)  drag from the first point to the second",
        'scroll("down")         show what is further down; scroll("up") the other way',
        'type("text")           type into the focused field (ASCII only)',
        'key("back")            also "home" and "enter"',
        (f"open_app_on(n, name)   open an app on Screen n (1 or 2) and focus it; name is one of {apps}"
         if config.screens > 1 else f"open_app(name)         name is one of {apps}"),
        "wait()                 do nothing: the user has not said enough yet, or nothing is left to do",
        'done("what you did")   the request is fulfilled, or it cannot be done (say why, in the user\'s language)',
    ]
    if config.notes:
        lines.append('note("...")            last line of a program, for yourself: what is done by now and what is still to do')
    lines += [
        "",
        "Rules",
        "- Do what the user asked and nothing more. Their words may be Chinese; the phone's labels are English.",
        '- "(still speaking)" means more words will follow. Act at once on what is already certain to be needed '
        '("open settings and ..." -> open_app("Settings")). If it is not yet clear what to do, reply wait().',
        "- While the user is still speaking, only go to places (apps, pages). Text or numbers they dictate are typed "
        "after the sentence is finished: words heard halfway may still change.",
        "- After your actions you get the new screenshot. Go on until the request is fulfilled, then reply done(...).",
        '- Earlier screenshots are shown as "[screenshot]": only the newest one is a picture.',
        "- A switch that already has the wanted state is left as it is.",
    ]
    if config.tap_text:
        lines.append("- For anything that has a label use tap_text, also when the label is not on the screenshot (a list "
                     "entry further down, the next page): it scrolls by itself. Use tap(x, y) for what has no label: "
                     "a switch, an icon, a field.")
    if config.programs:
        lines.append("- Put several actions in one program when the later ones do not need a screen you have not seen: "
                     + ("tap_text works on any screen, tap(x, y) only on the screenshot you have."
                        if config.tap_text else "type and then key(\"enter\"), for example."))
    lines.append('- A note such as "did not change the screen" means the action failed: try another way, do not repeat it.')
    if config.notes:
        lines.append("- When the request takes more than one reply, end every program with note(...): the parts of the "
                     "request that are done, then the parts still to do. You see your notes later, not your thoughts.")
    if config.session:
        lines += ["", f"(session {config.session})"]
    return "\n".join(lines)


def render(system: str, turns: list) -> list:
    """The conversation as chat messages, with only the newest frame as a picture."""
    newest = max((i for i, turn in enumerate(turns) if turn.role == "frame"), default=-1)
    messages = [{"role": "system", "content": system}]
    for index, turn in enumerate(turns):
        if turn.role != "frame":
            messages.append({"role": turn.role, "content": turn.text})
        elif index == newest:
            messages.append({"role": "user", "content": [image_part(turn.frame.png)] + (
                [{"type": "text", "text": turn.text}] if turn.text else [])})
        else:
            messages.append({"role": "user", "content": "[screenshot]" + ("\n" + turn.text if turn.text else "")})
    return messages


def speech_text(words: str, final: bool, first: bool, whole: bool = False) -> str:
    if whole:
        return (f'User (has finished speaking; this is the whole request, as it was heard in the end): "{words.strip()}"\n'
                "You have already acted on its first words. Go on from the screen as it is.")
    who = "User" if first else "User goes on"
    return f'{who}{"" if final else " (still speaking)"}: "{words.strip()}"'


def _letters(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch not in PUNCTUATION)


def remainder(done: str, text: str, final: bool = False) -> tuple:
    """What `text` says beyond `done`, the words the conversation already holds: (the new words, whole).

    Partial transcripts only grow, so the new words are the tail. The finished transcript is given whole
    (`whole` is true) when the conversation holds a part of it: the parts were cut where the recognizer
    happened to stop ("把飞" + "行模式打开"), and the finished one comes from a larger model that may have heard
    other words ("5 million" was "5551234"). The model then has the request in one piece."""
    if not done:
        return text, False
    if final:
        return ("", False) if _letters(text) == _letters(done) else (text, True)
    if text.startswith(done):
        return text[len(done):], False
    blocks = [b for b in difflib.SequenceMatcher(None, done, text, autojunk=False).get_matching_blocks() if b.size]
    if not blocks:
        return text, False
    last = blocks[-1]
    return text[min(len(text), last.b + last.size + len(done) - (last.a + last.size)):], False


class Recorder:
    """What happened in one run, with times since the utterance began, and the frames."""

    def __init__(self, folder: Path | None = None, verbose: bool = False):
        self.folder, self.verbose = folder, verbose
        self.events: list = []
        self.t0 = time.perf_counter()
        self._frames = 0
        if folder:
            folder.mkdir(parents=True, exist_ok=True)

    def start(self, t0: float | None = None) -> None:
        self.t0 = time.perf_counter() if t0 is None else t0

    def now(self) -> float:
        return time.perf_counter() - self.t0

    def event(self, kind: str, at: float | None = None, **data) -> dict:
        entry = {"t": round(self.now() if at is None else at, 3), "kind": kind, **data}
        self.events.append(entry)
        if self.verbose:
            shown = " ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in data.items())
            print(f"[{entry['t']:7.2f}s] {kind:9s} {shown[:220]}", flush=True)
        return entry

    def frame(self, frame: Frame, label: str = "") -> str:
        self._frames += 1
        name = f"{self._frames:02d}{'-' + label if label else ''}.png"
        if self.folder:
            (self.folder / name).write_bytes(frame.png)
        return name

    def save(self, turns: list | None = None, **summary) -> None:
        """Write the timeline, and the conversation as it stands (each frame as `convo-NN.png`)."""
        if not self.folder:
            return
        (self.folder / "timeline.json").write_text(json.dumps({"summary": summary, "events": self.events},
                                                              ensure_ascii=False, indent=1))
        shown, pictures = [], 0
        for turn in turns or []:
            entry = {"role": turn.role, "text": turn.text}
            if turn.frame is not None:
                pictures += 1
                entry["file"] = f"convo-{pictures:02d}.png"
                (self.folder / entry["file"]).write_bytes(turn.frame.png)
            shown.append(entry)
        if shown:
            (self.folder / "convo.json").write_text(json.dumps(shown, ensure_ascii=False, indent=1))


def load_turns(folder: Path) -> list:
    """The conversation a run saved, to ask the model again about any point of it."""
    turns = []
    for entry in json.loads((folder / "convo.json").read_text()):
        frame = None
        if entry.get("file"):
            png = (folder / entry["file"]).read_bytes()
            width, height = Image.open(io.BytesIO(png)).size
            frame = Frame(png, 0.0, width, height)
        turns.append(Turn(entry["role"], entry.get("text", ""), frame))
    return turns


class Pilot:
    def __init__(self, device: Device, model: Model, config: Config | None = None, recorder: Recorder | None = None):
        self.device, self.model = device, model
        self.config = config or Config()
        self.rec = recorder or Recorder()
        self.system = system_prompt(self.config)
        self.turns: list = []             # the conversation after the system prompt
        self.frame: Frame | None = None
        self.frame_in_convo = False       # the conversation ends with this frame and an ending reply to it
        self._system_read = False
        allow = tuple(name for name in act.SPEC
                      if (name != "tap_text" or self.config.tap_text)
                      and (name != act.NOTE or self.config.notes)
                      and (name != "focus" or self.config.screens > 1)
                      and (name != "open_app_on" or self.config.screens > 1)
                      and (name != "open_app" or self.config.screens == 1))
        steps = self.config.max_steps if self.config.programs else 1
        self.grammar = act.grammar(steps, allow, tuple(APPS)) if self.config.grammar else None
        self.grammar_speaking = (
            act.grammar(steps, tuple(n for n in allow if n != "done"), tuple(APPS))
            if self.config.grammar else None
        )

    # -- the screen while nobody speaks --
    def idle(self) -> Frame:
        """Take the frame of the idle phone and, with `precache`, have the model read it now."""
        frame = self.device.frame()
        if self.frame is None or frame.png != self.frame.png:
            self.frame, self.frame_in_convo = frame, False
        if not self._system_read:
            # The rules are read once, as on any server that has answered this pilot before: every later
            # request then starts after them. With a picture, because the server keeps a prompt without one
            # apart; and twice, with two pictures, because it keeps the end of the rules only once it has seen
            # two requests part ways there.
            for shade in (96, 160):
                blank = io.BytesIO()
                Image.new("RGB", (64, 64), (shade, shade, shade)).save(blank, format="PNG")
                self.model.precache([{"role": "system", "content": self.system},
                                     {"role": "user", "content": [image_part(blank.getvalue())]}])
            self._system_read = True
        if self.config.precache and not self.frame_in_convo:
            reply = self.model.precache(render(self.system, self.turns + [Turn("frame", frame=self.frame)]))
            self.rec.event("precache", ms=round(reply.total * 1000), cached=reply.cached_tokens, prompt=reply.prompt_tokens)
        return self.frame

    # -- one question to the model --
    def _ask(self, turns: list, why: str, first_line=None, speaking: bool = False) -> tuple:
        """One reply of the model. `first_line(action)` is called as soon as the reply's first line is a
        complete action on the phone, while the rest of the reply is still being written."""
        told = []

        def on_line(line: str) -> None:
            if first_line and not told:
                told.append(line)
                found = act.parse(line, 1)
                if found.steps and not found.error:
                    first_line(found.steps[0])

        grammar = self.grammar_speaking if speaking else self.grammar
        reply = self.model.chat(render(self.system, turns), grammar=grammar, thinking=self.config.thinking,
                                max_tokens=self.config.max_tokens if not self.config.thinking else 1200,
                                on_line=on_line if first_line else None)
        program = act.parse(reply.text, self.config.max_steps if self.config.programs else 1)
        if speaking and program.terminal and program.terminal.name == "done":
            program.actions[-1] = act.Action("wait")
        self.rec.event("decide", why=why, ms=round(reply.total * 1000), ttft=round(reply.ttft * 1000),
                       cached=reply.cached_tokens, prompt=reply.prompt_tokens, out=reply.output_tokens,
                       reply=reply.text.strip(), error=reply.error or program.error,
                       prefill=round(float(reply.usage.get("prompt_eval_duration") or 0) * 1000),
                       **({"thinking_chars": len(reply.thinking)} if reply.thinking else {}))
        return reply, program

    # -- doing --
    def _perform(self, action: act.Action, frame: Frame) -> str:
        """Run one action on the phone. Returns a note when it could not be done, else ''."""
        name, args = action.name, action.args
        try:
            if name == "focus":
                self.device.focus(args[0])
            elif name == "tap":
                self.device.tap(*self.device.px(*args))
            elif name == "long_press":
                self.device.long_press(*self.device.px(*args))
            elif name == "swipe":
                self.device.swipe(*self.device.px(args[0], args[1]), *self.device.px(args[2], args[3]))
            elif name == "scroll":
                self.device.scroll(args[0])
            elif name == "type":
                self.device.type(args[0])
            elif name == "key":
                self.device.key(args[0])
            elif name == "open_app":
                if not self.device.open_app(args[0]):
                    return f'open_app: there is no app "{args[0]}"'
            elif name == "open_app_on":
                self.device.focus(args[0])
                if not self.device.open_app(args[1]):
                    return f'open_app_on: there is no app "{args[1]}"'
            elif name == "tap_text":
                return self._tap_text(args[0], frame)
        except DeviceError as error:
            return f"{action}: {error}"
        return ""

    def _ocr_active(self, frame: Frame) -> list:
        texts = ocr.read(frame.png, frame.width, frame.height)
        if not texts and ocr.Vision is None and hasattr(self.device, "_run"):
            raw = self.device._run("exec-out", "uiautomator", "dump", "/dev/tty", timeout=15)
            texts = ocr.parse_uiautomator_xml(raw)
        if self.config.screens <= 1:
            return texts
        left = getattr(self.device, "active", 1) == 1
        mid = frame.width / 2
        return [t for t in texts if t.y > 24 and ((t.x < mid) if left else (t.x >= mid))]

    def _tap_text(self, label: str, frame: Frame, scrolls: int = 3) -> str:
        """Tap the text `label`: on this frame, else further down, else further up (the list may have been
        scrolled past it)."""
        moves = 0
        for direction in ("down", "up"):
            for _ in range(scrolls if direction == "down" else 2 * scrolls):
                hit = ocr.find(self._ocr_active(frame), label)
                if hit:
                    self.device.tap(round(hit.x), round(hit.y))
                    if moves:
                        self.rec.event("scrolled", label=label, times=moves)
                    return ""
                self.device.scroll(direction)
                moved = self.device.settle()
                moves += 1
                if moved.png == frame.png:
                    break                  # the end of the list in this direction
                frame = moved
        hit = ocr.find(self._ocr_active(frame), label)
        if hit:
            self.device.tap(round(hit.x), round(hit.y))
            self.rec.event("scrolled", label=label, times=moves)
            return ""
        return f'tap_text: no text "{label}" on this page, also not further down or up'

    def _execute(self, steps: list, seen: Frame, interrupted=lambda: False, early: tuple | None = None) -> tuple:
        """Run the steps of a program. Stops at an action that fails or changes nothing, at coordinates meant
        for a screen that is gone, and when the user says something new. `early`: the first step was already
        put on the phone while the reply was still being written, (its note, when). Returns (the frame after, notes)."""
        frame, notes, changed = seen, [], False
        for index, action in enumerate(steps):
            if changed and action.name in ("tap", "long_press", "swipe"):
                self.rec.event("replan", why=f"{action} was written for the screen before", skipped=len(steps) - index)
                break
            if index == 0 and early is not None:
                note, started = early
            else:
                started = self.rec.now()
                note = self._perform(action, frame)
            if note:
                notes.append(note)
                self.rec.event("act", action=str(action), failed=note, ms=round((self.rec.now() - started) * 1000))
                frame = self.device.settle()
                break
            after = self.device.settle()
            same = after.png == frame.png
            self.rec.event("act", action=str(action), ms=round((self.rec.now() - started) * 1000),
                           frame=self.rec.frame(after, action.name), **({"no_change": True} if same else {}))
            if same and action.name not in ("type", "focus"):
                notes.append(f"{action} did not change the screen")
                frame = after
                break
            if action.name != "focus":
                changed = changed or not same
            frame = after
            if interrupted() and index + 1 < len(steps):
                self.rec.event("interrupt", skipped=len(steps) - index - 1)
                break
        return frame, notes

    # -- one utterance --
    def run(self, heard: "queue.Queue[Heard]", timeout: float = 90.0) -> dict:
        """Follow one utterance from its first word until what it asks for is done. `heard` brings the
        recognizer's results: growing text, then one with `final`."""
        cfg, rec = self.config, self.rec
        text, final = "", False
        committed = ""                # the words the conversation holds, as they were heard then
        asked = None                  # the words the last wait() answered
        pending = None                # (frame, notes) after actions: the model is asked again at once
        told_end = False
        decisions = first_action = 0
        tried: dict = {}              # frame -> the first actions already run on it (the loop guard)
        done_actions: list = []       # every program's first action, in order
        guarded = 0
        said_first = False
        outcome = ""
        deadline = time.monotonic() + timeout
        if self.frame is None:
            self.idle()

        def take(block: bool) -> bool:
            nonlocal text, final
            got = False
            while True:
                try:
                    item = heard.get(timeout=0.05) if block and not got else heard.get_nowait()
                except queue.Empty:
                    return got
                if item.final or cfg.streaming:
                    if item.text != text or item.final != final:
                        rec.event("heard", at=None, text=item.text, final=item.final, spoken_at=round(item.at, 2))
                    text, final, got = item.text, item.final, True

        def new_words() -> str:
            return remainder(committed, text, final)[0].strip(PUNCTUATION)

        def circling(action: str) -> bool:
            """Two actions taking turns: A B A, and now B again."""
            seq = done_actions + [action]
            return len(seq) >= 4 and seq[-4] == seq[-2] != seq[-1] == seq[-3]

        def blocked(action: str, frame: Frame) -> str:
            """Why the loop guard does not let this action run on this frame, or ''."""
            if not cfg.guard:
                return ""
            if tried.get(frame.key, []).count(action) >= 2:        # once more on the same screen is a fair retry
                return "same screen"
            return "circling" if circling(action) else ""

        early: list = []              # the first action of the reply being written, once it is on the phone

        def start_early(action) -> None:
            nonlocal first_action
            if blocked(str(action), seen):
                return
            started = rec.now()
            early.append((self._perform(action, seen), started))
            if not first_action:
                first_action = started

        def fresh_words() -> bool:
            take(False)
            return bool(new_words())

        while time.monotonic() < deadline and decisions < cfg.max_decisions:
            take(False)
            words = new_words()
            if pending is None:
                if not words or (words == asked and not final) or (not final and not cfg.streaming):
                    if final and not words and not told_end and committed and outcome == "wait":
                        words = ""            # the model waits for words that will not come: tell it
                    elif final and (not words or words == asked):
                        break
                    else:
                        take(True)
                        continue
                tail = [] if self.frame_in_convo else [Turn("frame", frame=self.frame), Turn("assistant", "wait()")]
                said = speech_text(words, final, not committed, remainder(committed, text, final)[1]) if words \
                    else "(The user has finished speaking.)"
                told_end = told_end or not words
                turns = self.turns + tail + [Turn("user", said)]
                seen = self.frame
                early.clear()
                reply, program = self._ask(turns, "words", start_early if cfg.early else None, speaking=not final)
            else:
                seen, notes = pending
                extra = [f"Note: {note}." for note in notes]
                if words:
                    extra.append(speech_text(words, final, not committed, remainder(committed, text, final)[1]))
                turns = self.turns + [Turn("frame", "\n".join(extra), seen)]
                early.clear()
                reply, program = self._ask(turns, "frame", start_early if cfg.early else None, speaking=not final)
                self.frame = seen
            decisions += 1
            ending = program.terminal
            if pending is None and not program.steps and (ending is None or ending.name == "wait") and words and not final:
                asked = words                 # nothing to do yet: the words stay out of the conversation and may grow
                outcome = "wait"
                continue
            first = str(program.steps[0]) if program.steps else ""
            why = blocked(first, seen) if first and not early else ""
            if why:
                # The loop guard: the same action on the same screen for the third time, or actions going in
                # circles. The action is not run; the model is told, on the same frame (which the server still
                # has, so asking again is a short request).
                guarded += 1
                rec.event("guard", action=first, why=why)
                if guarded > 2:
                    outcome = "stuck"         # told twice, and the same again: better to stop than to flail
                    break
                self.turns = turns + [Turn("assistant", str(program))]
                committed, asked = text, None
                pending = (seen, [(f"{first} was already done twice on this screen and did not help" if why == "same screen" else
                                   f"{first} again would be going in circles ({', '.join((done_actions + [first])[-4:])})")
                                  + "; it was not done. Do something different, or reply done(...) and say what stops you"])
                outcome = "acting"
                continue
            self.turns = turns + [Turn("assistant", str(program) or "wait()")]
            committed, asked, pending = text, None, None
            if program.steps:
                tried.setdefault(seen.key, []).append(first)
                done_actions.append(first)
                if not first_action:
                    first_action = rec.now()
                if not said_first:
                    said_first = True
                    rec.event("first_action", at=first_action, action=first, early=bool(early))
                frame, notes = self._execute(program.steps, seen, fresh_words if cfg.streaming else lambda: False,
                                             early[0] if early else None)
                self.frame, self.frame_in_convo = frame, False
                if ending is None or notes or new_words():
                    pending = (frame, notes)
                    outcome = "acting"
                    continue
            else:
                self.frame_in_convo = True
            outcome = ending.name if ending else "wait"
            if ending and ending.name == "done":
                rec.event("done", message=ending.args[0])
            if final and not new_words() and (outcome == "done" or told_end or not committed):
                break
        else:
            outcome = "timeout" if time.monotonic() >= deadline else "too many decisions"
        if outcome not in ("done", "wait", "stuck", "timeout", "too many decisions"):
            outcome = "stopped"
        rec.event("end", outcome=outcome, decisions=decisions)
        return {"outcome": outcome, "decisions": decisions, "first_action": round(first_action, 3) if first_action else None,
                "ended": round(rec.now(), 3), "heard": text}


def typed(text: str) -> "queue.Queue[Heard]":
    """An utterance that arrives whole, as typed text."""
    source: queue.Queue = queue.Queue()
    source.put(Heard(text, True, 0.0))
    return source
