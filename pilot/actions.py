"""The action language: what the model may answer, as a grammar and as parsed actions.

A reply is a program: one or more actions, one per line. `wait()` and `done("...")` end a program.
Coordinates are 0..1000 on both axes of the newest screenshot (what Qwen's vision models answer in).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

#: name -> argument kinds ("n" a number 0..1000, "s" a quoted string, "d" a direction, "i" a screen 1..2)
SPEC = {
    "focus": "i", "tap": "nn", "long_press": "nn", "swipe": "nnnn", "tap_text": "s", "scroll": "d", "type": "s",
    "key": "k", "open_app": "s", "open_app_on": "is", "wait": "", "done": "s", "note": "s",
}
TERMINAL = ("wait", "done")
NOTE = "note"          # not an action on the phone: the model's own line about where it stands, kept in the conversation
DIRECTIONS = ("down", "up")
KEYS = ("back", "home", "enter")


@dataclass
class Action:
    name: str
    args: tuple = ()

    def __str__(self) -> str:
        return f"{self.name}({', '.join(_show(a) for a in self.args)})"


@dataclass
class Program:
    actions: list = field(default_factory=list)
    error: str = ""        # what could not be parsed, if anything

    @property
    def terminal(self) -> Action | None:
        return self.actions[-1] if self.actions and self.actions[-1].name in TERMINAL else None

    @property
    def steps(self) -> list:
        return [a for a in self.actions if a.name not in TERMINAL and a.name != NOTE]

    @property
    def note(self) -> str:
        return next((a.args[0] for a in self.actions if a.name == NOTE), "")

    def __str__(self) -> str:
        return "\n".join(str(a) for a in self.actions)


def _show(value) -> str:
    return '"' + value.replace('"', "'") + '"' if isinstance(value, str) else str(value)


def grammar(max_steps: int = 4, allow: tuple = tuple(SPEC), apps: tuple = ()) -> str:
    """An EBNF grammar (xgrammar / GBNF) for a program of at most `max_steps` actions before the ending one.

    `allow` leaves actions out (pure vision: no `tap_text`); `apps` limits `open_app` to known names.
    """
    steps = [name for name in SPEC if name in allow and name not in TERMINAL and name != NOTE]
    rules = {
        "focus": '"focus(" ("1" | "2") ")"',
        "tap": '"tap(" n ", " n ")"', "long_press": '"long_press(" n ", " n ")"',
        "swipe": '"swipe(" n ", " n ", " n ", " n ")"', "tap_text": '"tap_text(" s ")"',
        "scroll": '"scroll(" (' + " | ".join(f'"\\"{d}\\""' for d in DIRECTIONS) + ') ")"',
        "type": '"type(" s ")"', "key": '"key(" (' + " | ".join(f'"\\"{k}\\""' for k in KEYS) + ') ")"',
        "open_app": '"open_app(" ' + ("(" + " | ".join(f'"\\"{a}\\""' for a in apps) + ")" if apps else "s") + ' ")"',
        "open_app_on": '"open_app_on(" ("1" | "2") ", " ' + ("(" + " | ".join(f'"\\"{a}\\""' for a in apps) + ")" if apps else "s") + ' ")"',
    }
    lines = []
    step_alt = " | ".join(name.replace("_", "") for name in steps)
    ending = " | ".join(x for x in ("wait" if "wait" in allow else "", "done" if "done" in allow else "") if x)
    # a program: an ending action alone, or up to max_steps steps and then maybe an ending action or a note
    tail = "(nl (ending | note))?" if NOTE in allow else "(nl ending)?"
    chain = "step"
    for _ in range(max(0, max_steps - 1)):
        chain = f"step (nl {chain})?"
    lines.append(f"root ::= ending | {chain} {tail}" if ending else f"root ::= {chain}")
    lines.append(f"step ::= {step_alt}")
    if ending:
        lines.append(f"ending ::= {ending}")
    for name in steps:
        lines.append(f"{name.replace('_', '')} ::= {rules[name]}")
    if "wait" in allow:
        lines.append('wait ::= "wait()"')
    if "done" in allow:
        lines.append('done ::= "done(" s ")"')
    if NOTE in allow:
        lines.append('note ::= "note(" s ")"')
    lines += ['nl ::= "\\n"', 'n ::= "1000" | [1-9] [0-9] [0-9] | [1-9] [0-9] | [0-9]', 's ::= "\\"" c+ "\\""',
              'c ::= [^"\\\\\\n\\r]']
    return "\n".join(lines) + "\n"


_CALL = re.compile(r"^\s*([a-z_]+)\((.*)\)\s*;?\s*$")
_ARG = re.compile(r'\s*(?:"((?:[^"\\]|\\.)*)"|(-?\d+))\s*(?:,|$)')


def parse(text: str, max_steps: int = 8) -> Program:
    """The actions in a reply. Lines that are not actions are skipped (a model without the grammar may add
    prose); an action that is cut off or wrong ends the program and is named in `error`."""
    program = Program()
    for line in re.split(r"[\n;]+(?=\s*[a-z_]+\()|\n", text or ""):
        line = line.strip().strip("`")
        if not line:
            continue
        match = _CALL.match(line)
        if not match or match.group(1) not in SPEC:
            if re.match(r"^[a-z_]+\(", line):
                program.error = f"not an action: {line[:60]}"
                break
            continue
        name, raw = match.group(1), match.group(2)
        args, pos, bad = [], 0, False
        while pos < len(raw):
            found = _ARG.match(raw, pos)
            if not found:
                bad = True
                break
            args.append(found.group(1).replace('\\"', '"') if found.group(1) is not None else int(found.group(2)))
            pos = found.end()
        kinds = SPEC[name]
        if bad or len(args) != len(kinds) or any(
                (k == "n" and not (isinstance(a, int) and 0 <= a <= 1000))
                or (k == "i" and not (isinstance(a, int) and a in (1, 2)))
                or (k in "sdk" and not isinstance(a, str))
                or (k == "d" and a not in DIRECTIONS) or (k == "k" and a not in KEYS) for k, a in zip(kinds, args)):
            program.error = f"wrong arguments: {line[:60]}"
            break
        program.actions.append(Action(name, tuple(args)))
        if name in TERMINAL or name == NOTE:
            break
        if len(program.steps) > max_steps:
            program.actions.pop()
            break
    if not program.actions and not program.error:
        program.error = "no action in the reply"
    return program
