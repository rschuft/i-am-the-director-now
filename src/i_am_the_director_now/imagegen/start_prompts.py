"""The prompts of the starting image's Fit and Generate requests as editable files, the PE way.

The words live in ``config/guidance/tasks/``:

* ``start-fit.md`` - the edit prompt that fills a fitted photo's empty margins. Placeholders: ``{image}`` (the photo on
  its canvas, in the model's own words: "image 1" for FLUX.2 [klein]) and
  ``{sides}`` (where the margins are: "left and right" or "top and bottom").
* ``start-generate.md`` - the prompt that makes a starting image. Placeholders: ``{text}`` (what the user typed),
  ``{photos}`` (the actors' pictures, e.g. "image 1 and image 2") and ``{cast}`` (who is in which picture, e.g.
  "image 1 shows Wren"). A line that starts with ``[actors]`` is kept only when cast actors are sent, ``[no-actors]``
  only when not. ``{count}`` (how many actors, in words: "one person", "two people") and a line that
  starts with ``[each-actor]``, kept once per actor in order with ``{name}`` (the actor's name) and ``{picture}``
  (the actor's picture, e.g. "image 1") filled for that actor (no line without actors).

**Overrides** (``steering/guidance.py``): a file at the same relative path under ``<config dir>/guidance/`` replaces the
shipped one at the next request; an unreadable or invalid override is not used (the shipped file applies and the error
is recorded), and an empty one is not used either (a request needs a prompt). The app only reads these files.

**Template.** HTML comments are removed; every remaining line is kept (or dropped by its condition) and the kept lines
are joined with one space; then the placeholders are filled. Anything else is kept as written.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.domain.user_error import UserError
from i_am_the_director_now.steering.guidance import OVERRIDE, START_FIT, START_GENERATE, TASKS_DIR, GuideLibrary

_log = logging.getLogger("i_am_the_director_now.imagegen.start")

FIT_TASK = START_FIT
GENERATE_TASK = START_GENERATE
TASKS = (FIT_TASK, GENERATE_TASK)
CONDITIONS = ("actors", "no-actors", "each-actor")
EACH = "each-actor"  # not a condition of the request: the line is repeated per actor (S1b)
PLACEHOLDERS = ("image", "sides", "text", "photos", "cast", "count", "name", "picture")
COUNT_WORDS = {1: "one person", 2: "two people", 3: "three people", 4: "four people"}
MAX_TEXT_CHARS = 1000  # what the user types for Generate (FLUX.2 [klein] reads up to 512 tokens)
_CONDITION_RE = re.compile(r"^\[(" + "|".join(CONDITIONS) + r")\]\s*")
_PLACEHOLDER_RE = re.compile(r"\{(" + "|".join(PLACEHOLDERS) + r")\}")
_SPACE_RE = re.compile(r"\s+")


def library_for(settings: Any) -> GuideLibrary:
    """The shipped files and the user's overrides of a launch (settings without them: the clone's shipped files)."""
    shipped = getattr(settings, "default_guidance_dir", None)
    if shipped is None:
        from i_am_the_director_now.settings import find_repo_root

        shipped = find_repo_root() / "config" / "guidance"
    return GuideLibrary(Path(shipped), getattr(settings, "guidance_override_dir", None))


class StartPromptError(UserError, RuntimeError):
    """No usable template (the shipped file is missing too); the message is user-facing."""


class TextRejected(UserError, ValueError):
    """The Generate text cannot be used; the message is user-facing."""


@dataclass(frozen=True)
class Template:
    task: str
    text: str
    file: str  # e.g. "tasks/start-fit.md" or "tasks/start-fit.md (override)"
    errors: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {"task": self.task, "files": [self.file], "errors": list(self.errors)}


def load(library: GuideLibrary, task: str) -> Template:
    """The template of ``task``: the user's valid, non-empty override, else the shipped file."""
    if task not in TASKS:
        raise ValueError(f"no starting-image task {task!r}")
    guide = library.guide(TASKS_DIR, task)
    errors = [guide.error] if guide.error else []
    if not guide.text:  # an empty override (an invalid one already fell back to the shipped file), or none shipped
        shipped = GuideLibrary(library.shipped_root, None).guide(TASKS_DIR, task)
        if shipped.text:
            errors.append(f"{guide.path}: an empty override is not used (a request needs a prompt)")
        guide = shipped
    if not guide.text:
        _log.warning("config\\guidance\\%s\\%s.md is missing or invalid", TASKS_DIR, task)
        raise StartPromptError("one of the app's own prompt files is missing or cannot be used; update the app, then try "
                               "again")  # fmt: skip
    return Template(task, guide.text, guide.path + (" (override)" if guide.source == OVERRIDE else ""), tuple(errors))


def text_of(raw: Any) -> str:
    """The Generate text as it is used: whitespace collapsed; refused when empty or too long."""
    if not isinstance(raw, str):
        raise TextRejected("describe the starting image in words")
    text = _SPACE_RE.sub(" ", raw).strip()
    if not text:
        raise TextRejected("describe the starting image in words")
    if len(text) > MAX_TEXT_CHARS:
        raise TextRejected(f"the description is longer than {MAX_TEXT_CHARS} characters")
    if any(ord(ch) < 32 for ch in text):
        raise TextRejected("the description has control characters")
    return text


def render(template: Template, *, conditions: frozenset[str] = frozenset(), each: list[dict[str, str]] | None = None,
           **values: str) -> str:
    """The template's kept lines joined with one space, its placeholders filled from ``values``; an ``[each-actor]``
    line once per entry of ``each``, filled from ``values`` and that entry."""
    kept = []
    for raw in template.text.splitlines():
        line = raw.strip()
        if not line:
            continue
        needs = []
        while True:
            match = _CONDITION_RE.match(line)
            if match is None:
                break
            needs.append(match.group(1))
            line = line[match.end():]
        if not line or not all(n in conditions for n in needs if n != EACH):
            continue
        for entry in (each or []) if EACH in needs else [{}]:
            filled = values | entry
            kept.append(_PLACEHOLDER_RE.sub(lambda m, f=filled: f.get(m.group(1), m.group(0)), line))
    return " ".join(kept).strip()


def names(word: str, count: int, start: int = 1) -> list[str]:
    """The model's names of ``count`` pictures from ``start``: ``["image 1", "image 2"]``."""
    return [f"{word} {start + i}" for i in range(count)]


def joined(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def fit_prompt(template: Template, word: str, sides: str) -> str:
    return render(template, image=names(word, 1)[0], sides=sides)


def generate_prompt(template: Template, word: str, text: str, actor_names: list[str]) -> str:
    """``text`` with, for cast actors (one picture each, in order), who is in which picture."""
    pictures = names(word, len(actor_names))
    cast = joined([f"{picture} shows {name}" for picture, name in zip(pictures, actor_names)])
    each = [{"name": name, "picture": picture} for picture, name in zip(pictures, actor_names)]
    return render(template, conditions=frozenset({"actors" if actor_names else "no-actors"}), each=each, text=text,
                  photos=joined(pictures), cast=cast, count=COUNT_WORDS.get(len(actor_names), str(len(actor_names))))  # fmt: skip
