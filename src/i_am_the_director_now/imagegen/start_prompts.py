"""The prompts of the starting image's Fit and Generate requests as editable files (post-S13 S1), the PE way.

The words live in ``config/guidance/tasks/`` beside the sheet views' (``imagegen/sheet_prompts.py``):

* ``start-fit.md`` - the edit prompt that fills a fitted photo's empty margins. Placeholders: ``{image}`` (the photo on
  its canvas, in the model's own words: "image 1" for FLUX.2 [klein], "Picture 1" for Qwen-Image-Edit) and
  ``{sides}`` (where the margins are: "left and right" or "top and bottom").
* ``start-generate.md`` - the prompt that makes a starting image. Placeholders: ``{text}`` (what the Owner typed),
  ``{photos}`` (the actors' pictures, e.g. "image 1 and image 2") and ``{cast}`` (who is in which picture, e.g.
  "image 1 shows Wren"). A line that starts with ``[actors]`` is kept only when cast actors are sent, ``[no-actors]``
  only when not.

**Overrides** (``steering/guidance.py``): a file at the same relative path under ``<config dir>/guidance/`` replaces the
shipped one at the next request; an unreadable or invalid override is not used (the shipped file applies and the error
is recorded), and an empty one is not used either (a request needs a prompt). The app only reads these files.

**Template.** HTML comments are removed; every remaining line is kept (or dropped by its condition) and the kept lines
are joined with one space; then the placeholders are filled. Anything else is kept as written.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from i_am_the_director_now.steering.guidance import OVERRIDE, START_FIT, START_GENERATE, TASKS_DIR, GuideLibrary

FIT_TASK = START_FIT
GENERATE_TASK = START_GENERATE
TASKS = (FIT_TASK, GENERATE_TASK)
CONDITIONS = ("actors", "no-actors")
PLACEHOLDERS = ("image", "sides", "text", "photos", "cast")
MAX_TEXT_CHARS = 1000  # what the Owner types for Generate (FLUX.2 [klein] reads up to 512 tokens)
_CONDITION_RE = re.compile(r"^\[(" + "|".join(CONDITIONS) + r")\]\s*")
_PLACEHOLDER_RE = re.compile(r"\{(" + "|".join(PLACEHOLDERS) + r")\}")
_SPACE_RE = re.compile(r"\s+")


class StartPromptError(RuntimeError):
    """No usable template (the shipped file is missing too); the message is user-facing."""


class TextRejected(ValueError):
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
    """The template of ``task``: the Owner's valid, non-empty override, else the shipped file."""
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
        raise StartPromptError(f"the prompt template config\\guidance\\{TASKS_DIR}\\{task}.md is missing or invalid")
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


def render(template: Template, *, conditions: frozenset[str] = frozenset(), **values: str) -> str:
    """The template's kept lines joined with one space, its placeholders filled from ``values``."""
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
        if all(n in conditions for n in needs) and line:
            kept.append(line)
    joined = " ".join(kept)
    return _PLACEHOLDER_RE.sub(lambda m: values.get(m.group(1), m.group(0)), joined).strip()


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
    return render(template, conditions=frozenset({"actors" if actor_names else "no-actors"}), text=text,
                  photos=joined(pictures), cast=cast)  # fmt: skip
