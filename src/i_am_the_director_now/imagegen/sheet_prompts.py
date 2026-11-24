"""The reference-sheet view prompts as editable files (post-S13 C2b), in the director guidance's layout (PE).

The words of every sheet view's edit prompt live in ``config/guidance/tasks/`` as the task ``sheet-views``:

* ``sheet-views.md`` - the prompt every view uses, a template (below);
* ``sheet-views.<view>.md`` - one per view (``face``, ``front``, ``three-quarter``, ``side``, ``back``): what that view
  shows, put in the template's ``{view}``.

The Owner overrides any of them the PE way (``steering/guidance.py``): a file at the same relative path under
``<config dir>/guidance/`` (``.local\\config\\guidance\\tasks\\``, or under ``IATDN_STATE_ROOT``) replaces the shipped
one at the next sheet job. An override that is unreadable or invalid (control characters, chat-template tokens, over
4,000 characters) is not used and is reported with the view; an empty override of the template is not used either (a
view needs a prompt), an empty view file makes ``{view}`` empty. The app only reads these files.

**Template.** HTML comments are removed (each file cites its sources in one). Every remaining line is a sentence or
more; the kept lines are joined with one space. A line that starts with a condition is kept only when it holds:
``[outfit]`` (a separate outfit picture is sent), ``[no-outfit]``, ``[pose]`` (a pose guide is sent last),
``[no-pose]``. Placeholders: ``{view}`` (the view's file), ``{photos}`` (every picture of the actor, e.g.
"Picture 1 and Picture 2"), ``{face}`` (the face picture), ``{outfit}`` (the outfit picture; the face picture when
there is none), ``{guide}`` (the pose guide picture). The names follow the model's own ("Picture 1" for
Qwen-Image-Edit, "image 1" for FLUX.2 [klein]). Anything else is kept as written. With the camera-angle LoRA fused, the
LoRA's own words for the view (``recipe.ANGLE_PROMPTS``, its trained trigger) are put first by the app.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from i_am_the_director_now.steering.guidance import OVERRIDE, SHEET_VIEWS, TASKS_DIR, GuideLibrary

TASK = SHEET_VIEWS
VIEW_NAMES = {"face": "face", "front": "front", "three_quarter": "three-quarter", "side": "side", "back": "back"}
CONDITIONS = ("outfit", "no-outfit", "pose", "no-pose")
PLACEHOLDERS = ("view", "photos", "face", "outfit", "guide")
_CONDITION_RE = re.compile(r"^\[(" + "|".join(CONDITIONS) + r")\]\s*")
_PLACEHOLDER_RE = re.compile(r"\{(" + "|".join(PLACEHOLDERS) + r")\}")


class SheetPromptError(RuntimeError):
    """No usable sheet prompt template (the shipped file is missing too); the message is user-facing."""


@dataclass(frozen=True)
class Templates:
    """The sheet prompts as they apply to one job."""

    main: str
    views: dict[str, str]  # sheet view kind -> its text
    files: tuple[str, ...]  # e.g. ("tasks/sheet-views.md", "tasks/sheet-views.face.md (override)")
    errors: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {"task": TASK, "files": list(self.files), "errors": list(self.errors)}


def _label(path: str, source: str | None) -> str:
    return path + (" (override)" if source == OVERRIDE else "")


def load(library: GuideLibrary) -> Templates:
    """The template and the view texts: the Owner's valid overrides, else the shipped files."""
    errors: list[str] = []
    files: list[str] = []
    main = library.guide(TASKS_DIR, TASK)
    if main.error:
        errors.append(main.error)
    if not main.text:  # an empty override (a view needs a prompt), or no shipped file
        shipped = GuideLibrary(library.shipped_root, None).guide(TASKS_DIR, TASK)
        if shipped.text:
            errors.append(f"{main.path}: an empty override is not used (a view needs a prompt)")
        main = shipped
    if not main.text:
        raise SheetPromptError(f"the sheet prompt template config\\guidance\\{TASKS_DIR}\\{TASK}.md is missing or invalid")
    files.append(_label(main.path, main.source))
    views = {}
    for kind, name in VIEW_NAMES.items():
        guide = library.guide(TASKS_DIR, f"{TASK}.{name}")
        if guide.error:
            errors.append(guide.error)
        views[kind] = guide.text
        if guide.source is not None:
            files.append(_label(guide.path, guide.source))
        elif GuideLibrary(library.shipped_root, None).guide(TASKS_DIR, f"{TASK}.{name}").text:
            files.append(guide.path + " (empty override)")
    return Templates(main.text, views, tuple(files), tuple(errors))


def library_for(settings: Any) -> GuideLibrary:
    """The shipped files and the Owner's overrides of a launch (settings without them: the clone's shipped files)."""
    shipped = getattr(settings, "default_guidance_dir", None)
    if shipped is None:
        from i_am_the_director_now.settings import find_repo_root

        shipped = find_repo_root() / "config" / "guidance"
    return GuideLibrary(Path(shipped), getattr(settings, "guidance_override_dir", None))


@lru_cache(maxsize=1)
def _shipped(root: str) -> Templates:
    return load(GuideLibrary(Path(root), None))


def shipped() -> Templates:
    """The shipped files alone (no override): plans made outside a job, e.g. tests and tools."""
    from i_am_the_director_now.settings import find_repo_root

    return _shipped(str(find_repo_root() / "config" / "guidance"))


def names(word: str, first: int, count: int) -> str:
    """``"Picture 1"``, ``"Picture 1 and Picture 2"``, ``"image 1, image 2 and image 3"``."""
    numbers = [f"{word} {first + i}" for i in range(count)]
    return numbers[0] if count == 1 else " and ".join([", ".join(numbers[:-1]), numbers[-1]])


def _fill(text: str, values: dict[str, str]) -> str:
    return _PLACEHOLDER_RE.sub(lambda m: values.get(m.group(1), m.group(0)), text)


def render(templates: Templates, kind: str, *, word: str, pictures: int, outfit: bool, guide: bool,
           angle: str | None = None) -> str:  # fmt: skip
    """The prompt of view ``kind`` for ``pictures`` pictures of the actor (the first is the face picture; with
    ``outfit`` the second is the outfit picture) and, with ``guide``, the pose guide after them."""
    if pictures < 1:
        raise ValueError("a view needs at least one of the actor's pictures")
    values = {"photos": names(word, 1, pictures), "face": f"{word} 1", "outfit": f"{word} 2" if outfit else f"{word} 1",
              "guide": f"{word} {pictures + 1}"}  # fmt: skip
    values["view"] = " ".join(_fill(templates.views.get(kind, ""), values).split())
    holds = {"outfit": outfit, "no-outfit": not outfit, "pose": guide, "no-pose": not guide}
    kept = []
    for line in templates.main.splitlines():
        line = line.strip()
        match = _CONDITION_RE.match(line)
        if match is not None:
            if not holds[match.group(1)]:
                continue
            line = line[match.end():]
        if line:
            kept.append(_fill(line, values))
    text = " ".join(" ".join(kept).split())
    return f"{angle}. {text}" if angle else text
