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
``[no-pose]``, and (post-S13 C2g) ``[new-outfit]`` (the sheet is made with an outfit text: the person is dressed
in it) and ``[no-new-outfit]`` (no outfit text: the photos' clothes are kept), and (post-S13 C2g-b) ``[close-up]`` (the
face close-up view) and ``[full-body]`` (the other four views). A line may start with several conditions
(``[new-outfit][close-up] ...``); it is kept only when every one holds. Placeholders: ``{view}`` (the view's
file), ``{photos}`` (every picture of the actor, e.g. "Picture 1 and Picture 2"), ``{face}`` (the face picture),
``{outfit}`` (the outfit picture; the face picture when there is none), ``{guide}`` (the pose guide picture),
``{new_outfit}`` (post-S13 C2g: the outfit text as the user typed it, normalized by :func:`outfit_text`). The names
follow the model's own ("Picture 1" for Qwen-Image-Edit, "image 1" for FLUX.2 [klein]). Anything else is kept as
written. With the camera-angle LoRA fused, the LoRA's own words for the view (``recipe.ANGLE_PROMPTS``, its trained
trigger) are put first by the app.

**Outfit text (post-S13 C2g).** A sheet made with an outfit text needs a template that uses ``{new_outfit}``; an
override written before C2g has none, and the job then stops with :data:`NO_OUTFIT_LINE` instead of making views in
the old clothes (:func:`takes_outfit`).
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
CONDITIONS = ("outfit", "no-outfit", "pose", "no-pose", "new-outfit", "no-new-outfit", "close-up", "full-body")
CLOSE_UP_VIEW = "face"  # post-S13 C2g-b: the view [close-up] holds for (every other view: [full-body])
PLACEHOLDERS = ("view", "photos", "face", "outfit", "guide", "new_outfit")
MAX_OUTFIT_CHARS = 200  # post-S13 C2g: the outfit text's limit (a garment list, not a prompt)
NO_OUTFIT_LINE = ("the sheet prompt template {file} has no {{new_outfit}} line, so it cannot dress the views in an "
                  "outfit: add the [new-outfit] lines of the shipped config\\guidance\\tasks\\sheet-views.md to it, "
                  "or remove the override")  # fmt: skip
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


class OutfitRejected(ValueError):
    """An outfit text cannot be used (post-S13 C2g); the message is user-facing."""


def outfit_text(raw: str | None) -> str | None:
    """The outfit text as a sheet uses and records it (post-S13 C2g): whitespace collapsed, a trailing full stop
    dropped (the template ends the sentence); None when blank (the photos' clothes). Raises :class:`OutfitRejected`
    for a text over :data:`MAX_OUTFIT_CHARS` or with control characters or chat-template tokens."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise OutfitRejected("the outfit is a short text, such as \"black running jacket and grey leggings\"")
    if _CONTROL_ONLY_RE.search(raw):
        raise OutfitRejected("the outfit text contains control characters")
    text = " ".join(raw.split()).rstrip(" .")
    if not text:
        return None
    from i_am_the_director_now.steering.prompt_loader import validate_prompt

    reason = validate_prompt(text, MAX_OUTFIT_CHARS)
    if reason:
        raise OutfitRejected(f"the outfit text is {reason}" if reason.startswith("longer") else f"the outfit text {reason}")
    return text


_CONTROL_ONLY_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")  # tabs and line breaks are collapsed, not refused


def takes_outfit(templates: Templates) -> bool:
    """Whether the template can dress the views in an outfit text (a line uses ``{new_outfit}``)."""
    return "{new_outfit}" in templates.main


def render(templates: Templates, kind: str, *, word: str, pictures: int, outfit: bool, guide: bool,
           angle: str | None = None, new_outfit: str | None = None) -> str:  # fmt: skip
    """The prompt of view ``kind`` for ``pictures`` pictures of the actor (the first is the face picture; with
    ``outfit`` the second is the outfit picture) and, with ``guide``, the pose guide after them; ``new_outfit``
    (post-S13 C2g): the outfit text the person is dressed in (:func:`outfit_text`), None for the photos' clothes."""
    if pictures < 1:
        raise ValueError("a view needs at least one of the actor's pictures")
    values = {"photos": names(word, 1, pictures), "face": f"{word} 1", "outfit": f"{word} 2" if outfit else f"{word} 1",
              "guide": f"{word} {pictures + 1}", "new_outfit": new_outfit or ""}  # fmt: skip
    values["view"] = " ".join(_fill(templates.views.get(kind, ""), values).split())
    holds = {"outfit": outfit, "no-outfit": not outfit, "pose": guide, "no-pose": not guide,
             "new-outfit": bool(new_outfit), "no-new-outfit": not new_outfit,
             "close-up": kind == CLOSE_UP_VIEW, "full-body": kind != CLOSE_UP_VIEW}  # fmt: skip
    kept = []
    for line in templates.main.splitlines():
        line = line.strip()
        keep = True
        while (match := _CONDITION_RE.match(line)) is not None:  # every leading condition must hold
            keep = keep and holds[match.group(1)]
            line = line[match.end():]
        if keep and line:
            kept.append(_fill(line, values))
    text = " ".join(" ".join(kept).split())
    return f"{angle}. {text}" if angle else text
