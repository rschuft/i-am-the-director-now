"""Prompting guidance for the director, composed per request by task and by model (post-S13 PE).

A director request that writes text for another model (today: the end-frame hold's end state, which FLUX.2 [klein]
edits into an end still) is its shipped request text followed by short guides, chosen automatically:

* ``config/guidance/tasks/<task>.md`` - what a good prompt must do for that task (:data:`TASKS`);
* ``config/guidance/models/<family>.md`` - how that model wants to be addressed: its input names ("image 1",
  "Picture 1"), phrasing, length and known pitfalls. The family is the one the app detected for the job (the image
  slot's detection, ``imagegen/detect.py``; ``ltx`` for video), so there is no setup;
* ``config/guidance/tasks/<task>.<family>.md`` - optional, only where a pairing needs its own text.

**Composition** (:meth:`GuideLibrary.compose`): the request text, then the task guide, the model guide and the pairing
guide, each non-empty part separated by one blank line. A missing or empty guide adds nothing, so with no guide the
request is byte for byte the request text alone. HTML comments (``<!-- ... -->``: each shipped guide cites its sources
and access date in one at the top) are removed before a guide is sent.

**Owner overrides**: a file at the same relative path under ``<config dir>/guidance/`` (``.local\\config\\guidance\\``,
beside the Owner's other prompt edits; under ``IATDN_STATE_ROOT`` when that is set) replaces the shipped guide; an empty
override switches that guide off. An override that is unreadable or invalid (control characters, chat-template tokens,
longer than :data:`MAX_GUIDE_CHARS`) is not used: the shipped guide applies and the error is reported. Overrides are
read at each request and never written, adopted or removed by the app.

**Which shipped guides a request uses** is a measured product decision per task (:data:`SHIPPED_TASKS`): a task whose
shipped guides were not adopted by an evaluation composes only the Owner's overrides (an override is the Owner's
explicit choice), so shipping a guide file changes no request until it is adopted. The guides for the LTX video
direction (``models/ltx.md``, ``tasks/video-direction.md``) are not wired to any request yet.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.steering.prompt_loader import normalize_prompt, validate_prompt

GUIDANCE_DIR = "guidance"
TASKS_DIR, MODELS_DIR = "tasks", "models"
REQUESTS_DIR = "requests"  # the shipped request texts guides are appended to (not guides; no Owner override)

# Tasks with a guide.
HOLD_END_STILL = "hold-end-still"  # the end-frame hold's end state (single picture: the hold reference + the end state)
DRAFT_RESTYLE = "draft-restyle"  # a draft frame restyled to the opening's look (two pictures; dev only)
SHEET_VIEWS = "sheet-views"  # reference sheet views (fixed templates today; the guide is reference text)
VIDEO_DIRECTION = "video-direction"  # LTX action prompts (not wired)
START_FIT = "start-fit"  # post-S13 S1: the starting image's Fit edit prompt (a template the job fills, not a guide)
START_GENERATE = "start-generate"  # post-S13 S1: the starting image's Generate prompt (likewise)
TASKS = (HOLD_END_STILL, DRAFT_RESTYLE, SHEET_VIEWS, VIDEO_DIRECTION, START_FIT, START_GENERATE)
LTX_FAMILY = "ltx"  # the video model's guide (models/ltx.md)

# Per task, the kinds of SHIPPED guides composed into its request ("tasks", "models"; the PE evaluation's decision,
# dev/guidance_pe/RESULTS.md). A task not listed composes no shipped guide. Owner overrides apply to every task.
SHIPPED_TASKS: dict[str, frozenset[str]] = {}
ALL_KINDS = frozenset({"tasks", "models"})

MAX_GUIDE_CHARS = 4000
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
SHIPPED, OVERRIDE = "shipped", "override"


class GuidanceError(ValueError):
    """A task or family name that cannot name a guide file."""


def guide_text(raw: str) -> str:
    """A guide's text as sent: HTML comments removed, line endings LF, surrounding whitespace stripped."""
    return normalize_prompt(_COMMENT_RE.sub("", raw.replace("\r\n", "\n"))).strip()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _checked_name(name: str, what: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise GuidanceError(f"{what} {name!r} is not a guide name (lower-case letters, digits and '-')")
    return name


@dataclass(frozen=True)
class Guide:
    """One guide as it applies now: its text ("" = none), where it came from, and any override error."""

    path: str  # relative to the guidance root, e.g. "models/flux2-klein.md"
    text: str
    source: str | None  # SHIPPED | OVERRIDE | None (no guide)
    error: str | None = None


@dataclass(frozen=True)
class ComposedRequest:
    """A request's system text with its guides (duck-compatible with a prompt revision: ``text``, ``sha256``)."""

    text: str
    sha256: str
    base_sha256: str
    guides: tuple[str, ...]  # the guides composed, e.g. ("tasks/hold-end-still.md", "models/flux2-klein.md (override)")
    errors: tuple[str, ...] = ()


class GuideLibrary:
    """The shipped guides (``shipped_root``, the repository's ``config/guidance``) and the Owner's overrides.

    ``override_root`` is ``<config dir>/guidance`` (``None``: no overrides). ``shipped_tasks``: per task, the kinds of
    shipped guides composed (default :data:`SHIPPED_TASKS`; a plain list of tasks means both kinds). Nothing here
    writes, lists or removes a file.
    """

    def __init__(self, shipped_root: Path | None, override_root: Path | None, *,
                 shipped_tasks: Iterable[str] | Mapping[str, Iterable[str]] | None = None,
                 max_chars: int = MAX_GUIDE_CHARS) -> None:  # fmt: skip
        self.shipped_root = None if shipped_root is None else Path(shipped_root)
        self.override_root = None if override_root is None else Path(override_root)
        given = SHIPPED_TASKS if shipped_tasks is None else shipped_tasks
        if isinstance(given, Mapping):
            self.shipped_tasks = {t: frozenset(k) & ALL_KINDS for t, k in given.items()}
        else:
            self.shipped_tasks = {t: ALL_KINDS for t in given}
        self.max_chars = max_chars

    @classmethod
    def for_settings(cls, settings: Any, **options: Any) -> GuideLibrary:
        return cls(settings.default_guidance_dir, settings.guidance_override_dir, **options)

    def _read(self, path: Path) -> tuple[str | None, str | None]:
        """(text, error) of one file; (None, None) when it does not exist."""
        if not path.is_file():
            return None, None
        try:
            text = guide_text(path.read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError) as exc:
            return None, f"cannot read {path.name}: {exc}"[:300]
        if not text:
            return "", None
        reason = validate_prompt(text, self.max_chars)
        return (None, f"{path.name}: {reason}") if reason else (text, None)

    def guide(self, kind: str, name: str, *, shipped: bool = True) -> Guide:
        """The guide ``<kind>/<name>.md``: the Owner's override when there is a valid one, else (``shipped``) the
        shipped file, else none."""
        if kind not in (TASKS_DIR, MODELS_DIR):
            raise GuidanceError(f"no guide kind {kind!r}")
        for part in name.split("."):
            _checked_name(part, "guide")
        rel = f"{kind}/{name}.md"
        error = None
        if self.override_root is not None:
            text, error = self._read(self.override_root / kind / f"{name}.md")
            if text is not None:
                return Guide(rel, text, OVERRIDE if text else None)
        if shipped and self.shipped_root is not None:
            text, shipped_error = self._read(self.shipped_root / kind / f"{name}.md")
            if text:
                return Guide(rel, text, SHIPPED, error)
            error = error or shipped_error
        return Guide(rel, "", None, error)

    def guides_for(self, task: str, family: str | None) -> list[Guide]:
        """The guides of a request, in composition order: task, model, pairing."""
        _checked_name(task, "task")
        kinds = self.shipped_tasks.get(task, frozenset())
        found = [self.guide(TASKS_DIR, task, shipped=TASKS_DIR in kinds)]
        if family:
            _checked_name(family, "family")
            found.append(self.guide(MODELS_DIR, family, shipped=MODELS_DIR in kinds))
            found.append(self.guide(TASKS_DIR, f"{task}.{family}", shipped=kinds == ALL_KINDS))
        return found

    def compose(self, base: str, task: str, family: str | None) -> ComposedRequest:
        """``base`` (a request's normalized system text) followed by the task, model and pairing guides."""
        guides = self.guides_for(task, family)
        parts = [base] + [g.text for g in guides if g.text]
        text = "\n\n".join(parts)
        names = tuple(g.path + (" (override)" if g.source == OVERRIDE else "") for g in guides if g.text)
        errors = tuple(g.error for g in guides if g.error)
        return ComposedRequest(text, _sha(text), _sha(base), names, errors)


def shipped_guides(root: Path) -> list[Path]:
    """Every shipped guide file under ``root`` (tests and tools; the app never lists the override folder)."""
    return sorted(p for kind in (TASKS_DIR, MODELS_DIR) for p in (Path(root) / kind).glob("*.md"))
