"""The built-in prompts a user may edit in the Settings window (post-S13 D-ui).

Every built-in text the application sends to a model, and whether it is editable:

=====================  ==================================================================  ==========
Prompt                 Sent to / where                                                     Editable
=====================  ==================================================================  ==========
director system        CPU director, system turn of every request                          yes
                       (``config/director.system.default.md``)
appearance request     CPU director, the scene's appearance description request            yes
                       (:data:`~.director.APPEARANCE_TASK`)
opening / continuation CPU director, the mode switch after the system prompt; the scene    no
task text              description shown once as something the video model already has,
                       and the closing "never write the scene description again" sentence
                       (:func:`~.director.opening_task_text`, ``continuation_task_text``)
direction notes        CPU director: new person / changed look / changed light / camera    no
                       move notes asking for one typed line, and the nobody note
                       (:func:`~.director.direction_notes`, post-S13 W1)
constant sentences     LTX: the static-camera pair and the closing shot the application    no
                       appends after the director's action
                       (:func:`~.director.with_constants`)
reference user turns   CPU director: describe one reference image by its role (I4)         no
                       (:data:`~.director.DESCRIBE_TEXT`), and the labels note
user-turn labels       CPU director: "Seed prompt (the user's exact words)", "Direction"   no
scene context labels   CPU director: requested / observed provenance labels                no
direction split        CPU director: split a direction into its beats (post-S13 D6,        no
                       ``config/director.split.default.md``, ``steering/split.py``)
=====================  ==================================================================  ==========

The non-editable texts are contracts with code, not style: the task texts switch the system
prompt's modes by name and present the description the application prepends verbatim; the
direction notes promise output the application parses (one typed line, ``New person:`` /
``Changed look:`` / ``Changed light:``, split off and applied to the description); the appearance
request's reply form (``People: N``, one sentence per person, ``Place:``) is parsed too, and an
edited request that drops it is handled as free prose; the constant sentences are the
application's own (static camera unless a move is asked for or written, the closing shot of the
typed people); the labels keep the requested/observed separation (architecture). The literal
fallback has no wording of its own: it renders the user's words as typed.

Each editable prompt is a :class:`~.prompt_loader.PromptLoader`: the shipped default in the
repository and an optional edit file under ``.local/config/``; without the file it follows the
default. Edits are read at the next director call, never mid-render. (An ``idle.prompt.md`` edit file
left by an earlier build is simply no longer read.)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.steering.director import APPEARANCE_TASK
from i_am_the_director_now.steering.prompt_loader import MAX_PROMPT_CHARS, PromptLoader, PromptRevision

DIRECTOR_SYSTEM = "director_system"
APPEARANCE_REQUEST = "appearance_request"
APPEARANCE_MAX_CHARS = 4000


@dataclass(frozen=True)
class PromptSpec:
    id: str
    label: str
    description: str
    file_name: str  # the edit file under .local/config/
    max_chars: int


SPECS: tuple[PromptSpec, ...] = (
    PromptSpec(
        DIRECTOR_SYSTEM,
        "Director system prompt",
        "The CPU director's policy: how it turns your words and the current frame into an LTX prompt.",
        "director.system.md",
        MAX_PROMPT_CHARS,
    ),
    PromptSpec(
        APPEARANCE_REQUEST,
        "Appearance description request",
        "What the director is asked when it writes a scene's fixed description of its people and setting.",
        "appearance.request.md",
        APPEARANCE_MAX_CHARS,
    ),
)


class PromptCatalog:
    """The editable prompts, by id (:data:`SPECS` order)."""

    def __init__(self, loaders: dict[str, PromptLoader]) -> None:
        missing = [s.id for s in SPECS if s.id not in loaders]
        if missing:
            raise ValueError(f"missing prompts {missing}")
        self._loaders = {s.id: loaders[s.id] for s in SPECS}
        self.adopted = tuple(pid for pid, loader in self._loaders.items() if loader.adopted)

    @classmethod
    def open(cls, config_dir: Path | None, director_default: Path | str) -> PromptCatalog:
        """Loaders with edit files under ``config_dir`` (``None``: built-in defaults only, not editable).

        Creating them adopts an edit file that only repeats its default (the old first-use copy).
        """
        defaults: dict[str, Path | str] = {
            DIRECTOR_SYSTEM: director_default,
            APPEARANCE_REQUEST: APPEARANCE_TASK,
        }
        return cls({
            s.id: PromptLoader(defaults[s.id], None if config_dir is None else Path(config_dir) / s.file_name,
                               max_chars=s.max_chars)
            for s in SPECS
        })  # fmt: skip

    @classmethod
    def for_settings(cls, settings: Any) -> PromptCatalog:
        return cls.open(settings.config_dir, settings.default_director_prompt)

    @classmethod
    def built_in(cls, director_default: Path | str) -> PromptCatalog:
        """Not editable: every prompt is its shipped default (tests, tools)."""
        return cls.open(None, director_default)

    def loader(self, prompt_id: str) -> PromptLoader:
        try:
            return self._loaders[prompt_id]
        except KeyError:
            raise KeyError(f"no prompt {prompt_id!r}") from None

    def spec(self, prompt_id: str) -> PromptSpec:
        for spec in SPECS:
            if spec.id == prompt_id:
                return spec
        raise KeyError(f"no prompt {prompt_id!r}")

    def current(self, prompt_id: str) -> PromptRevision:
        return self.loader(prompt_id).current()

    def view(self, prompt_id: str) -> dict[str, Any]:
        """What the Settings window shows for one prompt (no paths)."""
        spec, loader = self.spec(prompt_id), self.loader(prompt_id)
        current = loader.current()
        return {
            "id": spec.id,
            "label": spec.label,
            "description": spec.description,
            "text": current.text,
            "sha256": current.sha256,
            "default_text": loader.default.text,
            "default_sha256": loader.default.sha256,
            "edited": loader.edited,
            "editable": loader.active_path is not None,
            "max_chars": spec.max_chars,
            "error": loader.last_error,
        }

    def views(self) -> list[dict[str, Any]]:
        return [self.view(s.id) for s in SPECS]
