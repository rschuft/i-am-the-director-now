"""The built-in prompts a user may edit in the Settings window.

Every built-in text the application sends to a model, and whether it is editable:

=====================  ==================================================================  ==========
Prompt                 Sent to / where                                                     Editable
=====================  ==================================================================  ==========
director system        CPU director, system turn of every request: the guidance and the    yes
                       reply form (``config/director.system.default.md``)
appearance request     CPU director, the description request of the opening's upload and   yes
                       of each Cast picture (:data:`~.director.APPEARANCE_TASK`)
opening / continuation CPU director, the mode switch after the system prompt with the      no
task text              context: the scene description, the recent directions, the Cast
                       and Face only (:func:`~.director.opening_task_text`,
                       ``continuation_task_text``, ``cast_block``)
scene description      CPU director, W24: the second request of a direction that changes   no
task text              the scene: the description before it, the Cast and the prompt just
                       written (:func:`~.director.scene_task_text`)
reference user turns   CPU director: describe one reference image by its role (I4)         no
                       (:data:`~.director.DESCRIBE_TEXT`)
user-turn labels       CPU director: "Seed prompt (the user's exact words)", "Direction"   no
scene context labels   CPU director: requested / observed provenance labels                no
direction split        CPU director: split a direction into its beats (no
                       ``config/director.split.default.md``, ``steering/split.py``)
=====================  ==================================================================  ==========

The non-editable texts are contracts with code, not style: the task texts switch the system
prompt's modes by name and hand the director its context (the scene description as the scene's
state, never text the application pastes into a prompt); the labels keep the requested/observed
separation (architecture). The director system prompt defines the replies the application parses
(W24: the prompt request's ``Changes:`` and ``Prompt:``, :func:`~.director.parse_prompt_reply`; its
"Scene description task" section, the scene description ``People: N`` / one sentence per person /
``Place:``, :func:`~.director.parse_scene_reply`), so an edit must keep those labels and that section
(:data:`~.director.REPLY_FORM_LABELS`): a stored edit without them was written for an earlier form (W22's
and W23b's one-request forms have no scene description task),
and the shipped default is used instead while the edit stays saved and the Settings window says so
(:attr:`~.prompt_loader.PromptLoader.outdated`). The appearance request's reply form (``People: N``,
one sentence per person, ``Place:``) is parsed too, and an edited request that drops it is handled as
free prose. The literal fallback has no wording of its own: it renders the user's words as typed.

Each editable prompt is a :class:`~.prompt_loader.PromptLoader`: the shipped default in the
repository and an optional edit file under ``.local/config/``; without the file it follows the
default. Edits are read at the next director call, never mid-render. (An ``idle.prompt.md`` edit file
left by an earlier build is simply no longer read.)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from i_am_the_director_now.steering.director import APPEARANCE_TASK, REPLY_FORM_LABELS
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
    required: tuple[str, ...] = ()  # the reply form's labels an edit must name (PromptLoader.required)


SPECS: tuple[PromptSpec, ...] = (
    PromptSpec(
        DIRECTOR_SYSTEM,
        "Director system prompt",
        "The CPU director's policy and reply forms: how it turns your words, the current frame and the scene into "
        "the LTX prompt, and then into the updated scene description (its Scene description task). Keep the reply "
        "forms' labels and that section.",
        "director.system.md",
        MAX_PROMPT_CHARS,
        REPLY_FORM_LABELS,
    ),
    PromptSpec(
        APPEARANCE_REQUEST,
        "Appearance description request",
        "What the director is asked when it writes a scene's fixed description of its people and setting.",
        "appearance.request.md",
        APPEARANCE_MAX_CHARS,
    ),
)


class NoSuchPrompt(KeyError):
    """No editable prompt has that id."""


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
                               max_chars=s.max_chars, required=s.required)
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
            raise NoSuchPrompt("no such prompt") from None

    def spec(self, prompt_id: str) -> PromptSpec:
        for spec in SPECS:
            if spec.id == prompt_id:
                return spec
        raise NoSuchPrompt("no such prompt")

    def current(self, prompt_id: str) -> PromptRevision:
        return self.loader(prompt_id).current()

    def view(self, prompt_id: str) -> dict[str, Any]:
        """What the Settings window shows for one prompt (no paths). ``outdated``: the saved edit was written for an
        earlier reply form, so ``text`` is the default in effect and ``outdated_text`` the edit, kept as saved."""
        spec, loader = self.spec(prompt_id), self.loader(prompt_id)
        outdated_text = loader.outdated_text()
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
            "outdated": outdated_text is not None,
            "outdated_text": outdated_text,
            "required": list(spec.required),
        }

    def views(self) -> list[dict[str, Any]]:
        return [self.view(s.id) for s in SPECS]
