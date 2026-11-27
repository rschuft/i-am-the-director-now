"""Compact, provenance-aware scene context handed to the director (input only).

This is the minimal in-memory shape the continuation director needs: one bounded rolling
summary, user-stated constraints, visually observed facts with their confidence, and the
last few accepted direction/outcome pairs. *Requested* and *observed* stay distinct
fields and render under separate labels; nothing here promotes a request to a fact.

The scene's APPEARANCE ANCHOR is one fixed description of the visible people (face, build,
hair, age impression as seen, clothing) and the setting, written once by the director from the
opening image and included verbatim in every LTX prompt of the scene, so the director never
re-describes (and gradually rewrites) what it sees in a drifting frame. It changes only when a
direction explicitly changes appearance, clothing or setting; that update is recorded as
``requested`` (by that revision), the first description as ``observed`` (a visual description,
probabilistic like every observation).

Scene references: when the user supplied reference images, the anchor is composed of
one short description per reference, labelled with the user's label ("Anna: ...; Ben: ...", the
background reference as the setting), and :attr:`SceneContext.appearance_references` holds the
fingerprint of the reference set it was composed from (:func:`reference_set_sha256`); a later change
of the set makes the next direction compose it again. Empty: the anchor was written the original way
(from the scene's opening image, the implicit reference 1).

This type enforces the memory budget so a caller cannot exceed the director's context
window. It is persisted as rows, not as model context (S10, :mod:`...persistence.store`):
after a restart the same bounded value is rebuilt from SQLite, so the next director input
equals the one an uninterrupted run would have sent.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field

MAX_RECENT_BEATS = 4
COMMITTED = "committed"  # the outcome of a request whose render was accepted (not proof it shows it)
MAX_SUMMARY_CHARS = 2800  # ~700 tokens
MAX_ITEMS = 8
MAX_ITEM_CHARS = 240
MAX_APPEARANCE_CHARS = 900  # ~200 tokens: a few sentences (one description)
# A scene's anchor composed of labelled reference descriptions may be longer; an anchor
# written the original way is one description and never exceeds MAX_APPEARANCE_CHARS.
MAX_SCENE_APPEARANCE_CHARS = 1200
APPEARANCE_OBSERVED = "observed"  # described by the director from the scene's opening image
APPEARANCE_REQUESTED = "requested"  # changed because a direction explicitly asked for it


def reference_set_sha256(items: Iterable[tuple[str, str, str]]) -> str:
    """The fingerprint of an ordered reference set: ``(role, label, image SHA-256)`` per slot, in order."""
    data = json.dumps([list(item) for item in items], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


FACE_ONLY_MARK = "+face-only"


def reference_key(sha256: str, face_only: bool) -> str:
    """A slot's image in :func:`reference_set_sha256`: the SHA-256 of the image used, marked when the slot is Face only
    (described without clothing); without the switch exactly the image's SHA-256, as before."""
    return f"{sha256}{FACE_ONLY_MARK}" if face_only else sha256


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


@dataclass(frozen=True)
class ObservedFact:
    fact: str
    confidence: str = "visual"  # provenance/uncertainty label, e.g. "visual", "uncertain"


@dataclass(frozen=True)
class SceneBeat:
    revision: int
    requested: str  # the user's direction, as requested
    outcome: str  # e.g. "committed", "failed", "superseded"
    observed: str | None = None  # what a later visual check saw; None when unchecked


@dataclass(frozen=True)
class SceneContext:
    epoch: int = 0
    context_revision: int = 0
    anchor_revision: int = 0
    summary: str = ""
    user_constraints: tuple[str, ...] = ()
    observed: tuple[ObservedFact, ...] = ()
    recent_beats: tuple[SceneBeat, ...] = field(default_factory=tuple)
    appearance: str = ""  # the scene's appearance anchor ("" = none yet)
    appearance_origin: str = ""  # APPEARANCE_OBSERVED | APPEARANCE_REQUESTED ("" with no anchor)
    appearance_revision: int = 0  # the revision whose direction wrote it
    # The reference set the anchor was composed from (reference_set_sha256). "": written
    # the original way, from the scene's opening image (no references supplied).
    appearance_references: str = ""
    # How many people the anchor describes, as the description request typed it (None: unknown, as
    # every anchor before W1, a free-prose description and a whole rewrite are).
    appearance_people: int | None = None

    def __post_init__(self) -> None:
        # Enforce the memory budget at construction; keep the most recent items.
        object.__setattr__(self, "summary", _clip(self.summary, MAX_SUMMARY_CHARS) if self.summary else "")
        appearance = _clip(self.appearance, MAX_SCENE_APPEARANCE_CHARS) if self.appearance else ""
        object.__setattr__(self, "appearance", appearance)
        if self.appearance and self.appearance_origin not in (APPEARANCE_OBSERVED, APPEARANCE_REQUESTED):
            raise ValueError(f"appearance origin must be observed or requested, not {self.appearance_origin!r}")
        if self.appearance_people is not None and (not isinstance(self.appearance_people, int)
                                                   or self.appearance_people < 0):  # fmt: skip
            raise ValueError(f"appearance people must be a count or None, not {self.appearance_people!r}")
        if not self.appearance:
            object.__setattr__(self, "appearance_people", None)
        object.__setattr__(
            self, "user_constraints", tuple(_clip(c, MAX_ITEM_CHARS) for c in self.user_constraints[-MAX_ITEMS:])
        )
        object.__setattr__(
            self,
            "observed",
            tuple(
                ObservedFact(_clip(o.fact, MAX_ITEM_CHARS), _clip(o.confidence, 32))
                for o in self.observed[-MAX_ITEMS:]
            ),
        )
        object.__setattr__(
            self,
            "recent_beats",
            tuple(
                SceneBeat(
                    b.revision,
                    _clip(b.requested, MAX_ITEM_CHARS),
                    _clip(b.outcome, 32),
                    _clip(b.observed, MAX_ITEM_CHARS) if b.observed else None,
                )
                for b in self.recent_beats[-MAX_RECENT_BEATS:]
            ),
        )

    @classmethod
    def new_scene(cls, epoch: int = 0) -> SceneContext:
        return cls(epoch=epoch)

    def with_committed_beat(
        self,
        *,
        context_revision: int,
        revision: int,
        requested: str,
        appearance: str | None = None,
        appearance_origin: str | None = None,
        appearance_references: str | None = None,
        appearance_people: int | None = None,
    ) -> SceneContext:
        """The next context revision after an accepted render of ``requested`` at ``revision``.

        The request is recorded as requested with outcome ``committed``; it is never promoted
        to an observed fact (``observed`` stays unset until a visual check fills it). A new or
        updated appearance anchor (``appearance`` with its origin) is committed with it;
        otherwise the scene's anchor is kept unchanged. ``appearance_references``: the reference set
        a new anchor was composed from ("" or None: none); ``appearance_people``: its typed count of people
        (None: unknown).
        """
        changed = bool(appearance) and appearance_origin in (APPEARANCE_OBSERVED, APPEARANCE_REQUESTED)
        return SceneContext(
            epoch=self.epoch,
            context_revision=context_revision,
            anchor_revision=revision,
            summary=self.summary,
            user_constraints=self.user_constraints,
            observed=self.observed,
            recent_beats=(*self.recent_beats, SceneBeat(revision, requested, COMMITTED)),
            appearance=appearance if changed else self.appearance,
            appearance_origin=appearance_origin if changed else self.appearance_origin,
            appearance_revision=revision if changed else self.appearance_revision,
            appearance_references=(appearance_references or "") if changed else self.appearance_references,
            appearance_people=appearance_people if changed else self.appearance_people,
        )

    def with_replaced_beat(self, *, context_revision: int, replaced: int, revision: int, requested: str) -> SceneContext:
        """The next context revision after a new take of an earlier segment became active.

        The beat of the take it replaced (``replaced``), if it is among the recent beats, becomes the new take's
        request; the anchor, the appearance and everything else stay (the segment still ends on the same anchor).
        """
        beats = tuple(SceneBeat(revision, requested, b.outcome) if b.revision == replaced else b
                      for b in self.recent_beats)  # fmt: skip
        return dataclasses.replace(self, context_revision=context_revision, recent_beats=beats)

    def appearance_label(self) -> str:
        """Where the anchor came from, for the director (requested and observed stay apart)."""
        if not self.appearance:
            return "none"
        if self.appearance_origin == APPEARANCE_REQUESTED:
            return f"changed as requested by the user's direction at revision {self.appearance_revision}"
        if self.appearance_references:
            return f"described by the director from the user's reference images (revision {self.appearance_revision})"
        return f"observed by the director in the scene's opening image (revision {self.appearance_revision})"

    def render(self) -> str:
        """Plain text for the director; labels keep requested and observed apart.

        An empty section is left out (no "none" lines), so the director reads only what the scene has.
        """
        lines = [f"Scene context (epoch {self.epoch}, anchor revision {self.anchor_revision}):"]
        if self.summary:
            lines.append(f"Summary: {self.summary}")
        if self.appearance:
            lines.append(f"Fixed appearance description ({self.appearance_label()}): {self.appearance}")
        if self.user_constraints:
            lines.append("User-stated constraints (requested by the user, not visually verified):")
            lines += [f"- {c}" for c in self.user_constraints]
        if self.observed:
            lines.append("Visually observed facts (probabilistic; the attached frame wins on conflict):")
            lines += [f"- {o.fact} [{o.confidence}]" for o in self.observed]
        if self.recent_beats:
            lines.append("Recent directions, oldest first (a request is not proof that it happened):")
            for b in self.recent_beats:
                seen = b.observed if b.observed else "not visually checked"
                lines.append(f'- revision {b.revision}: requested "{b.requested}"; outcome {b.outcome}; observed: {seen}')
        return "\n".join(lines)
