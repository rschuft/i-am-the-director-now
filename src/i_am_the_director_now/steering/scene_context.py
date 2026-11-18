"""Compact, provenance-aware scene context handed to the director (input only).

This is the minimal in-memory shape the continuation director needs: one bounded rolling
summary, user-stated constraints, visually observed facts with their confidence, and the
last few accepted direction/outcome pairs. *Requested* and *observed* stay distinct
fields and render under separate labels; nothing here promotes a request to a fact.

Persistence (SQLite) and compaction belong to later slices; this type only enforces the
memory budget so a caller cannot exceed the director's context window.
"""

from __future__ import annotations

from dataclasses import dataclass, field

MAX_RECENT_BEATS = 4
MAX_SUMMARY_CHARS = 2800  # ~700 tokens
MAX_ITEMS = 8
MAX_ITEM_CHARS = 240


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

    def __post_init__(self) -> None:
        # Enforce the memory budget at construction; keep the most recent items.
        object.__setattr__(self, "summary", _clip(self.summary, MAX_SUMMARY_CHARS) if self.summary else "")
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

    def render(self) -> str:
        """Plain text for the director; labels keep requested and observed apart."""
        lines = [f"Scene context (epoch {self.epoch}, anchor revision {self.anchor_revision}):"]
        lines.append(f"Summary: {self.summary or 'none'}")
        lines.append("User-stated constraints (requested by the user, not visually verified):")
        lines += [f"- {c}" for c in self.user_constraints] or ["- none"]
        lines.append("Visually observed facts (probabilistic; the attached frame wins on conflict):")
        lines += [f"- {o.fact} [{o.confidence}]" for o in self.observed] or ["- none"]
        lines.append("Recent directions, oldest first (a request is not proof that it happened):")
        if self.recent_beats:
            for b in self.recent_beats:
                seen = b.observed if b.observed else "not visually checked"
                lines.append(f'- revision {b.revision}: requested "{b.requested}"; outcome {b.outcome}; observed: {seen}')
        else:
            lines.append("- none")
        return "\n".join(lines)
