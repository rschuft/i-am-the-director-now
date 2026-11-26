"""Which GPU bundle a scene renders on (post-S13 I8, Owner decision 2026-11-23 "Switch per scene").

A scene that uses Ingredients (identity hold on with the IC-LoRA Ingredients mechanism when the scene starts) renders
on the OFFICIAL LTX transformer: Ingredients works only there (X5: the Owner's remix transformer pastes the sheet's
face panel into every frame as an inset). Every other scene keeps the Owner's default bundle (his transformer and text
encoder overrides, as the launch selected them). The choice is made once, when the scene starts (its epoch boundary),
and never changes inside the scene: its directions, redos and take switches all render on the scene's bundle. When the
official transformer is not installed or does not verify, the scene starts on the default bundle with Ingredients
released and the reason recorded and shown; the scene never fails for it.

Post-S13 L1: the bundle chosen here is the scene's BASE bundle (its model). Each render adds the identity LoRAs of its
own cast actors (``domain/lora_bindings.py``), so a cast change inside a scene changes the LoRAs from the next segment
(one worker reload); the model never changes inside the scene.

Pure: no I/O. :class:`SceneModel` is persisted as ``sessions.model_json`` (migration 15) and shown by the page.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT = "default"  # the launch's default bundle (the Owner's overrides), or its MSR identity-hold bundle
OFFICIAL = "official"  # the official LTX transformer with the reference-sheet IC-LoRA fused (Ingredients)
MODELS = (DEFAULT, OFFICIAL)

# The progress phase the page shows while the GPU worker switches bundles before a scene's first render.
SWITCHING_PHASE = "switching_model"

OFFICIAL_NOTE = "This scene uses Ingredients, so it renders on the official LTX transformer."
RELEASED_PREFIX = "Ingredients is off for this scene"
NEXT_SCENE = ("Ingredients starts with the next scene: it renders on the official LTX transformer, and a scene never "
              "switches models midway.")  # fmt: skip
KEEPS_SCENE = ("This scene keeps Ingredients until it ends: it renders on the official LTX transformer, and a scene "
               "never switches models midway.")  # fmt: skip
NOT_INSTALLED = "the official LTX transformer is not installed or does not verify"
CHANGED = "the official LTX model files changed since the app started (restart the app to use them)"


@dataclass(frozen=True)
class SceneModel:
    """The GPU bundle chosen for one scene when it started."""

    bundle_id: str  # name@hash: the scene's base bundle (post-S13 L1: each render adds its cast's identity LoRAs)
    model: str  # DEFAULT | OFFICIAL
    ingredients: bool  # the scene uses Ingredients (on the official transformer)
    wanted: bool = False  # identity hold through Ingredients was on when the scene started
    reason: str | None = None  # why a wanted Ingredients was released (the scene renders on the default bundle)

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise ValueError(f"a scene's model is one of {', '.join(MODELS)}")
        if self.ingredients != (self.model == OFFICIAL):
            raise ValueError("a scene uses Ingredients exactly when it renders on the official transformer")
        if self.reason is not None and (self.ingredients or not self.wanted):
            raise ValueError("only a wanted Ingredients that was released has a reason")

    def to_json(self) -> dict[str, Any]:
        return {"bundle_id": self.bundle_id, "model": self.model, "ingredients": self.ingredients,
                "wanted": self.wanted, "reason": self.reason}  # fmt: skip

    @classmethod
    def from_json(cls, data: Any) -> SceneModel | None:
        """A stored record, or None for a scene of an earlier build (or an unreadable record)."""
        if not isinstance(data, dict):
            return None
        try:
            return cls(str(data["bundle_id"]), str(data["model"]), bool(data["ingredients"]), bool(data.get("wanted")),
                       data.get("reason") if isinstance(data.get("reason"), str) else None)  # fmt: skip
        except (KeyError, ValueError):
            return None


def released(bundle_id: str, reason: str) -> SceneModel:
    """A scene that wanted Ingredients and starts on the default bundle without it."""
    return SceneModel(bundle_id, DEFAULT, False, True, reason)


def note(model: SceneModel | None) -> str | None:
    """The plain sentence the page shows for a scene's model (None: nothing to say, the default bundle as always)."""
    if model is None:
        return None
    if model.ingredients:
        return OFFICIAL_NOTE
    if model.reason:
        return f"{RELEASED_PREFIX}: {model.reason}. It renders on the default model."
    return None


def view(model: SceneModel | None) -> dict[str, Any] | None:
    """A scene's model as the page shows it (None: a scene of an earlier build, or no scene)."""
    if model is None:
        return None
    return {**model.to_json(), "note": note(model)}
