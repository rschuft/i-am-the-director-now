"""Which GPU bundle a scene renders on (Owner decision 2026-11-23 "Switch per scene").

A scene that uses Ingredients (identity hold on with the IC-LoRA Ingredients mechanism when the scene starts) renders
on the OFFICIAL LTX transformer: Ingredients works only there (X5: the Owner's remix transformer pastes the sheet's
face panel into every frame as an inset). Every other scene keeps the Owner's default bundle (his transformer and text
encoder overrides, as the launch selected them). The choice is made once, when the scene starts (its epoch boundary),
and never changes inside the scene: its directions, redos and take switches all render on the scene's bundle. When the
official transformer is not installed or does not verify, the scene starts on the default bundle with Ingredients
released and the reason recorded and shown; the scene never fails for it.

The bundle chosen here is the scene's BASE bundle (its model). Each render adds the identity LoRAs of its
own cast actors (``domain/lora_bindings.py``), so a cast change inside a scene changes the LoRAs from the next segment
(one worker reload); the model never changes inside the scene.

Post-S13 W25 (the Owner: "The history says 'Video model: default model' but my settings say the override is in place
and used"): the scene's bundle always carried his overrides; the record now also lists what it was made of when the
scene started (the video model and each of the user's own files, ``models_in_use.scene_parts``), added keys of the same
JSON (no migration; an earlier build's record reads as "not recorded", never as "no overrides").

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

    bundle_id: str  # name@hash: the scene's base bundle (each render adds its cast's identity LoRAs)
    model: str  # DEFAULT | OFFICIAL
    ingredients: bool  # the scene uses Ingredients (on the official transformer)
    wanted: bool = False  # identity hold through Ingredients was on when the scene started
    reason: str | None = None  # why a wanted Ingredients was released (the scene renders on the default bundle)
    # W25: what the bundle was made of when the scene started, in Settings > Models' names (models_in_use.scene_parts):
    # the video model whose parts it renders and each of the user's own files it included, (kind, name) in order.
    # None: not recorded (a scene of an earlier build, or a runtime that knows no selection); never read from Settings
    # now.
    video_model: str | None = None
    overrides: tuple[tuple[str, str], ...] | None = None

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise ValueError(f"a scene's model is one of {', '.join(MODELS)}")
        if self.ingredients != (self.model == OFFICIAL):
            raise ValueError("a scene uses Ingredients exactly when it renders on the official transformer")
        if self.reason is not None and (self.ingredients or not self.wanted):
            raise ValueError("only a wanted Ingredients that was released has a reason")

    def to_json(self) -> dict[str, Any]:
        data = {"bundle_id": self.bundle_id, "model": self.model, "ingredients": self.ingredients,
                "wanted": self.wanted, "reason": self.reason}  # fmt: skip
        if self.overrides is not None:  # W25: added keys only; a record without them reads as before
            data["video_model"] = self.video_model
            data["overrides"] = [{"kind": kind, "name": name} for kind, name in self.overrides]
        return data

    @classmethod
    def from_json(cls, data: Any) -> SceneModel | None:
        """A stored record, or None for a scene of an earlier build (or an unreadable record). A record of an earlier
        build has no override list: its ``overrides`` is None (not recorded), never an empty list."""
        if not isinstance(data, dict):
            return None
        try:
            return cls(str(data["bundle_id"]), str(data["model"]), bool(data["ingredients"]), bool(data.get("wanted")),
                       data.get("reason") if isinstance(data.get("reason"), str) else None,
                       *_recorded_parts(data))  # fmt: skip
        except (KeyError, ValueError):
            return None


def _recorded_parts(data: dict[str, Any]) -> tuple[str | None, tuple[tuple[str, str], ...] | None]:
    """A stored record's video model and override list (None, None: not recorded, or not readable)."""
    items = data.get("overrides")
    if not isinstance(items, list):
        return None, None
    out = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("kind"), str) or not isinstance(item.get("name"), str):
            return None, None
        out.append((item["kind"], item["name"]))
    video_model = data.get("video_model")
    return (video_model if isinstance(video_model, str) else None), tuple(out)


def released(bundle_id: str, reason: str) -> SceneModel:
    """A scene that wanted Ingredients and starts on the default bundle without it."""
    return SceneModel(bundle_id, DEFAULT, False, True, reason)


def note(model: SceneModel | None) -> str | None:
    """The plain sentence the page shows for a scene's model (None: nothing to say, the scene's usual bundle as
    always). W25: never "the default model" for a bundle that carried the user's own files. W26: a record without the
    override list (an earlier build's) names no model files at all: the released reason alone."""
    if model is None:
        return None
    if model.ingredients:
        kept = overrides_text(model)
        return f"{OFFICIAL_NOTE} It keeps your overrides: {kept}." if kept else OFFICIAL_NOTE
    if model.reason:
        on = renders_on(model)
        return f"{RELEASED_PREFIX}: {model.reason}." + (f" It renders on {on}." if on else "")
    return None


def in_sentence(label: str) -> str:
    """A Settings > Models label inside a sentence: "Text encoder" -> "text encoder", "Video LoRA" -> "video LoRA";
    a name kept as written ("LTX transformer", "MSR reference adapter", "Ingredients IC-LoRA")."""
    first, _, rest = label.partition(" ")
    if first[:1].isupper() and first[1:].islower() and first not in KEPT_CAPITALIZED:
        return f"{first.lower()} {rest}".rstrip()
    return label


KEPT_CAPITALIZED = frozenset({"Ingredients"})


def overrides_text(model: SceneModel | None) -> str | None:
    """The user's own files a scene's bundle included when it started, as one plain list in Settings > Models' names
    ("text encoder my-te.safetensors, video LoRA sunbeam-2-base"); "" when it included none; None when the record does
    not say (an earlier build's)."""
    if model is None or model.overrides is None:
        return None
    from i_am_the_director_now.domain.models_in_use import part_label

    return ", ".join(f"{in_sentence(part_label(kind))} {name}" for kind, name in model.overrides)


def renders_on(model: SceneModel) -> str | None:
    """The files a scene without Ingredients renders on, in plain words (for its released note); None when its record
    does not list them (an earlier build's: nothing is said, never "no overrides")."""
    text = overrides_text(model)
    if text is None:
        return None
    name = model.video_model or "LTX"
    return f"{name} with your overrides: {text}" if text else f"the default model ({name}, no overrides)"


def view(model: SceneModel | None) -> dict[str, Any] | None:
    """A scene's model as the page shows it (None: a scene of an earlier build, or no scene). W25: ``overrides`` (each
    with its Settings label) and ``overrides_text`` are None when the record does not say."""
    if model is None:
        return None
    from i_am_the_director_now.domain.models_in_use import part_label

    overrides = None if model.overrides is None else [
        {"kind": kind, "name": name, "label": part_label(kind)} for kind, name in model.overrides]  # fmt: skip
    return {**model.to_json(), "video_model": model.video_model, "overrides": overrides,
            "overrides_text": overrides_text(model), "note": note(model)}  # fmt: skip
