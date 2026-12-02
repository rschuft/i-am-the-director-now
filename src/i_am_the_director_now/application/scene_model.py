"""Which GPU bundle a scene renders on, recorded when it starts.

Every scene renders on the user's default bundle (their transformer and text encoder overrides, as the launch selected
them). The choice is recorded once, when the scene starts (its epoch boundary), and this record is never rewritten. The
bundle a scene renders on changes only where pending picks apply: when the scene starts, when the user continues it
(W83, ADR 0032) and when a launch restores it; each segment records its own bundle (History notes one rendered with
other model files than the scene's opening).

The bundle chosen here is the scene's BASE bundle (its model). Each render adds the identity LoRAs of its
own cast actors (``domain/lora_bindings.py``), so a cast change inside a scene changes the LoRAs from the next segment
(one worker reload); the model never changes inside a segment.

Post-S13 W25 (the Owner: "The history says 'Video model: default model' but my settings say the override is in place
and used"): the record also lists what the bundle was made of when the scene started (the video model and each of the
user's own files, ``models_in_use.scene_parts``). Post-S13 W48a removed the readers of the records Ingredients (I8,
removed in W37) left: a scene on the official transformer and a wanted Ingredients that was released.

W85 (Q51): "other model files" has one meaning, :func:`model_files`: the base model files plus the set of LoRA files
the selection loads, by their content. The record keeps it (``files``) and each render records its own
(``recipe_json["model_files"]``); History notes a segment whose files differ from its scene's opening, and the
continue confirmation a scene that opened with other files than the ones chosen now. A strength is not a file, and the
actors' LoRAs fused for one segment's cast are the selection's files already: neither is a difference.

Pure: no I/O. :class:`SceneModel` is persisted as ``sessions.model_json`` and shown by the page.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

# The progress phase the page shows while the GPU worker switches bundles before a render (a segment's cast changed
# the identity LoRAs fused: one reload).
SWITCHING_PHASE = "switching_model"


@dataclass(frozen=True)
class SceneModel:
    """The GPU bundle chosen for one scene when it started."""

    bundle_id: str  # name@hash: the scene's base bundle (each render adds its cast's identity LoRAs)
    # W25: what the bundle was made of when the scene started, in Settings > Models' names (models_in_use.scene_parts):
    # the video model whose parts it renders and each of the user's own files it included, (kind, name) in order.
    # None: not recorded (a runtime that knows no selection); never read from Settings now.
    video_model: str | None = None
    overrides: tuple[tuple[str, str], ...] | None = None
    files: str | None = None  # W85: its model files (:func:`model_files`); None: not recorded

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"bundle_id": self.bundle_id}
        if self.overrides is not None:
            data["video_model"] = self.video_model
            data["overrides"] = [{"kind": kind, "name": name} for kind, name in self.overrides]
        if self.files is not None:
            data["files"] = self.files
        return data

    @classmethod
    def from_json(cls, data: Any) -> SceneModel | None:
        """A stored record, or None (no record, or an unreadable one). A record without an override list has
        ``overrides`` None (not recorded), never an empty list."""
        if not isinstance(data, dict) or not isinstance(data.get("bundle_id"), str):
            return None
        files = data.get("files")
        return cls(data["bundle_id"], *_recorded_parts(data), files=files if isinstance(files, str) else None)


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


def model_files(bundle: Any) -> str | None:
    """W85 (Q51): what "other model files" compares, everywhere: the base model files (each part by its role and
    content) and the set of LoRA files the selection loads (its own video LoRAs and every actor LoRA it can fuse, each
    by its name and content: two LoRA folders may hold the same bytes), as one short key. A strength, the fuse order and which actors' LoRAs a segment's cast fuses are not
    files, so a bundle and its per-cast bundles have the same key. None: ``bundle`` says nothing of its files."""
    identity = getattr(bundle, "identity", None)
    if not identity:
        return None
    files = sorted([str(f.role), str(f.sha256), str(getattr(f, "assets_sha256", None) or "")] for f in identity)
    loras = sorted({(str(lora.id), str(lora.sha256))
                    for lora in (*getattr(bundle, "loras", ()), *getattr(bundle, "cast_loras", ()))})
    canonical = json.dumps({"files": files, "loras": loras}, separators=(",", ":"))
    return "files-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def in_sentence(label: str) -> str:
    """A Settings > Models label inside a sentence: "Text encoder" -> "text encoder", "Video LoRA" -> "video LoRA";
    a name kept as written ("LTX transformer")."""
    first, _, rest = label.partition(" ")
    if first[:1].isupper() and first[1:].islower():
        return f"{first.lower()} {rest}".rstrip()
    return label


def overrides_text(model: SceneModel | None) -> str | None:
    """The user's own files a scene's bundle included when it started, as one plain list in Settings > Models' names
    ("text encoder my-te.safetensors, video LoRA sunbeam-2-base"); "" when it included none; None when the record does
    not say."""
    if model is None or model.overrides is None:
        return None
    from i_am_the_director_now.application.models_in_use import part_label

    return ", ".join(f"{in_sentence(part_label(kind))} {name}" for kind, name in model.overrides)


def view(model: SceneModel | None) -> dict[str, Any] | None:
    """A scene's model as the page shows it (None: no scene, or no record). W25: ``overrides`` (each with its Settings
    label) and ``overrides_text`` are None when the record does not say."""
    if model is None:
        return None
    from i_am_the_director_now.application.models_in_use import part_label

    overrides = None if model.overrides is None else [
        {"kind": kind, "name": name, "label": part_label(kind)} for kind, name in model.overrides]  # fmt: skip
    return {**model.to_json(), "video_model": model.video_model, "overrides": overrides,
            "overrides_text": overrides_text(model)}  # fmt: skip
