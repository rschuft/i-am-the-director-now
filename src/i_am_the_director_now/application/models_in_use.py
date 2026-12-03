"""Settings › Models in use, and the user's model picks.

The Owner's requests of 2026-11-24: "It would be good if in settings you could see which model paths were used to know
if overrides worked."; "if more than one override is present, allow the user to pick and default to the first found if
no selection has been made."; "If no override is found (file disappears) fall back to the first one found or fall all
the way back to the default non-override."

For every component the view says: the file or folder (relative to the clone), its source (``override``, ``default``
= downloaded, ``lora``, ``trained``; an image-edit model or image LoRA is ``override`` or ``system``, and
an image model lists each of its parts with its own source), whether the running process has it loaded (the GPU worker's report:
the bundle id its ``ready`` named, whose files the worker itself re-selected and proved identical), what is planned
when that differs (a pick waiting for the next scene), and every refusal and fallback reason. Built from the launch's
own selections (``models.resolver.select_bundle``), the image scan (``imagegen.detect.installed``) and the helper
models' own checks; nothing here discovers models a second way.

Picks apply: a video-model pick (the video model, an override slot or an LTX LoRA kind) at the next scene start, through
the scene's bundle switch (``SceneRuntime._plan_model_picks``); an image pick at the next image job; the
director's (the language model) at the next launch.

Three sections, Video / Image / Language, each listing every model found (``models.containment``: the
overrides tree over the system tree, part by part) with its parts and each part's source and path; the video model's
LoRAs (system / override / trained) under it; the pickers (the video model, the language model) override first.

(the Owner's decisions of 2026-11-25): an image LoRA is switched per use (Generate, Fit, hold stills;
``imagegen/detect.py`` USES; post-S13 W37 removed the reference sheets), one compact row of switches per LoRA
(``uses``). An image LoRA's old single switch
stands for every use until the first per-use switch, which writes it into each use that has no switch yet and removes
it (:func:`set_pick`).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from i_am_the_director_now.domain.user_error import UserError, words_or_raise
from i_am_the_director_now.models import layout
from i_am_the_director_now.models import picks as picks_module
from i_am_the_director_now.models.weight_formats import plain_words

NEXT_SCENE, NEXT_LAUNCH = "the next scene", "the next launch"
# When an image LoRA's per-use switch applies.
USE_APPLIES = {"generate": "the next starting image (Generate)", "fit": "the next starting image (Fit)",
               "stills": "the next held direction"}  # fmt: skip
ROLE_LABELS = {
    "transformer": "LTX transformer", "text_encoder": "Text encoder", "video_vae": "Video VAE",
    "audio_vae": "Audio VAE", "spatial_upscaler": "Spatial upscaler",
}  # fmt: skip
KIND_LABELS = {"identity": "Actor LoRA"}
ORDER_NOTE = ("With no pick, a model file is chosen automatically: your files first, then the official ones, "
              f"each in {picks_module.ORDER_RULE}, and 4-bit NVFP4 files last (one is used when you pick it, or "
              "when nothing else is there); image models in the same way, your own first. A pick that disappears or "
              "is refused falls back to the first usable one found, then to the shipped default.")  # fmt: skip
# A group's ``attention`` lines are what in it needs the user's attention besides its rows' own (shown red;
# they mark its tab). A pending bundle switch is not one: it resolves itself at the next scene start (or launch). The
# user's video picks that could not be selected are: the files shown are not their picks, and stay so until a selection
# succeeds (the selection's error is in the app log).
PICKS_NOT_SELECTED = "The new picks could not be selected yet; the next scene start tries again."
# An actor LoRA row's notes (the Owner's decision: "a LoRA enters a scene only with its cast actor").
CAST_LORA_NOTE = ("fused only into the segments its actor is in (an actor added to or removed from a scene changes it "
                  "from the next segment: the video model reloads once)")  # fmt: skip
# A LoRA given to no actor is fused into every render.
CAST_LORA_UNBOUND = ("given to no actor, so it is fused into every render (giving it to an actor in the Cast limits it "
                     "to the segments that actor is in)")  # fmt: skip
USED_BY_EVERY_RENDER = "every render"
# A trained (person) LoRA no actor has is fused nowhere.
CAST_LORA_UNBOUND_PERSON = "not used: given to no actor (give it to an actor in the Cast, or restore its actor)"
# W23 (the Owner: "It isn't in training, it's a video lora like the others"): a LoRA of no declared role is a plain
# video LoRA, fused into every render; it is never an actor's.
PLAIN_LORA = "Video LoRA"
PLAIN_LORA_NOTE = "fused into every render"
PLAIN_ROLE = "video"
CAST_LORA_FUSED_NOW = "the GPU worker has it fused now (the current segment's cast)"


class PickRejected(UserError, ValueError):
    """A pick names no picker or no current candidate; the message is user-facing."""


LTX_SWITCH = f"{picks_module.LORA_ON_PREFIX}{layout.LTX_BASE}:"  # an image LoRA's switch names its model (L6)
LTX_STRENGTH = picks_module.strength_key(layout.LTX_BASE, "")  # W12: an LTX LoRA's strength set in the app
NEXT_SEGMENT, NEXT_IMAGE_JOB = "the next segment", "the next image job"
# W12: what a strength control says (the Owner's decision of 2026-11-27: the strength is adjusted in the app).
STRENGTH_RELOAD_NOTE = ("Changing it reloads the video model at the next segment, so that segment starts later. "
                        "A render already running keeps its strength.")  # fmt: skip
STRENGTH_IMAGE_NOTE = "A change applies from the next image job; a job already running keeps its strength."
STRENGTH_FROM = {"app": "set here", "file": "from the LoRA's file", "default": "default"}
ROLE_NAMES = {"identity": "actor identity", "other": "other", "outpaint": "outpaint"}
# W87: the actors' picture LoRAs (FLUX.2 [klein]), rows of the Image group under their own heading.
PICTURE_ROLE = "actor picture"
PICTURES_TITLE = "Actors' picture LoRAs"
PICTURES_NONE = "No actor has a picture LoRA yet."
PICTURES_NOTE = ("An actor's picture LoRA is fused only into the pictures that actor is in: Generate with the actor, "
                 "keyframe edits in a scene whose cast has them, and pictures for a new scene they are chosen for in its "
                 "panel (a changed cast loads the image model again once). Its trigger is put where the prompt names the "
                 "actor.")  # fmt: skip
PICTURE_ZERO = "not used: its strength is 0"
# #75: each use a picture LoRA is checked for (its row's ``used_by`` and its notes), with the model that use loads.
PICTURE_USES = {"generate": "Generate", "stills": "keyframe edits"}
PICTURE_USED_BY = {"generate": "Generate with {name}", "stills": "keyframe edits for scenes with {name}"}


def transformer_file(bundle: Any) -> tuple[str, str | None]:
    """W39: the video model and the transformer file name a selection renders with (the key of its LoRA switches)."""
    from i_am_the_director_now.models.overrides import LTX_SLOTS

    role = LTX_SLOTS["transformer"]
    f = next((f for f in getattr(bundle, "identity", ()) if f.role == role), None)
    return (getattr(bundle, "model", None) or layout.SYSTEM_VIDEO_MODEL), (Path(f.path).name if f is not None else None)


def video_switch_key(bundle: Any, name: str) -> str:
    """W39: the key a video LoRA's switch sets now: remembered for the transformer file ``bundle`` uses."""
    model, model_file = transformer_file(bundle)
    return picks_module.file_switch_key(model, model_file, name) if model_file else LTX_SWITCH + name


def is_video_key(key: str) -> bool:
    from i_am_the_director_now.models.overrides import LTX_SLOTS

    return key in LTX_SLOTS or key == picks_module.VIDEO_MODEL or key.startswith((
        LTX_SWITCH, LTX_STRENGTH, picks_module.FILE_SWITCH_PREFIX))  # fmt: skip


def is_image_key(key: str) -> bool:
    return key == picks_module.IMAGE_MODEL or key.startswith(picks_module.LORA_USE_PREFIX) or (
        key.startswith(picks_module.LORA_ON_PREFIX) and not key.startswith(LTX_SWITCH)) or (
        key.startswith(picks_module.STRENGTH_PREFIX) and not key.startswith(LTX_STRENGTH)) or (
        key.startswith(picks_module.PICTURE_STRENGTH_PREFIX))  # fmt: skip  # W87: an image job's


def is_switch_key(key: str) -> bool:
    return key.startswith((picks_module.LORA_ON_PREFIX, picks_module.LORA_USE_PREFIX, picks_module.FILE_SWITCH_PREFIX))


def is_director_key(key: str) -> bool:
    return key == "director"


def applies_to(key: str) -> str:
    if key.startswith(picks_module.LORA_USE_PREFIX):
        return USE_APPLIES.get(key.rsplit(":", 1)[1], NEXT_IMAGE_JOB)
    return NEXT_SCENE if is_video_key(key) else NEXT_LAUNCH if is_director_key(key) else NEXT_IMAGE_JOB


@dataclass
class ModelsContext:
    """What the launch selected and how to select again (held by the scene runtime)."""

    settings: Any
    disabled: frozenset[str]
    load_picks: Callable[[], dict[str, str]]  # the stored picks
    save_picks: Callable[[dict[str, str]], None]
    director: Any  # the running director's SelectedBundle
    director_fallback: str | None
    bundles: dict[str, Any]  # every GPU SelectedBundle this launch selected, by bundle id
    plain: str  # the plain GPU bundle now adopted
    adopted_picks: dict[str, str]  # the video picks the adopted selection used
    reselect: Callable[[], Any] | None = None  # current picks -> GpuSelection
    planned: Any = None  # a GpuSelection with picks not applied yet (the next scene adopts them)
    director_planned: Any = None  # the director SelectedBundle the next launch would use (None: the running one)
    lock: threading.RLock = field(default_factory=threading.RLock)
    # W12: the cast's (actor id, LoRA id) pairs now: an actor's LoRA strength is kept by actor and selected as the
    # strength of the LoRA that actor has (None: no cast).
    actor_loras: Callable[[], Any] | None = None
    # W87: the actors with a picture LoRA now (``actor_loras.CastMember``s; None: no cast).
    actor_pictures: Callable[[], Any] | None = None

    def picks(self) -> dict[str, str]:
        return picks_module.normalized(self.load_picks())

    def video_picks(self) -> dict[str, str]:
        """The video picks a selection now would use (the actors' strengths written per LoRA)."""
        stored = self.picks()
        pairs = self.actor_loras() if self.actor_loras is not None else ()
        return picks_module.with_actor_strengths(picks_module.subset(stored, is_video_key), stored, pairs,
                                                 layout.LTX_BASE)  # fmt: skip

    def strength_picks(self) -> dict[str, str]:
        """The picks a strength change selects with now (W12: it applies from the next segment): the adopted picks,
        with every LoRA strength as set now. Every other pick stays pending until the next scene start."""
        current = {k: v for k, v in self.video_picks().items() if picks_module.is_strength_key(k)}
        kept = {k: v for k, v in self.adopted_picks.items() if not picks_module.is_strength_key(k)}
        return {**kept, **current}

    def remember(self, selection: Any) -> None:
        for bundle in getattr(selection, "bundles", {}).values():
            self.bundles[bundle.bundle_id] = bundle

    @property
    def dirty(self) -> bool:
        return self.video_picks() != self.adopted_picks


# --- pickers -------------------------------------------------------------------------------------------------------


def _slot(bundle: Any, name: str) -> Any:
    """The report of slot ``name``: the one that chose (S14: with overrides disabled, a part whose system folder holds
    two files has a disabled report for its override files and a chain report for the system ones; the picker is the
    chain's)."""
    found = [s for s in getattr(bundle, "slots", ()) if s.slot == name]
    return next((s for s in found if s.status != "disabled"), found[0] if found else None)


def _models(ctx: ModelsContext) -> Path:
    return layout.models_root(ctx.settings)


def _override_options(ctx: ModelsContext, slot: str, report: Any) -> list[dict[str, str]]:
    """A picker's options: each candidate with its path (the report's own options, override first)."""
    paths = {name: path for name, path, _source in getattr(report, "options", ())}
    root = Path(ctx.settings.models_overrides_dir) / slot
    return [{"name": name, "label": name, "path": paths.get(name) or layout.shown(root / name, _models(ctx))}
            for name in report.candidates]  # fmt: skip


def picker_of(report: Any, options: list[dict[str, str]], key: str) -> dict[str, Any] | None:
    if report is None or (len(options) < 2 and report.picked is None):
        return None
    return {"key": key, "options": options, "selected": report.picked, "in_effect": report.chosen,
            "default": options[0]["name"] if options else None, "applies_to": applies_to(key)}  # fmt: skip


def options_for(ctx: ModelsContext, key: str, image: Any = None) -> list[str]:
    """The candidate names a picker offers now (a pick must name one of them)."""
    if is_image_key(key):
        from i_am_the_director_now.imagegen import detect

        found = image if image is not None else detect.installed(ctx.settings)
        if key == picks_module.IMAGE_MODEL:
            return [m.id for m in found.ranked_models()]
        return []
    if is_director_key(key):
        bundle = ctx.director_planned or ctx.director
    else:
        bundle = ctx.planned.bundles.get(ctx.planned.bundle_id) if ctx.planned is not None else ctx.bundles.get(ctx.plain)
    report = _slot(bundle, key)
    return list(report.candidates) if report is not None else []


def switch_keys(ctx: ModelsContext) -> set[str]:
    """Every LoRA switch that can be set now: the LTX LoRA folders' entries (not the trained ones; one switch each) and
    every image LoRA installed, one switch per use its model can serve."""
    from i_am_the_director_now.imagegen import detect

    keys = set()
    bundle = ctx.planned.bundles.get(ctx.planned.bundle_id) if ctx.planned is not None else ctx.bundles.get(ctx.plain)
    model, model_file = transformer_file(bundle)
    for s in getattr(bundle, "slots", ()):
        # W39: a video LoRA's switch is remembered for the transformer file in use (``lora-with:``), its ``lora-on:``
        # value is still accepted.
        if s.slot.startswith("lora/") and s.kind is not None:
            name = s.slot.rsplit("/", 1)[1]
            keys.add(LTX_SWITCH + name)
            if model_file is not None:
                keys.add(picks_module.file_switch_key(model, model_file, name))
    for x in detect.installed(ctx.settings).loras:
        if x.role == detect.OUTPAINT:  # applied by Fit's outpaint itself, never switched
            continue
        keys.update(detect.use_key(x, use) for use in detect.USES)
    return keys


def carry_over(stored: dict[str, str], key: str, keys: set[str]) -> None:
    """Before the first per-use switch of an image LoRA (``key``), its old single switch
    ``lora-on:<model>:<name>`` is written into every use of it that has no switch yet (``keys``: the switches that
    exist) and removed, so nothing the user set is lost and the per-use switches win from then on; never into Fit (``detect.NOT_CARRIED``), which keeps its default (look-changing LoRAs off)."""
    from i_am_the_director_now.imagegen import detect

    name = key[len(picks_module.LORA_USE_PREFIX):].rsplit(":", 1)[0]
    old = stored.pop(picks_module.LORA_ON_PREFIX + name, None)
    if old not in (picks_module.ON, picks_module.OFF):
        return
    for k in sorted(keys):
        base, use = k.rsplit(":", 1)
        if base == f"{picks_module.LORA_USE_PREFIX}{name}" and use not in detect.NOT_CARRIED and k not in stored:
            stored[k] = old


def _switch(key: str, on: bool, default_on: bool, picks: Mapping[str, str], applies: str) -> dict[str, Any]:
    return {"key": key, "on": on, "default_on": default_on, "set": key in picks, "applies_to": applies}


def set_pick(ctx: ModelsContext, key: str, choice: str | None) -> dict[str, str]:
    """Store (``choice``) or clear (None) one pick; returns the stored picks. Refuses a key that is no picker now and
    a choice that is no current candidate."""
    if picks_module.is_strength_key(key) or key.startswith(picks_module.PICTURE_STRENGTH_PREFIX):
        raise PickRejected("a LoRA strength is set with its strength control (PUT /api/settings/lora-strength)")
    keys: set[str] | None = None
    if choice is not None and is_switch_key(key):
        if choice not in (picks_module.ON, picks_module.OFF):
            raise PickRejected("a LoRA is switched on or off")
        keys = switch_keys(ctx)
        if key not in keys:
            if key.startswith(picks_module.LORA_ON_PREFIX) and not key.startswith(LTX_SWITCH):
                raise PickRejected("an image LoRA is switched per use: lora-use:<model>:<name>:<use> "
                                   "(generate, fit, stills)")  # fmt: skip
            from i_am_the_director_now.imagegen import detect

            if any(key in {detect.use_key(x, u) for u in detect.USES} | {detect.switch_key(x)}
                   for x in detect.installed(ctx.settings).loras if x.role == detect.OUTPAINT):  # fmt: skip
                raise PickRejected("an outpaint LoRA has no switch: Fit's outpaint applies it itself")
            prefix = picks_module.LORA_USE_PREFIX if key.startswith(picks_module.LORA_USE_PREFIX) else \
                picks_module.LORA_ON_PREFIX  # fmt: skip
            raise PickRejected(f"there is no LoRA {key[len(prefix):]!r} to switch")
    elif choice is not None:
        names = options_for(ctx, key)
        if not names:
            raise PickRejected(f"there is nothing to choose for {key!r}")
        if choice not in names:
            raise PickRejected(f"{choice!r} is not one of the candidates for {key!r}: {', '.join(names)}")
    with ctx.lock:
        stored = ctx.picks()
        if key.startswith(picks_module.LORA_USE_PREFIX):
            carry_over(stored, key, keys if keys is not None else switch_keys(ctx))
        if choice is None:
            stored.pop(key, None)
        else:
            stored[key] = choice
        ctx.save_picks(stored)
        return stored


def video_lora_names(ctx: ModelsContext) -> set[str]:
    """Every LTX LoRA a strength can be set for now: the ones the current (or planned) selection loaded, and the
    switched-off ones of its LoRA folders."""
    names: set[str] = set()
    for bundle in (ctx.bundles.get(ctx.plain), ctx.planned.bundles.get(ctx.planned.bundle_id) if ctx.planned else None):
        if bundle is None:
            continue
        for lora in (*getattr(bundle, "loras", ()), *getattr(bundle, "cast_loras", ())):
            names.add(lora.id)
        for s in getattr(bundle, "slots", ()):
            if s.status == "off" and s.slot.startswith(("lora/", "trained/")):
                names.add(s.slot.rsplit("/", 1)[1].removesuffix(".safetensors"))
    return names


def set_strength(ctx: ModelsContext, key: str, value: Any) -> tuple[dict[str, str], str]:
    """Store (``value``) or remove (None: "Reset") a LoRA strength set in the app (W12); returns the stored picks and
    when it applies. ``value`` is checked against the range and rounded to 3 decimals (``picks.checked_strength``;
    W12b: a value outside it is refused, never clamped). Refuses a key that names no LoRA (or no actor with a LoRA)
    now."""
    if value is not None:
        try:
            value = picks_module.checked_strength(value)
        except picks_module.StrengthRejected as exc:
            raise PickRejected(words_or_raise(exc)) from None
    actor_lora = None
    if key.startswith(picks_module.ACTOR_STRENGTH_PREFIX):
        actor = key[len(picks_module.ACTOR_STRENGTH_PREFIX):]
        actor_lora = next((lora_id for lora_id, a in actors_of(ctx).items() if a == actor), None)
        if actor_lora is None:
            raise PickRejected(f"the actor {actor!r} has no LoRA whose strength could be set")
        applies = NEXT_SEGMENT
    elif key.startswith(picks_module.PICTURE_STRENGTH_PREFIX):  # W87: an actor's picture LoRA, kept by actor
        actor = key[len(picks_module.PICTURE_STRENGTH_PREFIX):]
        if actor not in {m.actor_id for m in pictures_of(ctx)}:
            raise PickRejected(f"the actor {actor!r} has no picture LoRA whose strength could be set")
        applies = NEXT_IMAGE_JOB
    elif key.startswith(LTX_STRENGTH):
        name = key[len(LTX_STRENGTH):]
        if name not in video_lora_names(ctx):
            raise PickRejected(f"there is no video LoRA {name!r}")
        applies = NEXT_SEGMENT
    elif key.startswith(picks_module.STRENGTH_PREFIX):
        from i_am_the_director_now.imagegen import detect

        if key not in {picks_module.strength_key(x.base, x.id) for x in detect.installed(ctx.settings).loras}:
            raise PickRejected(f"there is no image LoRA {key[len(picks_module.STRENGTH_PREFIX):]!r}")
        applies = NEXT_IMAGE_JOB
    else:
        raise PickRejected("a strength key is lora-strength:<model>:<name>, actor-strength:<actor id> or "
                           "actor-picture-strength:<actor id>")  # fmt: skip
    with ctx.lock:
        stored = ctx.picks()
        if actor_lora is not None:  # one value per LoRA: the actor's replaces one set for the LoRA itself
            stored.pop(picks_module.strength_key(layout.LTX_BASE, actor_lora), None)
        if value is None:
            stored.pop(key, None)
        else:
            stored[key] = picks_module.strength_text(value)
        ctx.save_picks(stored)
        return stored, applies


# --- the view ------------------------------------------------------------------------------------------------------


def _file_entry(ctx: ModelsContext, f: Any) -> tuple[str, str]:
    source = "override" if f.source == "override" else "default"
    return layout.shown(f.path, _models(ctx)), source


def _lora_path(ctx: ModelsContext, lora: Any, source: str | None = None) -> tuple[str, str]:
    """A LoRA's path and source: ``trained`` (an actor's), else its folder's source (``system`` /
    ``override``; ``lora`` for U5's lora\\ltx-2.5\\)."""
    ref = str(lora.ref)
    if ref.startswith("training/"):  # a record from before the trained LoRAs lived in their video model
        return "\\".join(("<state>", *ref.split("/"))), "trained"
    if f"/{layout.TRAINED}/" in ref:
        return layout.shown(lora.path, layout.models_root(ctx.settings)), "trained"
    return layout.shown(lora.path, _models(ctx)), source or "lora"


def _component(id_: str, label: str, path: str | None, source: str, *, state: str = "in use",
               loaded: bool | None = None, notes: list[str] | None = None, move_to: str | None = None,
               picker: dict[str, Any] | None = None, loaded_path: str | None = None, role: str | None = None,
               strength: float | None = None, switch: dict[str, Any] | None = None,
               parts: list[dict[str, str]] | None = None, part_of: str | None = None,
               used_by: list[str] | None = None) -> dict[str, Any]:  # fmt: skip
    """One row of the view. (the Owner's report of 2026-11-25: "Language model and director model both list
    and seem to show the same model override"): one row per model. ``part_of``: the id of the model row this file is a
    part of (the model in use lists its part files as sub-rows, each with its own picker, loaded state and notes, instead
    of a second listing); ``used_by``: what uses this model (the director, scenes, Generate, ...)."""
    return {"id": id_, "label": label, "path": path, "source": source, "state": state, "loaded": loaded,
            "loaded_path": loaded_path, "notes": notes or [], "move_to": move_to, "picker": picker, "role": role,
            "strength": strength, "switch": switch, "parts": parts or [], "part_of": part_of,
            "used_by": used_by or []}  # fmt: skip


def image_parts(model: Any, models: Path) -> list[dict[str, str]]:
    """An image model's parts with their folders and sources (an override folder overlays the system
    copy part by part). A single transformer file's transformer is that file (the paired folder gives the rest)."""
    from i_am_the_director_now.imagegen import detect

    single = model.layout == detect.SINGLE_FILE
    return [{"name": name, "path": layout.shown(model.path, models), "source": model.source}
            if single and name == "transformer" else {"name": name, "path": layout.shown(path, models), "source": source}
            for name, path, source in model.parts]  # fmt: skip


def single_file_notes(model: Any) -> list[str]:
    """What a single transformer file is, as the detection read it from its header (a GGUF's types, ADR 0035), and
    where its other parts come from."""
    from i_am_the_director_now.imagegen import detect

    return [f"{Path(model.path).name}: {model.evidence}"] if model.layout == detect.SINGLE_FILE else []


LORA_PART = "lora:"  # a scene part kind for a LoRA: "lora:<its kind>", "lora:video" for a plain video LoRA


def part_label(kind: str) -> str:
    """The Settings > Models label of a scene part kind (:func:`scene_parts`): a video part's row label ("Text encoder"),
    a LoRA's ("Video LoRA", "Actor LoRA", ...)."""
    if kind.startswith(LORA_PART):
        lora_kind = kind[len(LORA_PART):]
        return PLAIN_LORA if lora_kind == PLAIN_ROLE else KIND_LABELS.get(lora_kind, lora_kind)
    return ROLE_LABELS.get(kind, kind)


def scene_parts(bundle: Any) -> tuple[str, tuple[tuple[str, str], ...]]:
    """W25 (the Owner: "The history says 'Video model: default model' but my settings say the override is in place and
    used"): what a scene's bundle is made of, recorded when the scene starts. The video model whose parts it renders
    (Settings' "Video model <name>"; the system model when none was selected) and each of the user's own files it
    includes, as ``(kind, name)`` in Settings' order: every part file from the overrides tree (kind: its slot,
    "text_encoder"; name: its file name), then every LoRA fused into it that is not a system download (kind:
    ``lora:<kind>``; name: its id). A cast actor's LoRA is fused per segment, not into the scene's bundle."""
    from i_am_the_director_now.models.lora import plain_lora
    from i_am_the_director_now.models.overrides import LTX_SLOTS, OVERRIDE

    slot_of = {role: slot for slot, role in LTX_SLOTS.items()}
    parts = [(slot_of.get(f.role, f.role), Path(f.path).name) for f in getattr(bundle, "identity", ())
             if f.source == OVERRIDE]  # fmt: skip
    for lora in getattr(bundle, "loras", ()):
        report = next((s for s in getattr(bundle, "slots", ()) if s.status == "selected" and "/" in s.slot
                       and s.slot.rsplit("/", 1)[1] in (lora.id, lora.id + ".safetensors")), None)  # fmt: skip
        if getattr(report, "source", None) == layout.SYSTEM:
            continue  # downloaded with the app
        parts.append((LORA_PART + (PLAIN_ROLE if plain_lora(lora) else lora.kind), lora.id))
    return getattr(bundle, "model", None) or layout.SYSTEM_VIDEO_MODEL, tuple(parts)


def _bundle_files(bundle: Any) -> dict[str, Any]:
    from i_am_the_director_now.models.overrides import LTX_SLOTS

    by_role = {f.role: f for f in getattr(bundle, "identity", ())}
    return {slot: by_role.get(role) for slot, role in LTX_SLOTS.items()}


def video_group(ctx: ModelsContext, *, planned: Any, loaded_id: str | None, scene_id: str | None,
                bound: Mapping[str, str] | None = None, cast_bundles: Any = None,
                memory: Any = None) -> dict[str, Any]:  # fmt: skip
    """The LTX components of ``planned`` (the bundle a scene started now renders on) against the worker's.
    ``memory``: the computer's memory now (``host_memory.Memory``, W59; None: nothing is recommended).

    ``cast_bundles`` (``lora_bindings.CastBundles``) tells a worker that serves a base bundle with a
    segment cast's identity LoRAs fused from one that serves another model."""
    from i_am_the_director_now.models.overrides import ASSETS_NOTE, METADATA_NOTE

    loaded = ctx.bundles.get(loaded_id) if loaded_id else None
    files = _bundle_files(planned)
    loaded_files = _bundle_files(loaded) if loaded is not None else {}
    models = video_models(ctx, planned)
    # The slot files are the parts of the model scenes render on, listed once, under its row.
    owner = next((m["id"] for m in models if m["used_by"]), None)
    components = []
    for slot, f in files.items():
        if f is None:
            continue
        path, source = _file_entry(ctx, f)
        report = _slot(planned, slot)
        notes = list(report.notes) if report is not None else []
        state = "in use"
        if report is not None and report.status == "rejected":
            notes.append(f"the override is refused: {report.reason}; the shipped default is used")
        elif report is not None and report.status == "disabled":
            notes.append(f"{report.reason}: the shipped default is used")
        if getattr(f, "assets_from", None) is not None:
            notes.append(ASSETS_NOTE)
        if getattr(f, "metadata_from", None) is not None:  # a GGUF transformer (ADR 0035)
            notes.append(METADATA_NOTE)
        # S14: what each candidate file is, as the app detected it from its header (or why it is refused).
        if report is not None and getattr(report, "formats", ()):
            notes += [f"{name}: {words}" for name, words in report.formats]
        elif getattr(f, "decoded", False):
            notes.append(f"format: {plain_words(f.format)}")
        was = loaded_files.get(slot)
        is_loaded = None if loaded is None else (was is not None and was.path == f.path)
        loaded_path = None if was is None or is_loaded else _file_entry(ctx, was)[0]
        picker = None if report is None else picker_of(report, _override_options(ctx, slot, report), slot)
        components.append(_component(slot, ROLE_LABELS.get(slot, slot), path, source, state=state, loaded=is_loaded,
                                     notes=notes, picker=picker, loaded_path=loaded_path, part_of=owner))  # fmt: skip
    downloads = optional_downloads(ctx, owner)
    components = [*models, *components, *downloads, *_lora_components(ctx, planned, loaded, bound or {})]
    return {"id": "video", "title": "Video", "applies_to": NEXT_SCENE, "components": components,
            "bundle": _bundle_line(planned.bundle_id, loaded_id, scene_id, cast_bundles),
            "video": video_choices(ctx, planned, models, downloads, memory)}  # fmt: skip


# --- W39: the Video tab's choices (the Owner's decisions of 2026-11-29) ---------------------------------------------
# "The models section of the settings needs some simplification. It was confusing to pick the version of the video
# model that I wanted and to turn off the two LoRA that fight with it." The Video tab shows the video model's choices
# first (its model file, its text encoder when there is a choice, the notes in the chosen file, the LoRAs with this
# model file) and everything else under "More" (the components above).

YOUR_FILE, OFFICIAL = "your file", "official"
CHOICES_APPLY = "Model files and LoRA switches apply from the next scene; strengths from the next segment."
AUTOMATIC = "Automatic"
LORAS_HEADING = "LoRAs with this model file"
SAVED_NOTE = "Saved · used from the next scene"
FILE_NOTES_LABEL = "Notes in this file"
FILE_NOTES_WHOSE = "The file's creator wrote these words into it; shown as written."
STRENGTHS_NOTE = ("Changing a strength reloads the video model at the next segment, so that segment starts later; a "
                  "render already running keeps its strength.")  # fmt: skip
FACTOR_BYTES = 2  # LoRA factors on a 4-bit transformer are held as BF16 (inference/nvfp4.load_runtime_factors)


def _official_names() -> dict[str, str]:
    """The official files' short names: the system video model's part files and the optional NVFP4 file."""
    from i_am_the_director_now.models.manifest import BUNDLE_SPECS

    names = {}
    for spec_name, labels in (("ltx", ("LTX-2.5 distilled", "LTX-2.5 text encoder", "LTX-2.5 video VAE",
                                       "LTX-2.5 audio VAE", "LTX-2.5 spatial upscaler")),
                              ("ltx-nvfp4-transformer", ("LTX-2.5 distilled NVFP4",))):  # fmt: skip
        spec = BUNDLE_SPECS.get(spec_name)
        if spec is not None:
            for path, label in zip(spec.files, labels, strict=False):
                names[spec.local(path).rsplit("/", 1)[-1]] = label
    return names


def option_label(name: str, source: str | None, words: str | None, size: int | None) -> str:
    """``<name> · <whose> · <format words> · <size>``: a short name (an official file by what it is, any other
    without ``.safetensors``), "your file" or "official", the format in a few words and the decimal size."""
    from i_am_the_director_now.models.downloads import size_text

    official = source != layout.OVERRIDE
    short = _official_names().get(name) if official else None
    parts = [short or name.removesuffix(".safetensors"), OFFICIAL if official else YOUR_FILE]
    if words:
        parts.append(words)
    if size:
        parts.append(size_text(size))
    return " · ".join(parts)


def _identity_words(f: Any) -> str | None:
    from i_am_the_director_now.models.weight_formats import short_words

    fmt = getattr(f, "format", None)
    if fmt and fmt != "native":
        return short_words(fmt)
    from i_am_the_director_now.models.formats import read_safetensors_header

    try:  # read as stored: its dtypes, from the header
        return short_words("native " + "/".join(sorted({t.dtype for t in read_safetensors_header(Path(f.path))
                                                         .tensors.values()})))  # fmt: skip
    except (OSError, ValueError):
        return None


def file_choice(ctx: ModelsContext, planned: Any, slot: str, *, always: bool) -> dict[str, Any] | None:
    """One part's dropdown: every usable candidate (in the order the automatic choice tries them) with its label, and
    "Automatic: <the one it uses>" first; None when there is nothing to choose (``always``: the one file used, as a
    single option). A pick that is not usable any more says so (``fallback``)."""
    report = _slot(planned, slot)
    if report is None or not report.candidates:
        f = _bundle_files(planned).get(slot)
        if f is None or not always:
            return None
        name = Path(f.path).name
        source = layout.OVERRIDE if f.source == "override" else layout.SYSTEM
        label = option_label(name, source, _identity_words(f), getattr(f, "bytes", None))
        return {"key": slot, "options": [{"name": name, "label": label}], "selected": None, "in_effect": name,
                "automatic": f"{AUTOMATIC}: {label}", "fallback": None, "applies_to": NEXT_SCENE}  # fmt: skip
    usable = set(report.usable or report.candidates)
    sources = {n: src for n, _path, src in report.options}
    words, sizes = dict(report.short_formats), dict(report.sizes)
    names = [n for n in report.candidates if n in usable]
    if len(names) < 2 and report.picked is None and not always:
        return None
    labels = {n: option_label(n, sources.get(n), words.get(n), sizes.get(n)) for n in names}
    automatic = names[0] if names else report.chosen
    fallback = None
    if report.picked is not None and report.picked != report.chosen:
        used = labels.get(report.chosen or "", report.chosen or "the official file")
        fallback = f"Your pick {report.picked} is not usable now: {used} is used."
    return {"key": slot, "options": [{"name": n, "label": labels[n]} for n in names], "selected": report.picked,
            "in_effect": report.chosen, "automatic": f"{AUTOMATIC}: {labels.get(automatic or '', automatic)}",
            "fallback": fallback, "applies_to": NEXT_SCENE}  # fmt: skip


def chosen_file_notes(planned: Any) -> list[dict[str, str]]:
    """The human text in the ``__metadata__`` of the transformer file used (its report's; the official file alone in
    its part has no report: its header is read here, as the check reads it)."""
    from i_am_the_director_now.models.formats import read_safetensors_header
    from i_am_the_director_now.models.overrides import file_notes

    report = _slot(planned, "transformer")
    if report is not None and report.candidates:
        notes = report.file_notes
    else:
        f = _bundle_files(planned).get("transformer")
        try:
            notes = file_notes(read_safetensors_header(Path(f.path)).metadata) if f is not None else ()
        except (OSError, ValueError):
            notes = ()
    return [{"key": k, "text": v} for k, v in notes]


def factor_bytes(path: Path) -> int:
    """What a LoRA file's factor pairs take as BF16 in RAM (from its header's shapes; nothing else is read)."""
    from i_am_the_director_now.models.formats import read_safetensors_header
    from i_am_the_director_now.models.lora import ALPHA, FACTOR_SUFFIXES

    total = 0
    for name, t in read_safetensors_header(Path(path)).tensors.items():
        if name.endswith(FACTOR_SUFFIXES) and not name.endswith(ALPHA):
            n = 1
            for d in t.shape:
                n *= d
            total += n * FACTOR_BYTES
    return total


def video_memory_mode(bundle: Any) -> tuple[str, float]:
    """W56: how the video worker holds ``bundle``'s weights in host RAM, for the check before it fills them
    (``host_memory.VIDEO_WORKER``): ``NVFP4`` when the transformer file keeps layers 4-bit, with the GiB its LoRAs'
    run-time factors take beside it (page-locked, ``inference/nvfp4.load_runtime_factors``); else ``FP8`` and 0 (LoRAs
    are fused into the retained weights). An unknown bundle (None): the default FP8 path."""
    from i_am_the_director_now import host_memory
    from i_am_the_director_now.models.weight_formats import kept_layers

    f = None if bundle is None else _bundle_files(bundle).get("transformer")
    if f is None or not kept_layers(getattr(f, "weight_format", None)):
        return host_memory.FP8, 0.0
    return host_memory.NVFP4, lora_factors_gib(bundle)


def lora_factors_gib(bundle: Any) -> float:
    """The GiB an NVFP4 transformer page-locks for the run-time factors of ``bundle``'s LoRAs (W59: also asked of an
    FP8 bundle, for what picking the 4-bit file instead would need)."""
    from i_am_the_director_now import host_memory

    try:
        total = sum(factor_bytes(lora.path) for lora in getattr(bundle, "loras", ()) if float(lora.strength))
    except (OSError, ValueError):
        total = 0
    return math.ceil(total / host_memory.GIB * 10) / 10


def memory_line(planned: Any, on: list[Any]) -> str | None:
    """With a 4-bit (NVFP4) transformer the LoRAs that are on are applied while rendering, their factors held in main
    memory: one line saying about how much (information only)."""
    from i_am_the_director_now.models.downloads import size_text
    from i_am_the_director_now.models.weight_formats import kept_layers

    f = _bundle_files(planned).get("transformer")
    if f is None or not kept_layers(getattr(f, "weight_format", None)) or not on:
        return None
    try:
        total = sum(factor_bytes(lora.path) for lora in on if float(lora.strength))
    except (OSError, ValueError):
        return None
    if not total:
        return None
    return ("With a 4-bit model file, LoRAs that are on use extra main memory while rendering (about "
            f"{size_text(total)} for these).")  # fmt: skip


def four_bit_recommendation(planned: Any, downloads: list[dict[str, Any]], memory: Any) -> dict[str, Any] | None:
    """W59 (ADR 0030): on a PC with too little RAM, the 4-bit (NVFP4) transformer recommended under the Model file
    dropdown: its text (``host_memory.four_bit_advice``) and the one action that gets there, ``pick`` (a 4-bit file is
    there: the official one, which the memory figures were measured with, before any other) or, with no such file,
    None (the optional download beside it is the action). None: nothing to recommend, or nothing to act on. The file
    is never picked for the user."""
    from i_am_the_director_now import host_memory

    text = host_memory.four_bit_advice(memory, video_memory_mode(planned)[0], lora_factors_gib(planned))
    if text is None:
        return None
    report = _slot(planned, "transformer")
    names = () if report is None else tuple(getattr(report, "kept_4bit", ()))
    if names:
        official = {n for n, _path, src in report.options if src == layout.SYSTEM}
        name = next((n for n in names if n in official), names[0])
        return {"text": text, "pick": {"key": "transformer", "choice": name, "label": f"Use {_short_name(name)}"}}
    return {"text": text, "pick": None} if downloads else None


def _short_name(name: str) -> str:
    """A model file's short name: the official file's, else its own without ``.safetensors`` (as ``option_label``)."""
    return _official_names().get(name, name.removesuffix(".safetensors"))


def _lora_choice(planned: Any, picks: Mapping[str, str], lora_id: str, slot_name: str, source: str | None, on: bool,
                 file_strength: float | None) -> dict[str, Any]:  # fmt: skip
    return {"name": lora_id, "whose": OFFICIAL if source == layout.SYSTEM else YOUR_FILE, "on": on,
            "switch": {"key": video_switch_key(planned, slot_name), "on": on},
            "strength_control": video_strength_control(picks, lora_id, {}, file_strength)}  # fmt: skip


def video_choices(ctx: ModelsContext, planned: Any, models: list[dict[str, Any]],
                  downloads: list[dict[str, Any]], memory: Any = None) -> dict[str, Any]:  # fmt: skip
    """The Video tab's choices (W39): the video model folder's picker (two or more folders only), the model file
    (transformer) dropdown, the text encoder's (two or more usable), the optional download beside the model file, the
    notes in the chosen file, the plain video LoRAs in name order with their switches (remembered per model file) and
    strengths, the 4-bit memory line and when changes apply."""
    from i_am_the_director_now.models.lora import plain_lora

    picks = ctx.picks()
    folder = next((m for m in models if m["used_by"]), None)
    loras: list[tuple[str, dict[str, Any]]] = []
    on_loras = [lora for lora in getattr(planned, "loras", ()) if plain_lora(lora)]
    for lora in on_loras:
        report = next((s for s in planned.slots if s.status == "selected" and s.slot.startswith("lora/")
                       and s.slot.rsplit("/", 1)[1] in (lora.id, lora.id + ".safetensors")), None)  # fmt: skip
        if report is not None:
            loras.append((lora.id, _lora_choice(planned, picks, lora.id, report.slot.rsplit("/", 1)[1], report.source,
                                                True, getattr(lora, "file_strength", None))))  # fmt: skip
    for s in planned.slots:
        if s.status != "off" or not s.slot.startswith("lora/") or not getattr(s, "plain", False):
            continue
        name = s.slot.rsplit("/", 1)[1]
        file = (s.manifest or {}).get("strength")
        loras.append((name.removesuffix(".safetensors"), _lora_choice(
            planned, picks, name.removesuffix(".safetensors"), name, s.source, False,
            None if file is None else float(file))))  # fmt: skip
    return {
        "model_picker": folder["picker"] if folder is not None else None,
        "model_file": file_choice(ctx, planned, "transformer", always=True),
        "text_encoder": file_choice(ctx, planned, "text_encoder", always=False),
        "download": next(({**d["download"], "label": d["label"], "notes": d["notes"]} for d in downloads), None),
        "recommendation": four_bit_recommendation(planned, downloads, memory),
        "file_notes": chosen_file_notes(planned),
        "file_notes_label": FILE_NOTES_LABEL, "file_notes_whose": FILE_NOTES_WHOSE,
        "loras_heading": LORAS_HEADING,
        "loras": [row for _, row in sorted(loras, key=lambda item: (item[0].lower(), item[0]))],
        "strength_note": STRENGTHS_NOTE,
        "memory": memory_line(planned, on_loras),
        "applies": CHOICES_APPLY,
        "saved": SAVED_NOTE,
    }


FAMILY_NAMES = {"ltx": "LTX"}
OPTIONAL_NOTE = ("optional: once downloaded, the Model file list offers it beside the official file; it is never "
                 "the default and nothing downloads it on its own")


def optional_downloads(ctx: ModelsContext, owner: str | None) -> list[dict[str, Any]]:
    """S14: the optional video model files not downloaded yet (the official NVFP4 transformer), each a row with its
    size and a Download (``POST /api/settings/models/download``, the app's one download service). Downloaded: no row
    (the file is a candidate of its part's picker)."""
    from i_am_the_director_now.models import downloads as dl
    from i_am_the_director_now.models.manifest import GATED_NOTE, ModelLock

    rows = []
    for req in dl.app_requirements():
        if dl.VIDEO_OPTION not in req.operations or req.spec is None or not req.needed(ctx.settings):
            continue
        try:
            locked = ModelLock.load(Path(ctx.settings.models_lock_file)).bundles.get(req.spec.name)
        except (OSError, ValueError):
            locked = None
        size = sum(f.bytes for f in locked.files) if locked is not None else None
        notes = [f"{dl.size_text(size)} to download", OPTIONAL_NOTE]
        if req.spec.gated:
            notes.append(f"{GATED_NOTE.split(':')[0]}: it needs the Hugging Face sign-in and its license accepted")
        row = _component(f"download:{req.name}", req.label, None, "system", state="not downloaded", notes=notes,
                         part_of=owner)  # fmt: skip
        row["download"] = {"model": req.name, "bytes": size, "size_text": dl.size_text(size)}
        rows.append(row)
    return rows


def _model_state(name: str, chosen: str | None, refused: str | None) -> str:
    return "in use" if name == chosen else "refused" if refused else "available"


def video_models(ctx: ModelsContext, planned: Any) -> list[dict[str, Any]]:
    """Every video model found, the one the next scene renders on first: its family, base and every
    reason it is not used; the video-model picker on the one in use. The parts of a model not in use with their sources
    and paths (the first candidate of each); the parts of the one in use are the slot rows of :func:`video_group`
    (listed once, as its parts, each with its picker, loaded state and notes), and it is marked ``used_by``."""
    catalog = tuple(getattr(planned, "catalog", ()) or ())
    chosen = getattr(planned, "model", None)
    report = _slot(planned, picks_module.VIDEO_MODEL)
    out = []
    for m in sorted(catalog, key=lambda m: m.name != chosen):
        if m.name == chosen:
            parts = []  # the slot rows, part_of this row
        else:
            parts = [{"name": slot, "path": f"{files[0].where}\\{files[0].name}", "source": files[0].source}
                     for slot, files in m.parts.items() if files]  # fmt: skip
        notes = list(m.notes)
        family = FAMILY_NAMES.get(m.family or "", m.family or "not known")
        notes.append(f"family {family} ({m.family_evidence})" if m.family_evidence else f"family {family}")
        if m.refused:
            notes.append(f"not used: {m.refused}")
        moves = sorted({p.move_to for files in m.parts.values() for p in files if p.move_to})
        notes += [f"found in the old layout: move to {d}" for d in moves]
        picker = None
        if m.name == chosen and report is not None:
            options = [{"name": n, "label": n, "path": p} for n, p, _s in report.options]
            picker = picker_of(report, options, picks_module.VIDEO_MODEL)
            notes += list(report.notes)
        out.append(_component(f"video-model:{m.name}", f"Video model {m.name}", m.where, m.source,
                              state=_model_state(m.name, chosen, m.refused), notes=notes, picker=picker, parts=parts,
                              move_to=m.move_to, used_by=[USED_BY_SCENES] if m.name == chosen else None))  # fmt: skip
    if catalog and chosen is None and report is not None:
        out.insert(0, _component("video-model", "Video model", None, "default", state="fallback",
                                 notes=[*report.notes, report.reason or ""], used_by=[USED_BY_SCENES]))  # fmt: skip
    return out


USED_BY_DIRECTOR, USED_BY_SCENES = "the director", "scenes"
LANGUAGE_PART_LABELS = {"model": "model", "mmproj": "vision projector (mmproj)"}


def _director_model(planned: Any) -> Any:
    """The language model whose files the director runs: the one selected, else (the overrides ignored, or every
    candidate refused: the shipped files) the one found whose part files are the files used; None when none is."""
    catalog = tuple(getattr(planned, "catalog", ()) or ())
    chosen = getattr(planned, "model", None)
    by_name = next((m for m in catalog if m.name == chosen), None) if chosen is not None else None
    if by_name is not None:
        return by_name
    used = {Path(f.path) for f in getattr(planned, "identity", ())}
    return next((m for m in catalog if m.parts and {Path(p.path) for p in m.parts.values()} == used), None)


def language_models(ctx: ModelsContext, planned: Any) -> list[dict[str, Any]]:
    """Every language model found (the director is a role), the one the director runs first:
    that one's parts are the director's file rows of :func:`director_group` (listed once, under it)."""
    catalog = tuple(getattr(planned, "catalog", ()) or ())
    director = _director_model(planned)
    out = []
    for m in sorted(catalog, key=lambda m: m is not director):
        used = m is director
        parts = [] if used else [{"name": LANGUAGE_PART_LABELS.get(k, k), "path": f"{p.where}\\{p.name}",
                                  "source": p.source} for k, p in sorted(m.parts.items())]  # fmt: skip
        notes = [f"{'model' if k == 'model' else 'projector'} told by {how}" for k, how in sorted(m.evidence.items())]
        if m.refused:
            notes.append(f"not used: {m.refused}")
        out.append(_component(f"language-model:{m.name}", f"Language model {m.name}", m.where, m.source,
                              state="in use" if used else _model_state(m.name, None, m.refused), notes=notes,
                              parts=parts, move_to=m.move_to, used_by=[USED_BY_DIRECTOR] if used else None))  # fmt: skip
    return out


def _bundle_line(planned: str, loaded: str | None, scene: str | None, cast_bundles: Any = None) -> dict[str, Any]:
    from i_am_the_director_now.domain.lora_bindings import cast_of

    base, cast = cast_of(cast_bundles, loaded) if loaded is not None else (None, ())
    planned_base = cast_of(cast_bundles, planned)[0]  # the planned files may carry LoRAs of no actor
    if loaded is None:
        note = "The GPU worker is not running; it starts with the next render, on the planned files."
    elif loaded == planned:
        note = "The GPU worker has these files loaded."
    elif cast and base == planned_base:
        # The planned files with the identity LoRAs the current segment fuses (its actors' and every
        # LoRA given to no actor).
        plural = "s" if len(cast) > 1 else ""
        note = (f"The GPU worker has these files loaded, with the LoRA{plural} {', '.join(cast)} fused for the current "
                "segment: an actor's LoRA only while that actor is in the scene, a LoRA given to no actor in every "
                "render.")  # fmt: skip
    else:
        note = ("The GPU worker has other model files loaded than these: the switch is pending until the next scene "
                "starts or another scene is continued (a segment never switches models midway).")  # fmt: skip
    return {"planned": planned, "loaded": loaded, "scene": scene,
            "pending": loaded is not None and loaded != planned and base != planned_base, "note": note,
            "cast_loras": list(cast)}  # fmt: skip


def strength_control(key: str, *, app: float | None, file: float | None, default: float, applies: str,
                     note: str) -> dict[str, Any]:  # fmt: skip
    """A LoRA's strength control (W12): the value in effect and where it comes from (the app's setting, else the
    LoRA's file, else the default), the range and its decimals (W12b), and when a change applies. "Reset" removes the
    app's value."""
    source = "app" if app is not None else "file" if file is not None else "default"
    value = app if app is not None else file if file is not None else default
    return {"key": key, "value": float(value), "app": app, "file": file, "default": float(default), "source": source,
            "source_label": STRENGTH_FROM[source], "min": picks_module.STRENGTH_MIN, "max": picks_module.STRENGTH_MAX,
            "decimals": picks_module.STRENGTH_DECIMALS, "applies_to": applies, "note": note}  # fmt: skip


def actors_of(ctx: ModelsContext) -> dict[str, str]:
    """LoRA id -> the actor who has it now (W12: an actor's LoRA strength is kept by actor)."""
    if ctx.actor_loras is None:
        return {}
    try:
        return {lora_id: actor_id for actor_id, lora_id in ctx.actor_loras()}
    except Exception:  # noqa: BLE001 - the controls then key by LoRA
        return {}


def pictures_of(ctx: ModelsContext) -> list[Any]:
    """W87: the actors with a picture LoRA now (none without a cast, or when it cannot be read)."""
    if ctx.actor_pictures is None:
        return []
    try:
        return list(ctx.actor_pictures())
    except Exception:  # noqa: BLE001 - the rows are then not shown
        return []


def picture_strength_control(picks: Mapping[str, str], actor_id: str) -> dict[str, Any]:
    """W87: an actor's picture LoRA strength (kept by actor): the app's value, else 1.0."""
    key = picks_module.picture_strength_key(actor_id)
    return strength_control(key, app=picks_module.strength_value(picks.get(key)), file=None,
                            default=picks_module.PICTURE_STRENGTH_DEFAULT, applies=NEXT_IMAGE_JOB,
                            note=STRENGTH_IMAGE_NOTE)  # fmt: skip


def picture_lora_components(ctx: ModelsContext, found: Any, picks: Mapping[str, str],
                            per_use: Mapping[str, Any]) -> list[dict[str, Any]]:  # fmt: skip
    """W87: one row per actor's picture LoRA, each read by its header (as a job reads it, ``actor_loras.choose``) for the
    image model each use loads (#75; ``per_use``: :func:`uses_chosen`): Generate's (it follows the image-model pick)
    and the keyframe edits' (the first klein found, ``still.choose_for``; none when this launch makes no keyframe
    edits). The row is in use when a use takes it (``used_by`` names those), or not used and why (per use when the
    two uses' models differ); with its actor's strength control."""
    from i_am_the_director_now.imagegen import actor_loras, detect

    members = sorted(pictures_of(ctx), key=lambda m: m.lora_id)
    if not members:
        return []
    uses = [(detect.GENERATE, per_use.get(detect.GENERATE))]
    if per_use.get(detect.STILLS) is not None:
        uses.append((detect.STILLS, per_use[detect.STILLS]))
    trained = Path(ctx.settings.trained_picture_lora_dir)
    rows = []
    for m in members:
        file = trained / m.lora_id / f"{m.lora_id}.safetensors"
        label = f"Picture LoRA {m.lora_id} ({m.name}'s)"
        checked: dict[str, tuple[Any, str | None]] = {}  # a model's folder -> (the LoRA as read for it, or why not)
        taken: list[tuple[str, Any, str | None]] = []  # (use, the LoRA as read, or None and why)
        for use, chosen in uses:
            if chosen is None:
                taken.append((use, None, "no image model is installed"))
                continue
            where = chosen.model.where
            if where not in checked:
                applied, skipped = actor_loras.choose(trained, chosen.model, [m], picks, ctx.disabled)
                checked[where] = (applied[0], None) if applied else (None, skipped[0][1] if skipped else "not used")
            taken.append((use, *checked[where]))
        used = [(use, lora) for use, lora, _why in taken if lora is not None]
        missed = [(use, why) for use, lora, why in taken if lora is None]
        notes: list[str] = []
        if used:
            state = "in use"  # the heading says how it is used
            if used[0][1].trigger:
                label += f", trigger {used[0][1].trigger!r}"
        elif missed and all(why == actor_loras.STRENGTH_ZERO for _use, why in missed):
            state, notes = "off", [PICTURE_ZERO]
        else:
            state = "not used"
        if state != "off":
            same = not used and len({why for _use, why in missed}) == 1
            for use, why in missed[:1] if same else missed:
                text = why.removeprefix("not used: ") if why.startswith("not used") else why
                notes.append(f"not used: {text}" if same else f"not used for {PICTURE_USES[use]}: {text}")
        named = {use for use, _lora in used}
        used_by = [text.format(name=m.name) for use, text in PICTURE_USED_BY.items() if use in named]
        control = picture_strength_control(picks, m.actor_id)
        row = _component(f"lora:picture:{m.lora_id}", label, layout.shown(file, layout.models_root(ctx.settings)),
                         "trained", state=state, notes=notes, role=PICTURE_ROLE, strength=control["value"],
                         used_by=used_by)  # fmt: skip
        row["strength_control"] = control
        rows.append(row)
    return rows


def video_strength_key(lora_id: str, actors: Mapping[str, str]) -> str:
    """The key a video LoRA's strength control sets: its actor's when an actor has it, else the LoRA's own."""
    actor = actors.get(lora_id)
    return picks_module.actor_strength_key(actor) if actor else picks_module.strength_key(layout.LTX_BASE, lora_id)


def video_strength_control(picks: Mapping[str, str], lora_id: str, actors: Mapping[str, str],
                           file: float | None) -> dict[str, Any]:  # fmt: skip
    """A video LoRA's control: the app's value (its actor's, else the LoRA's own), else its file's, else 1.0."""
    from i_am_the_director_now.models.lora import DEFAULT_STRENGTH

    key = video_strength_key(lora_id, actors)
    app = picks_module.strength_value(picks.get(key))
    if app is None:
        app = picks_module.strength_value(picks.get(picks_module.strength_key(layout.LTX_BASE, lora_id)))
    return strength_control(key, app=app, file=file, default=DEFAULT_STRENGTH, applies=NEXT_SEGMENT,
                            note=STRENGTH_RELOAD_NOTE)  # fmt: skip


def _lora_components(ctx: ModelsContext, planned: Any, loaded: Any, bound: Mapping[str, str]) -> list[dict[str, Any]]:
    from i_am_the_director_now.models.overrides import SWITCHED_OFF_DEFAULT

    picks = ctx.picks()
    actors = actors_of(ctx)
    fused = {lora.sha256 for lora in getattr(loaded, "loras", ())} if loaded is not None else None
    # An actor LoRA is fused now when the worker's bundle carries that very LoRA (two LoRA folders may
    # hold the same bytes: the id tells them apart).
    fused_now = {(lora.id, lora.sha256) for lora in getattr(loaded, "loras", ())} if loaded is not None else set()
    listed = []
    seen: set[str] = set()
    for lora in (*getattr(planned, "loras", ()), *getattr(planned, "cast_loras", ())):
        if lora.sha256 + lora.id in seen:
            continue
        seen.add(lora.sha256 + lora.id)
        report = next((s for s in planned.slots if s.status == "selected" and "/" in s.slot
                       and s.slot.rsplit("/", 1)[1] in (lora.id, lora.id + ".safetensors")), None)  # fmt: skip
        path, source = _lora_path(ctx, lora, getattr(report, "source", None) if report is not None else None)
        label = KIND_LABELS.get(lora.kind, lora.kind)
        from i_am_the_director_now.models.lora import plain_lora

        plain = plain_lora(lora)
        actor = lora.kind == "identity" and not plain
        if plain:
            label = f"{PLAIN_LORA} {lora.id}"
        elif actor:
            name = bound.get(lora.id)
            label = f"Actor LoRA {lora.id}" + (f" (bound to {name})" if name else " (not bound)")
            if lora.trigger:
                label += f", trigger {lora.trigger!r}"
        is_fused = any(x is lora for x in planned.loras)
        used_by = None
        if plain:
            used_by, notes = [USED_BY_EVERY_RENDER], [PLAIN_LORA_NOTE]
        elif actor:  # fused only into the segments its actor is in
            from i_am_the_director_now.models.lora import person_lora

            name = bound.get(lora.id)
            person = person_lora(lora)
            used_by = [f"the segments {name} is in"] if name else ([] if person else [USED_BY_EVERY_RENDER])
            notes = [CAST_LORA_NOTE if name else CAST_LORA_UNBOUND_PERSON if person else CAST_LORA_UNBOUND]
            if (lora.id, lora.sha256) in fused_now:
                notes.append(CAST_LORA_FUSED_NOW)
        state = "in use"
        if actor and not name and person:
            state = "not used"  # W6: an actor's trained LoRA given to no actor is fused into no render
        move_to = None if report is None else report.move_to
        if move_to:
            notes.append(f"found in the old layout: move to {move_to}")
        picker = None
        components_loaded = None if fused is None else (lora.sha256 in fused if is_fused else None)
        if actor and fused is not None:  # fused into the worker's bundle right now
            components_loaded = True if (lora.id, lora.sha256) in fused_now else None
        switch = None
        if report is not None and source != "trained":
            switch = _switch(video_switch_key(planned, report.slot.rsplit("/", 1)[1]), True, True, picks, NEXT_SCENE)
        row = _component(f"lora:{lora.id}", label, path, source, state=state, loaded=components_loaded, notes=notes,
                         move_to=move_to, picker=picker,
                         role=PLAIN_ROLE if plain else ROLE_NAMES.get(lora.kind, lora.kind),
                         strength=float(lora.strength), switch=switch, used_by=used_by)  # fmt: skip
        # W23b: a plain video LoRA's strength is its own (Settings), whichever actor was given it before.
        row["strength_control"] = video_strength_control(picks, lora.id, {} if plain else actors,
                                                         getattr(lora, "file_strength", None))  # fmt: skip
        listed.append((lora.id, row))
    for s in planned.slots:
        if s.status == "selected" or not (s.slot == "lora" or s.slot.startswith(("lora/", "trained/"))):
            continue
        name = s.slot.split("/")[-1]
        default_on = s.reason != SWITCHED_OFF_DEFAULT
        off = s.status == "off" and not s.slot.startswith("trained/")
        switch = _switch(video_switch_key(planned, name), False, default_on, picks, NEXT_SCENE) if off else None
        # W39: a LoRA switched off keeps the id and label it has while on (rows never move or rename on a switch).
        lora_id = name.removesuffix(".safetensors")
        label = f"{PLAIN_LORA} {lora_id}" if off and getattr(s, "plain", False) else (
            f"Actor LoRA {lora_id}" if off and s.kind == "identity" else f"LoRA {name}")  # fmt: skip
        row = _component(f"lora:{lora_id}" if off else f"refused:{s.slot}", label,
                         getattr(s, "where", None) or _slot_path(ctx, s.slot),
                         "trained" if s.slot.startswith("trained/") else (getattr(s, "source", None) or "lora"),
                         state="refused" if s.status == "rejected" else s.status, notes=[s.reason or ""],
                         move_to=s.move_to, role=PLAIN_ROLE if getattr(s, "plain", False) else ROLE_NAMES.get(
                             s.kind or "", s.kind), switch=switch)  # fmt: skip
        if s.status == "off":  # W12: its strength can be set before it is switched on
            file = (s.manifest or {}).get("strength")
            row["strength_control"] = video_strength_control(picks, name.removesuffix(".safetensors"),
                                                             {} if getattr(s, "plain", False) else actors,
                                                             None if file is None else float(file))  # fmt: skip
        listed.append((name.removesuffix(".safetensors"), row))
    # W39: one fixed order, by name, whatever is on or off.
    return [row for _, row in sorted(listed, key=lambda item: (item[0].lower(), item[0]))]


def _slot_path(ctx: ModelsContext, slot: str) -> str:
    """A LoRA report's entry as a clone-relative path (``lora/<name>`` is the old ``overrides\\lora``)."""
    models = _models(ctx)
    parts = slot.split("/")
    if parts[0] == "trained":  # W4: the trained\ folder of the video model, never the old training\loras
        return layout.place(layout.OVERRIDE, layout.VIDEO, layout.TRAINING_BASE, layout.TRAINED, *parts[1:])
    if parts[0] != "lora":
        return slot
    if len(parts) >= 2 and parts[1] in layout.BASES:
        return layout.shown(layout.lora_root(models).joinpath(*parts[1:]), models)
    return layout.shown(Path(ctx.settings.models_overrides_dir).joinpath(*parts), models)


def director_group(ctx: ModelsContext, *, running: Any, planned: Any, fallback: str | None,
                   deferred: bool = False) -> dict[str, Any]:  # fmt: skip
    """The language models found, the one the director runs marked ``used_by`` the director (the user's
    report of 2026-11-25: "Language model and director model both list and seem to show the same model override"): one
    row per model. That row carries the director's picker and its refused-override and fallback notes; its two files
    (the model and the vision projector) are its parts, each with its source, path and loaded state. ``deferred`` (W59):
    ``running`` is selected but not loaded yet (a computer with little memory)."""
    from i_am_the_director_now.models.overrides import DIRECTOR_PARTS

    planned = planned or running
    files = {f.role: f for f in running.identity}
    plan_files = {f.role: f for f in planned.identity}
    report = _slot(planned, "director")
    components = language_models(ctx, planned)
    notes = list(report.notes) if report is not None else []
    if report is not None and report.status == "rejected":
        notes.append(f"the override is refused: {report.reason}; the shipped default is used")
    if fallback and planned is running:
        notes.append(fallback)
    picker = None if report is None else picker_of(report, _override_options(ctx, "director", report), "director")
    owner = next((c for c in components if c["used_by"]), None)
    if owner is None:  # no model found holds the files used (the shipped default)
        model_file = plan_files[DIRECTOR_PARTS["model.gguf"]]
        owner = _component("language-model", "Language model (the shipped default)",
                           layout.shown(Path(model_file.path).parent, _models(ctx)), "default",
                           used_by=[USED_BY_DIRECTOR])  # fmt: skip
        components.insert(0, owner)
    owner["notes"] = [*notes, *owner["notes"]]
    owner["picker"] = picker
    labels = {"model.gguf": LANGUAGE_PART_LABELS["model"]}
    for name, role in DIRECTOR_PARTS.items():
        f = plan_files[role]
        path, source = _file_entry(ctx, f)
        now = files.get(role)
        same = now is not None and now.path == f.path
        components.append(_component(name, labels.get(name, LANGUAGE_PART_LABELS["mmproj"]), path, source,
                                     loaded=None if deferred else same,
                                     loaded_path=None if deferred or same or now is None else _file_entry(ctx, now)[0],
                                     part_of=owner["id"]))  # fmt: skip
    pending = planned.bundle_id != running.bundle_id
    if deferred:
        note = ("The director is not loaded: it loads when something first needs it"
                + (", with the files chosen before; these are used from the next launch." if pending else "."))
    else:
        note = ("The director runs other model files than these; these are used from the next launch."
                if pending else "The director has these files loaded.")  # fmt: skip
    return {"id": "director", "title": "Language (the director, on the CPU)", "applies_to": NEXT_LAUNCH,
            "components": components,
            "bundle": {"planned": planned.bundle_id, "loaded": None if deferred else running.bundle_id, "scene": None,
                       "pending": pending, "note": note}}  # fmt: skip


def uses_chosen(found: Any, picks: Mapping[str, str], stills: bool) -> dict[str, Any]:
    """What each use's next job takes: its ``detect.Chosen`` (None: no model for it; the hold stills'
    only when this launch has the hold backend)."""
    from i_am_the_director_now.imagegen import detect, start_jobs, still

    picks = dict(picks)
    out: dict[str, Any] = {}
    for use in (detect.GENERATE, detect.FIT):
        out[use] = start_jobs.choose_for(found, use, picks)[0]
    out[detect.STILLS] = still.choose_for(found, picks)[0] if stills else None
    return out


IMAGE_USED_BY = {"generate": "Generate", "fit": "Fit", "stills": "keyframe edits"}  # W41: the use key stays


def image_uses(model: Any, per_use: Mapping[str, Any]) -> list[str]:
    """What uses this image model next: each use whose next job's model is in its folder."""
    from i_am_the_director_now.imagegen import detect

    return [IMAGE_USED_BY[use] for use in detect.USES
            if per_use.get(use) is not None and per_use[use].model.where == model.where]  # fmt: skip


def image_group(ctx: ModelsContext, found: Any, picks: Mapping[str, str], stills_model: Any = None) -> dict[str, Any]:
    from i_am_the_director_now.imagegen import detect

    per_use = uses_chosen(found, picks, stills_model is not None)
    # The image model the user's pick resolves to (the first found without one): the row with the image-model picker.
    chosen = found.choose(dict(picks), detect.FIT)
    components = []
    # One row per model; the keyframe edits' model (W41; the end-frame hold's before) is its own row only when it is
    # another model.
    stills_shared = stills_model is not None and chosen is not None and stills_model.where == chosen.model.where
    stills_notes = []
    if stills_model is not None:
        held = per_use.get(detect.STILLS)
        fused = [x.id for x in held.applied] if held is not None else []
        stills_notes = ["the first FLUX.2 [klein] model found", "LoRAs fused: " + (", ".join(fused) or "none")]
    if chosen is None:
        components.append(_component("image-model", "Image-edit model (starting images)", None, "none",
                                     state="not installed", notes=[found.note or "no usable image-edit model"]))  # fmt: skip
    else:
        ranked = found.ranked_models()
        model = chosen.model
        picker = _image_picker(picks_module.IMAGE_MODEL, [(m.id, m.where) for m in ranked], picks, model.id)
        notes = [n for n in chosen.notes if "image model" in n] + single_file_notes(model)
        label = "Image-edit model (starting images)"
        if stills_shared:
            label = "Image-edit model (starting images, keyframe edits)"
            notes += [f"keyframe edits: {n}" for n in stills_notes]
        components.append(_component("image-model", label, model.where, model.source,
                                     loaded=None, notes=notes, move_to=model.move_to, picker=picker,
                                     parts=image_parts(model, _models(ctx)),
                                     used_by=image_uses(model, per_use)))  # fmt: skip
    components += image_lora_components(found, per_use, picks)
    pictures = picture_lora_components(ctx, found, picks, per_use)  # W87; #75: each use's own model
    components += pictures
    if stills_model is not None and not stills_shared:
        components.append(_component("stills-model", "End pictures model (FLUX.2 [klein])", stills_model.where,
                                     stills_model.source, notes=stills_notes + single_file_notes(stills_model),
                                     move_to=stills_model.move_to,
                                     parts=image_parts(stills_model, _models(ctx)),
                                     used_by=image_uses(stills_model, per_use) or [IMAGE_USED_BY[detect.STILLS]]))  # fmt: skip
    for r in found.rejected:
        source = layout.SYSTEM if r.where.startswith(layout.shown(layout.system_root(_models(ctx)), _models(ctx))) \
            else layout.OVERRIDE  # fmt: skip
        components.append(_component(f"refused:{r.where or r.id}", f"Not used: {r.id}", r.where or r.id, source,
                                     state=r.state, notes=[r.reason]))  # fmt: skip
    return {"id": "image", "title": "Image (starting images, keyframe edits)",
            "applies_to": NEXT_IMAGE_JOB, "components": components, "bundle": None,
            "actor_pictures": {"title": PICTURES_TITLE, "note": PICTURES_NOTE if pictures else PICTURES_NONE}}  # fmt: skip


def lora_uses(found: Any, x: Any, per_use: Mapping[str, Any], picks: Mapping[str, str]) -> list[dict[str, Any]]:
    """An image LoRA's per-use switches: for each use whether it is on, its default and why, whether the
    switch was set (or the old single switch stands), whether the use's next job takes it and, when it is on but not
    taken, why."""
    from i_am_the_director_now.imagegen import detect

    rows = []
    for use in detect.USES:
        switched, how = found.switched(picks, x, use)
        default_on, why = detect.default_use(x, use)
        on = found.use_on(picks, x, use)
        chosen = per_use.get(use)
        in_use = chosen is not None and any((y.base, y.id) == (x.base, x.id) for y in chosen.applied)
        note = None
        if on and not in_use:
            if chosen is None:
                note = "on, but no model for this use is installed"
            elif (x.base, x.id) not in {(y.base, y.id) for y in found.loras_of(chosen.model)}:
                note = f"on, but {detect.USE_LABELS[use]} uses {chosen.model.id}"
            else:
                note = next((w for i, w in chosen.skipped if i == x.id), None)
        rows.append({"use": use, "label": detect.USE_LABELS[use], "key": detect.use_key(x, use),
                     "on": on, "default_on": default_on, "default_why": why, "set": how == "set",
                     "carried": how == "carried", "in_use": in_use, "note": note,
                     "applies_to": USE_APPLIES[use]})  # fmt: skip
    return rows


def image_lora_components(found: Any, per_use: Mapping[str, Any], picks: Mapping[str, str]) -> list[dict[str, Any]]:
    """Every image LoRA installed, by model (the Owner's scope addition of 2026-11-24; L6: inside its
    model, override or system): its role, strength and its switch per use (:func:`lora_uses`)."""
    from i_am_the_director_now.imagegen import detect, recipe

    out = []
    for x in sorted(found.loras, key=lambda x: (x.family, x.base.lower(), x.role, x.source != layout.OVERRIDE,
                                                x.id.lower(), x.id)):  # fmt: skip
        if x.role == detect.OUTPAINT:  # no switches (see outpaint_component)
            out.append(outpaint_component(x, per_use, picks))
            continue
        control = image_strength_control(picks, x, float(recipe.EXTRA_LORA_STRENGTH))
        strength = control["value"]
        uses = lora_uses(found, x, per_use, picks)
        in_use = any(u["in_use"] for u in uses)
        path = x.where + ("\\" + Path(x.path).name if "/" in x.id else "")
        label = f"{ROLE_NAMES.get(x.role, x.role).capitalize()} LoRA {x.id} of {x.base} ({detect.FAMILIES[x.family].label})"
        component = _component(detect.switch_key(x), label, path, x.source,
                               state="in use" if in_use else ("on" if any(u["on"] for u in uses) else "off"),
                               loaded=None, move_to=x.move_to, picker=None, role=ROLE_NAMES.get(x.role),
                               strength=strength)  # fmt: skip
        component["uses"] = uses
        component["strength_control"] = control
        out.append(component)
    return out


def image_strength_control(picks: Mapping[str, str], x: Any, role_strength: float) -> dict[str, Any]:
    """An image LoRA's control (W12): the app's value, else its ``image-model.toml`` strength, else its role's
    recipe strength (the default)."""
    key = picks_module.strength_key(x.base, x.id)
    file = None if x.strength is None else float(x.strength)
    return strength_control(key, app=picks_module.strength_value(picks.get(key)), file=file, default=role_strength,
                            applies=NEXT_IMAGE_JOB, note=STRENGTH_IMAGE_NOTE)  # fmt: skip


def outpaint_component(x: Any, per_use: Mapping[str, Any], picks: Mapping[str, str] | None = None) -> dict[str, Any]:
    """An outpaint LoRA (``detect.OUTPAINT``): shown without per-use switches, so that it cannot be turned
    on for another use or off for Fit by accident. Fit's outpaint applies it itself when its path is the green-border
    one (``start_jobs.FIT_GREEN``); it is never fused into Generate or a hold still."""
    from i_am_the_director_now.imagegen import detect, recipe, start_jobs

    fit = per_use.get(detect.FIT)
    in_use = fit is not None and fit.outpaint is not None and (fit.outpaint.base, fit.outpaint.id) == (x.base, x.id)
    if in_use:
        note = "Fit's outpaint applies it automatically (green borders); never used by Generate or keyframe edits"
    elif not start_jobs.FIT_GREEN:
        note = ("not used: Fit's outpaint stays on its earlier path (the green-border path did not pass its "
                "measurement); never used by Generate or keyframe edits")  # fmt: skip
    else:
        note = "not used now: Fit's outpaint uses another FLUX.2 [klein] model's outpaint LoRA"
    control = image_strength_control(picks or {}, x, float(recipe.OUTPAINT_LORA_STRENGTH))
    label = f"Outpaint LoRA {x.id} of {x.base} ({detect.FAMILIES[x.family].label})"
    component = _component(detect.switch_key(x), label, x.where + ("\\" + Path(x.path).name if "/" in x.id else ""),
                           x.source, state="in use" if in_use else "off", loaded=None, move_to=x.move_to,
                           role=ROLE_NAMES.get(x.role, x.role), strength=control["value"], notes=[note])  # fmt: skip
    component["uses"] = []
    component["strength_control"] = control
    return component


def _image_picker(key: str, options: list[tuple[str, str]], picks: Mapping[str, str], in_effect: str) -> dict | None:
    if len(options) < 2 and key not in picks:
        return None
    return {"key": key, "options": [{"name": n, "label": n, "path": w} for n, w in options],
            "selected": picks.get(key), "in_effect": in_effect, "default": options[0][0] if options else None,
            "applies_to": NEXT_IMAGE_JOB}  # fmt: skip


def helper_group(ctx: ModelsContext) -> dict[str, Any]:
    from i_am_the_director_now.models import birefnet, duration_head, face_detector

    models = _models(ctx)
    components = []
    head = duration_head.find_head(ctx.settings)
    components.append(_component("duration-head", "Duration head", layout.shown(duration_head.head_path(ctx.settings),
                                 models), "default", state="in use" if head.path else "not installed",
                                 notes=[] if head.path else [head.reason or ""]))  # fmt: skip
    cut = birefnet.find_model(ctx.settings)
    components.append(_component("birefnet", "Background removal (BiRefNet)",
                                 layout.shown(birefnet.model_path(ctx.settings), models), "default",
                                 state="in use" if cut.path else "not installed",
                                 notes=[] if cut.path else [cut.reason or ""]))  # fmt: skip
    face_dir = Path(getattr(ctx.settings, "face_detector_dir", models / "downloaded" / "face-detector"))
    try:
        path = face_detector.verified_model(face_dir)
        state, notes = "in use", []
    except face_detector.DetectorUnavailable as exc:
        path, state, notes = face_detector.model_path(face_dir), "not installed", [words_or_raise(exc)]
    components.append(_component("face-detector", "Face detector (YuNet)", layout.shown(path, models), "default",
                                 state=state, notes=notes))  # fmt: skip
    return {"id": "helpers", "title": "Helper models", "applies_to": None, "components": components, "bundle": None}


def moves_of(groups: list[dict[str, Any]]) -> list[dict[str, str]]:
    seen = []
    for group in groups:
        for c in group["components"]:
            if c.get("move_to") and c.get("path"):
                entry = {"from": c["path"], "to": c["move_to"]}
                if entry not in seen:
                    seen.append(entry)
    return seen
