"""Settings › Models in use, and the Owner's model picks.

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
the scene's bundle switch (``SceneRuntime._apply_model_picks``); an image pick at the next reference sheet; the
director's (the language model) at the next launch.

Three sections, Video / Image / Language, each listing every model found (``models.containment``: the
overrides tree over the system tree, part by part) with its parts and each part's source and path; the video model's
LoRAs (system / override / trained) under it; the pickers (the video model, the language model) override first.

(the Owner's decisions of 2026-11-25): an image LoRA is switched per use (reference sheets, Generate, Fit,
hold stills; ``imagegen/detect.py`` USES), one compact row of switches per LoRA (``uses``); a use the LoRA's model cannot
serve is shown disabled with the reason. An image LoRA's old single switch stands for every use until the first per-use
switch, which writes it into each use that has no switch yet and removes it (:func:`set_pick`).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from i_am_the_director_now.models import layout
from i_am_the_director_now.models import picks as picks_module
from i_am_the_director_now.models.weight_formats import plain_words

NEXT_SCENE, NEXT_SHEET, NEXT_LAUNCH = "the next scene", "the next reference sheet", "the next launch"
# When an image LoRA's per-use switch applies.
USE_APPLIES = {"sheets": NEXT_SHEET, "generate": "the next starting image (Generate)",
               "fit": "the next starting image (Fit)", "stills": "the next held direction"}  # fmt: skip
ROLE_LABELS = {
    "transformer": "LTX transformer", "text_encoder": "Text encoder", "video_vae": "Video VAE",
    "audio_vae": "Audio VAE", "spatial_upscaler": "Spatial upscaler",
}  # fmt: skip
KIND_LABELS = {"reference-sheet": "Ingredients IC-LoRA", "reference-adapter": "MSR reference adapter",
               "identity": "Actor LoRA"}  # fmt: skip
ORDER_NOTE = (f"With no pick, the first found is used ({picks_module.ORDER_RULE}; image-edit models by the sheet "
              "recipe's family order first: Qwen-Image-Edit, then FLUX.2 [klein]; a fast-sampling LoRA by its step "
              "count, 8 then 4). A pick that disappears or is refused falls back to the first usable one found, then "
              "to the shipped default.")  # fmt: skip
# A group's ``attention`` lines are what in it needs the Owner's attention besides its rows' own (shown red;
# they mark its tab). A pending bundle switch is not one: it resolves itself at the next scene start (or launch). The
# Owner's video picks that could not be selected are: the files shown are not his picks, and stay so until a selection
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


class PickRejected(ValueError):
    """A pick names no picker or no current candidate; the message is user-facing."""


LTX_SWITCH = f"{picks_module.LORA_ON_PREFIX}{layout.LTX_BASE}:"  # an image LoRA's switch names its model (L6)
LTX_STRENGTH = picks_module.strength_key(layout.LTX_BASE, "")  # W12: an LTX LoRA's strength set in the app
NEXT_SEGMENT, NEXT_IMAGE_JOB = "the next segment", "the next image job"
# W12: what a strength control says (the Owner's decision of 2026-11-27: the strength is adjusted in the app).
STRENGTH_RELOAD_NOTE = ("Changing it reloads the video model at the next segment, so that segment starts later. "
                        "A render already running keeps its strength.")  # fmt: skip
STRENGTH_IMAGE_NOTE = "A change applies from the next image job; a job already running keeps its strength."
STRENGTH_FROM = {"app": "set here", "file": "from the LoRA's file", "default": "default"}
ROLE_NAMES = {"reference-sheet": "Ingredients", "reference-adapter": "MSR", "identity": "actor identity",
              "camera-angles": "camera-angle", "fast-sampling": "fast-sampling", "other": "other",
              "outpaint": "outpaint"}  # fmt: skip


def is_video_key(key: str) -> bool:
    from i_am_the_director_now.models.overrides import LTX_SLOTS

    return key in LTX_SLOTS or key == picks_module.VIDEO_MODEL or key.startswith((picks_module.LORA_KIND_PREFIX,
                                                                                    LTX_SWITCH, LTX_STRENGTH))  # fmt: skip


def is_image_key(key: str) -> bool:
    return key == picks_module.IMAGE_MODEL or key.startswith((picks_module.IMAGE_LORA_PREFIX,
                                                              picks_module.LORA_USE_PREFIX)) or (
        key.startswith(picks_module.LORA_ON_PREFIX) and not key.startswith(LTX_SWITCH)) or (
        key.startswith(picks_module.STRENGTH_PREFIX) and not key.startswith(LTX_STRENGTH))  # fmt: skip


def is_switch_key(key: str) -> bool:
    return key.startswith((picks_module.LORA_ON_PREFIX, picks_module.LORA_USE_PREFIX))


def is_director_key(key: str) -> bool:
    return key == "director"


def applies_to(key: str) -> str:
    if key.startswith(picks_module.LORA_USE_PREFIX):
        return USE_APPLIES.get(key.rsplit(":", 1)[1], NEXT_SHEET)
    return NEXT_SCENE if is_video_key(key) else NEXT_LAUNCH if is_director_key(key) else NEXT_SHEET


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
        from i_am_the_director_now.imagegen import detect, recipe

        found = image if image is not None else detect.installed(ctx.settings)
        if key == picks_module.IMAGE_MODEL:
            return [m.id for m in found.ranked_models(recipe.PREFERRED_FAMILIES)]
        _, family, role = key.split(":", 2)
        from i_am_the_director_now.imagegen.jobs import image_picks

        chosen = found.choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS, image_picks({picks_module.PREFERENCE_KEY:
                                                                                         ctx.picks()}))  # fmt: skip
        model = chosen.model if chosen is not None and chosen.model.family == family else None
        return [x.id for x in found.lora_candidates(family, role, recipe.FAST_STEPS if role == detect.FAST_SAMPLING
                                                    else (), model=model)]  # fmt: skip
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
    for s in getattr(bundle, "slots", ()):
        if s.slot.startswith("lora/") and s.kind is not None:
            keys.add(LTX_SWITCH + s.slot.rsplit("/", 1)[1])
    for x in detect.installed(ctx.settings).loras:
        if x.role == detect.OUTPAINT:  # applied by Fit's outpaint itself, never switched
            continue
        keys.update(detect.use_key(x, use) for use in detect.USES if detect.serves(x.family, use) is None)
    return keys


def carry_over(stored: dict[str, str], key: str, keys: set[str]) -> None:
    """Before the first per-use switch of an image LoRA (``key``), its old single switch
    ``lora-on:<model>:<name>`` is written into every use of it that has no switch yet (``keys``: the switches that
    exist) and removed, so nothing the Owner set is lost and the per-use switches win from then on; never into Fit (``detect.NOT_CARRIED``), which keeps its default (look-changing LoRAs off)."""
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
    if picks_module.is_strength_key(key):
        raise PickRejected("a LoRA strength is set with its strength control (PUT /api/settings/lora-strength)")
    keys: set[str] | None = None
    if choice is not None and is_switch_key(key):
        if choice not in (picks_module.ON, picks_module.OFF):
            raise PickRejected("a LoRA is switched on or off")
        keys = switch_keys(ctx)
        if key not in keys:
            if key.startswith(picks_module.LORA_ON_PREFIX) and not key.startswith(LTX_SWITCH):
                raise PickRejected("an image LoRA is switched per use: lora-use:<model>:<name>:<use> "
                                   "(sheets, generate, fit, stills)")  # fmt: skip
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
        for lora in (*getattr(bundle, "loras", ()), *getattr(bundle, "cast_loras", ()),
                     getattr(bundle, "reference_sheet", None), getattr(bundle, "reference_adapter", None)):  # fmt: skip
            if lora is not None:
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
        except ValueError as exc:
            raise PickRejected(str(exc)) from None
    actor_lora = None
    if key.startswith(picks_module.ACTOR_STRENGTH_PREFIX):
        actor = key[len(picks_module.ACTOR_STRENGTH_PREFIX):]
        actor_lora = next((lora_id for lora_id, a in actors_of(ctx).items() if a == actor), None)
        if actor_lora is None:
            raise PickRejected(f"the actor {actor!r} has no LoRA whose strength could be set")
        applies = NEXT_SEGMENT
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
        raise PickRejected("a strength key is lora-strength:<model>:<name> or actor-strength:<actor id>")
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
    of a second listing); ``used_by``: what uses this model (the director, scenes, reference sheets, ...)."""
    return {"id": id_, "label": label, "path": path, "source": source, "state": state, "loaded": loaded,
            "loaded_path": loaded_path, "notes": notes or [], "move_to": move_to, "picker": picker, "role": role,
            "strength": strength, "switch": switch, "parts": parts or [], "part_of": part_of,
            "used_by": used_by or []}  # fmt: skip


def image_parts(model: Any, models: Path) -> list[dict[str, str]]:
    """An image model's parts with their folders and sources (an override folder overlays the system
    copy part by part)."""
    return [{"name": name, "path": layout.shown(path, models), "source": source} for name, path, source in model.parts]


def is_ingredients(bundle: Any) -> bool:
    """The Ingredients bundle: the reference-sheet IC-LoRA fused (on the official transformer)."""
    sheet = getattr(bundle, "reference_sheet", None)
    return sheet is not None and any(lora is sheet for lora in getattr(bundle, "loras", ()))


LORA_PART = "lora:"  # a scene part kind for a LoRA: "lora:<its kind>", "lora:video" for a plain video LoRA


def part_label(kind: str) -> str:
    """The Settings > Models label of a scene part kind (:func:`scene_parts`): a video part's row label ("Text encoder"),
    a LoRA's ("Video LoRA", "Ingredients IC-LoRA", ...)."""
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
            continue  # downloaded with the app (the Ingredients IC-LoRA, the MSR adapter)
        parts.append((LORA_PART + (PLAIN_ROLE if plain_lora(lora) else lora.kind), lora.id))
    return getattr(bundle, "model", None) or layout.SYSTEM_VIDEO_MODEL, tuple(parts)


def _bundle_files(bundle: Any) -> dict[str, Any]:
    from i_am_the_director_now.models.overrides import LTX_SLOTS

    by_role = {f.role: f for f in getattr(bundle, "identity", ())}
    return {slot: by_role.get(role) for slot, role in LTX_SLOTS.items()}


def video_group(ctx: ModelsContext, *, planned: Any, loaded_id: str | None, scene_id: str | None,
                bound: Mapping[str, str] | None = None, cast_bundles: Any = None,
                identity_hold: tuple[bool, str | None] | None = None) -> dict[str, Any]:  # fmt: skip
    """The LTX components of ``planned`` (the bundle a scene started now renders on) against the worker's.

    ``cast_bundles`` (``lora_bindings.CastBundles``) tells a worker that serves a base bundle with a
    segment cast's identity LoRAs fused from one that serves another model. ``identity_hold`` (W4): ``(on, the
    mechanism it uses)``; the Ingredients IC-LoRA and the MSR adapter are in use only while identity hold is on and uses
    them (None: not known, they read as before)."""
    from i_am_the_director_now.models.overrides import ASSETS_NOTE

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
        elif report is not None and report.status == "disabled" and not (slot == "transformer" and is_ingredients(planned)):
            notes.append(f"{report.reason}: the shipped default is used")
        if slot == "transformer" and is_ingredients(planned):
            notes = [n for n in notes if "disabled" not in n]
            notes.append("a scene that uses Ingredients renders on the official LTX transformer")
        if getattr(f, "assets_from", None) is not None:
            notes.append(ASSETS_NOTE)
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
    components = [*models, *components, *optional_downloads(ctx, owner),
                  *_lora_components(ctx, planned, loaded, bound or {}, identity_hold)]
    return {"id": "video", "title": "Video", "applies_to": NEXT_SCENE, "components": components,
            "bundle": _bundle_line(planned.bundle_id, loaded_id, scene_id, cast_bundles)}  # fmt: skip


FAMILY_NAMES = {"ltx": "LTX"}
OPTIONAL_NOTE = ("optional: once downloaded, the transformer's picker offers it beside the shipped file; it is never "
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
                "starts (a scene never switches models midway).")  # fmt: skip
    return {"planned": planned, "loaded": loaded, "scene": scene,
            "pending": loaded is not None and loaded != planned and base != planned_base, "note": note,
            "cast_loras": list(cast)}  # fmt: skip


HOLD_MECHANISM_OF_KIND = {"reference-sheet": "ingredients", "reference-adapter": "msr"}  # domain.references MECHANISM_*
HOLD_OFF_NOTE = "not used: identity hold is off (Settings > Identity hold); it loads only while identity hold uses it"


def _hold_state(kind: str, is_fused: bool, identity_hold: tuple[bool, str | None] | None) -> tuple[str, list[str]]:
    """The state and notes of the Ingredients IC-LoRA or the MSR adapter (W4): in use while identity hold is on and uses
    it; otherwise not used, and why (it is fused only into the bundle of a scene with identity hold)."""
    if is_fused:
        return "in use", []
    if identity_hold is None:
        return "in use", ["loaded only into the bundle of a scene that uses it (identity hold)"]
    on, mechanism = identity_hold
    if not on:
        return "not used", [HOLD_OFF_NOTE]
    if mechanism != HOLD_MECHANISM_OF_KIND.get(kind):
        other = next((k for k, m in HOLD_MECHANISM_OF_KIND.items() if m == mechanism), None)
        return "not used", [f"not used: identity hold uses the {KIND_LABELS[other]}" if other is not None
                            else "not used: identity hold has no usable way to hold faces now"]  # fmt: skip
    return "in use", ["loaded into the bundle of each scene with identity hold on"]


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


def _lora_components(ctx: ModelsContext, planned: Any, loaded: Any, bound: Mapping[str, str],
                     identity_hold: tuple[bool, str | None] | None = None) -> list[dict[str, Any]]:  # fmt: skip
    from i_am_the_director_now.models.overrides import SWITCHED_OFF_DEFAULT, lora_pick_key

    picks = ctx.picks()
    actors = actors_of(ctx)
    fused = {lora.sha256 for lora in getattr(loaded, "loras", ())} if loaded is not None else None
    # An actor LoRA is fused now when the worker's bundle carries that very LoRA (two LoRA folders may
    # hold the same bytes: the id tells them apart).
    fused_now = {(lora.id, lora.sha256) for lora in getattr(loaded, "loras", ())} if loaded is not None else set()
    listed = []
    seen: set[str] = set()
    for lora in (*getattr(planned, "loras", ()), *getattr(planned, "cast_loras", ()),
                 getattr(planned, "reference_sheet", None), getattr(planned, "reference_adapter", None)):  # fmt: skip
        if lora is None or lora.sha256 + lora.id in seen:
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
        if lora.kind in HOLD_MECHANISM_OF_KIND:
            state, notes = _hold_state(lora.kind, is_fused, identity_hold)
        elif lora.kind != "identity":
            notes = [] if is_fused else ["loaded only into the bundle of a scene that uses it (identity hold)"]
        move_to = None if report is None else report.move_to
        if move_to:
            notes.append(f"found in the old layout: move to {move_to}")
        pick_report = _slot(planned, lora_pick_key(lora.kind)) if lora.kind != "identity" else None
        picker = None
        if pick_report is not None:
            options = [{"name": n, "label": n, "path": _lora_option_path(ctx, planned, n)} for n in pick_report.candidates]
            picker = picker_of(pick_report, options, pick_report.slot)
            notes += list(pick_report.notes)
        components_loaded = None if fused is None else (lora.sha256 in fused if is_fused else None)
        if actor and fused is not None:  # fused into the worker's bundle right now
            components_loaded = True if (lora.id, lora.sha256) in fused_now else None
        switch = None
        if report is not None and source != "trained":
            key = LTX_SWITCH + report.slot.rsplit("/", 1)[1]
            switch = _switch(key, True, True, picks, NEXT_SCENE)
        row = _component(f"lora:{lora.id}", label, path, source, state=state, loaded=components_loaded, notes=notes,
                         move_to=move_to, picker=picker,
                         role=PLAIN_ROLE if plain else ROLE_NAMES.get(lora.kind, lora.kind),
                         strength=float(lora.strength), switch=switch, used_by=used_by)  # fmt: skip
        # W23b: a plain video LoRA's strength is its own (Settings), whichever actor was given it before.
        row["strength_control"] = video_strength_control(picks, lora.id, {} if plain else actors,
                                                         getattr(lora, "file_strength", None))  # fmt: skip
        listed.append(row)
    for s in planned.slots:
        if s.status == "selected" or not (s.slot == "lora" or s.slot.startswith(("lora/", "trained/"))):
            continue
        if s.reason and "over the limit" in s.reason and s.kind in ("reference-sheet", "reference-adapter"):
            continue  # another candidate of a kind that loads once: offered by that LoRA's picker
        name = s.slot.split("/")[-1]
        default_on = s.reason != SWITCHED_OFF_DEFAULT
        switch = _switch(LTX_SWITCH + name, False, default_on, picks, NEXT_SCENE) if s.status == "off" else None
        row = _component(f"refused:{s.slot}", f"LoRA {name}", getattr(s, "where", None) or _slot_path(ctx, s.slot),
                         "trained" if s.slot.startswith("trained/") else (getattr(s, "source", None) or "lora"),
                         state="refused" if s.status == "rejected" else s.status, notes=[s.reason or ""],
                         move_to=s.move_to, role=PLAIN_ROLE if getattr(s, "plain", False) else ROLE_NAMES.get(
                             s.kind or "", s.kind), switch=switch)  # fmt: skip
        if s.status == "off":  # W12: its strength can be set before it is switched on
            file = (s.manifest or {}).get("strength")
            row["strength_control"] = video_strength_control(picks, name.removesuffix(".safetensors"),
                                                             {} if getattr(s, "plain", False) else actors,
                                                             None if file is None else float(file))  # fmt: skip
        listed.append(row)
    return listed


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


def _lora_option_path(ctx: ModelsContext, planned: Any, name: str) -> str:
    report = next((s for s in planned.slots if "/" in s.slot and s.slot.rsplit("/", 1)[1] == name), None)
    if report is None:
        return name
    # The folder the LoRA was found in (L7: <tree>\video\<model>\lora\<name>); the slot name alone maps
    # a lora/ltx-2.5/<name> report to U5's old top-level lora\ltx-2.5\ wherever the LoRA really is.
    return getattr(report, "where", None) or _slot_path(ctx, report.slot)


def director_group(ctx: ModelsContext, *, running: Any, planned: Any, fallback: str | None) -> dict[str, Any]:
    """The language models found, the one the director runs marked ``used_by`` the director (the Owner's
    report of 2026-11-25: "Language model and director model both list and seem to show the same model override"): one
    row per model. That row carries the director's picker and its refused-override and fallback notes; its two files
    (the model and the vision projector) are its parts, each with its source, path and loaded state."""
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
        components.append(_component(name, labels.get(name, LANGUAGE_PART_LABELS["mmproj"]), path, source, loaded=same,
                                     loaded_path=None if same or now is None else _file_entry(ctx, now)[0],
                                     part_of=owner["id"]))  # fmt: skip
    pending = planned.bundle_id != running.bundle_id
    return {"id": "director", "title": "Language (the director, on the CPU)", "applies_to": NEXT_LAUNCH,
            "components": components,
            "bundle": {"planned": planned.bundle_id, "loaded": running.bundle_id, "scene": None, "pending": pending,
                       "note": ("The director runs other model files than these; these are used from the next "
                                "launch.") if pending else "The director has these files loaded."}}  # fmt: skip


def uses_chosen(found: Any, picks: Mapping[str, str], stills: bool) -> dict[str, Any]:
    """What each use's next job takes: its ``detect.Chosen`` (None: no model for it; the hold stills'
    only when this launch has the hold backend)."""
    from i_am_the_director_now.imagegen import detect, recipe, start_jobs, still

    picks = dict(picks)
    out: dict[str, Any] = {detect.SHEETS: found.choose(recipe.PREFERRED_FAMILIES, recipe.FAST_STEPS, picks, detect.SHEETS)}
    for use in (detect.GENERATE, detect.FIT):
        out[use] = start_jobs.choose_for(found, use, picks)[0]
    out[detect.STILLS] = still.choose_for(found, picks)[0] if stills else None
    return out


IMAGE_USED_BY = {"sheets": "reference sheets", "generate": "Generate", "fit": "Fit", "stills": "hold stills"}


def image_uses(model: Any, per_use: Mapping[str, Any]) -> list[str]:
    """What uses this image model next: each use whose next job's model is in its folder."""
    from i_am_the_director_now.imagegen import detect

    return [IMAGE_USED_BY[use] for use in detect.USES
            if per_use.get(use) is not None and per_use[use].model.where == model.where]  # fmt: skip


def image_group(ctx: ModelsContext, found: Any, picks: Mapping[str, str], stills_model: Any = None) -> dict[str, Any]:
    from i_am_the_director_now.imagegen import detect, recipe

    per_use = uses_chosen(found, picks, stills_model is not None)
    chosen = per_use[detect.SHEETS]
    components = []
    # One row per model; the end-frame hold's model is its own row only when it is another model.
    stills_shared = stills_model is not None and chosen is not None and stills_model.where == chosen.model.where
    stills_notes = []
    if stills_model is not None:
        held = per_use.get(detect.STILLS)
        fused = [x.id for x in held.applied] if held is not None else []
        stills_notes = ["the first FLUX.2 [klein] model found", "LoRAs fused: " + (", ".join(fused) or "none")]
    if chosen is None:
        components.append(_component("image-model", "Image-edit model (reference sheets)", None, "none",
                                     state="not installed", notes=[found.note or "no usable image-edit model"]))  # fmt: skip
    else:
        ranked = found.ranked_models(recipe.PREFERRED_FAMILIES)
        model = chosen.model
        picker = _image_picker(picks_module.IMAGE_MODEL, [(m.id, m.where) for m in ranked], picks, model.id)
        notes = [n for n in chosen.notes if "image model" in n]
        label = "Image-edit model (reference sheets)"
        if stills_shared:
            label = "Image-edit model (reference sheets, end-frame hold)"
            notes += [f"end-frame hold: {n}" for n in stills_notes]
        components.append(_component("image-model", label, model.where, model.source,
                                     loaded=None, notes=notes, move_to=model.move_to, picker=picker,
                                     parts=image_parts(model, _models(ctx)),
                                     used_by=image_uses(model, per_use)))  # fmt: skip
        for role, item, label in ((detect.CAMERA_ANGLES, chosen.angle, "Camera-angle LoRA"),
                                  (detect.FAST_SAMPLING, chosen.fast, "Fast-sampling LoRA")):  # fmt: skip
            notes = [n for n in chosen.notes if f"{role} LoRA" in n]
            if item is None and notes:
                components.append(_component(detect.lora_pick_key(model.family, role), label, None, "none",
                                             state="none", notes=notes))  # fmt: skip
    components += image_lora_components(found, per_use, picks)
    if stills_model is not None and not stills_shared:
        components.append(_component("stills-model", "End-frame hold model (FLUX.2 [klein])", stills_model.where,
                                     stills_model.source, notes=stills_notes, move_to=stills_model.move_to,
                                     parts=image_parts(stills_model, _models(ctx)),
                                     used_by=image_uses(stills_model, per_use) or [IMAGE_USED_BY[detect.STILLS]]))  # fmt: skip
    for r in found.rejected:
        source = layout.SYSTEM if r.where.startswith(layout.shown(layout.system_root(_models(ctx)), _models(ctx))) \
            else layout.OVERRIDE  # fmt: skip
        components.append(_component(f"refused:{r.where or r.id}", f"Not used: {r.id}", r.where or r.id, source,
                                     state=r.state, notes=[r.reason]))  # fmt: skip
    return {"id": "image", "title": "Image (Cast reference sheets, starting images, end-frame hold)",
            "applies_to": NEXT_SHEET, "components": components, "bundle": None}  # fmt: skip


def lora_uses(found: Any, x: Any, per_use: Mapping[str, Any], picks: Mapping[str, str]) -> list[dict[str, Any]]:
    """An image LoRA's per-use switches: for each use whether it is on, its default and why, whether the
    switch was set (or the old single switch stands), whether the use's model can take it at all (else disabled with
    the reason), whether the use's next job takes it and, when it is on but not taken, why."""
    from i_am_the_director_now.imagegen import detect

    rows = []
    for use in detect.USES:
        cannot = detect.serves(x.family, use)
        switched, how = found.switched(picks, x, use)
        default_on, why = detect.default_use(x, use)
        on = found.use_on(picks, x, use)
        chosen = per_use.get(use)
        in_use = chosen is not None and any((y.base, y.id) == (x.base, x.id) for y in chosen.applied)
        note = None
        if cannot is None and on and not in_use:
            if chosen is None:
                note = "on, but no model for this use is installed"
            elif (x.base, x.id) not in {(y.base, y.id) for y in found.loras_of(chosen.model)}:
                note = f"on, but {detect.USE_LABELS[use]} uses {chosen.model.id}"
            else:
                note = next((w for i, w in chosen.skipped if i == x.id), None)
        rows.append({"use": use, "label": detect.USE_LABELS[use], "key": detect.use_key(x, use),
                     "on": on, "default_on": default_on and cannot is None, "default_why": why, "set": how == "set",
                     "carried": how == "carried", "available": cannot is None, "reason": cannot, "in_use": in_use,
                     "note": note, "applies_to": USE_APPLIES[use]})  # fmt: skip
    return rows


def image_lora_components(found: Any, per_use: Mapping[str, Any], picks: Mapping[str, str]) -> list[dict[str, Any]]:
    """Every image LoRA installed, by model (the Owner's scope addition of 2026-11-24; L6: inside its
    model, override or system): its role, strength, its switch per use (:func:`lora_uses`), and the
    role's picker on the one the next reference sheet uses."""
    from i_am_the_director_now.imagegen import detect, recipe

    chosen = per_use.get(detect.SHEETS)
    out = []
    for x in sorted(found.loras, key=lambda x: (x.family, x.base.lower(), x.role, x.source != layout.OVERRIDE,
                                                x.id.lower(), x.id)):  # fmt: skip
        if x.role == detect.OUTPAINT:  # no switches (see outpaint_component)
            out.append(outpaint_component(x, per_use, picks))
            continue
        if x.role == detect.CAMERA_ANGLES:
            role_strength = float(recipe.FAMILY_RECIPES[x.family].lora_strength or 0.0)
        elif x.role == detect.FAST_SAMPLING:
            role_strength = float(recipe.FAST_LORA_STRENGTH)
        else:
            role_strength = float(recipe.EXTRA_LORA_STRENGTH)
        control = image_strength_control(picks, x, role_strength)
        strength = control["value"]
        uses = lora_uses(found, x, per_use, picks)
        in_use = any(u["in_use"] for u in uses)
        picker = None
        if chosen is not None and x.role in (detect.CAMERA_ANGLES, detect.FAST_SAMPLING) and any(
                u["in_use"] for u in uses if u["use"] == detect.SHEETS):  # fmt: skip
            options = found.lora_candidates(x.family, x.role, recipe.FAST_STEPS if x.role == detect.FAST_SAMPLING else (),
                                            picks, chosen.model)  # fmt: skip
            picker = _image_picker(detect.lora_pick_key(x.family, x.role), [(o.id, o.where) for o in options], picks, x.id)
        path = x.where + ("\\" + Path(x.path).name if "/" in x.id else "")
        label = f"{ROLE_NAMES.get(x.role, x.role).capitalize()} LoRA {x.id} of {x.base} ({detect.FAMILIES[x.family].label})"
        if x.role == detect.FAST_SAMPLING and x.steps:
            label += f", {x.steps} steps"
        component = _component(detect.switch_key(x), label, path, x.source,
                               state="in use" if in_use else ("on" if any(u["on"] for u in uses) else "off"),
                               loaded=None, move_to=x.move_to, picker=picker, role=ROLE_NAMES.get(x.role),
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
    one (``start_jobs.FIT_GREEN``); it is never fused into a reference sheet, Generate or a hold still."""
    from i_am_the_director_now.imagegen import detect, recipe, start_jobs

    fit = per_use.get(detect.FIT)
    in_use = fit is not None and fit.outpaint is not None and (fit.outpaint.base, fit.outpaint.id) == (x.base, x.id)
    if in_use:
        note = "Fit's outpaint applies it automatically (green borders); never used by sheets, Generate or hold stills"
    elif not start_jobs.FIT_GREEN:
        note = ("not used: Fit's outpaint stays on its earlier path (the green-border path did not pass its "
                "measurement); never used by sheets, Generate or hold stills")  # fmt: skip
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
            "applies_to": NEXT_SHEET}  # fmt: skip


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
        path, state, notes = face_detector.model_path(face_dir), "not installed", [str(exc)]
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
