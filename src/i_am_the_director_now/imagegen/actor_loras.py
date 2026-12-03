"""The actors' picture LoRAs an image job fuses (W87; no torch).

An actor's picture LoRA is trained for FLUX.2 [klein] (``training/picture_driver.py``) and kept in the image model it
was trained for, ``overrides\\image\\<model>\\trained\\<id>\\<id>.safetensors`` (:attr:`Settings.trained_picture_lora_dir`).
The image overlay scan never reads that folder (``detect._seen``); an actor's binding (``actors.image_lora_id``,
migration 28) names the one folder read here, and of its file the header (and, for a job, its SHA-256: #74, cached by
path, size and time in the model files' hash cache, ``models/overrides.py`` ``HashCache``, as the video LoRAs' are;
Settings reads the header only): the tensors (a klein LoRA the app fuses,
``detect.detect_single``) and the export's metadata (``training/export.py`` ``picture_metadata_for``): ``iatdn.kind``
``identity``, ``iatdn.actor_id`` the actor's, ``iatdn.trigger``, and the trained transformer's size
(``iatdn.transformer_blocks``, ``iatdn.transformer_width``), which must be the image model's own
(``detect.transformer_dir_shape``): a LoRA trained for another size is skipped, with the reason.

**Who is fused** (the design's ruling): Generate the job's actors; a keyframe edit in a scene (end picture, beat
picture, Remake) the cast of the scene's reference set now (ADR 0018's rule for the video LoRAs); the early load the
same set as the edit; Fit none; #28: a picture for the next new scene (its opening's edits, its storyboard's pictures,
their early load) the actors chosen in the seed panel, sent with the request (``runtime_models.seed_picture_cast``).
Each LoRA at its actor's picture strength
(``models/picks.py`` ``actor-picture-strength:<actor id>``, default 1.0; 0 fuses nothing), in LoRA-id order, at most
:data:`MAX_ACTORS`, after the user's plain klein LoRAs (``recipe.job_loras``). ``IATDN_DISABLE_OVERRIDES`` with
``trained`` leaves them unread. Each LoRA's trigger is put in the finished prompt (:func:`with_triggers`,
``domain/lora_bindings.insert_triggers``): after each mention of the actor's name, else before the prompt.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from i_am_the_director_now.domain.lora_bindings import insert_triggers
from i_am_the_director_now.domain.references import is_lora_id, usable_trigger
from i_am_the_director_now.domain.user_error import words_or_raise
from i_am_the_director_now.imagegen import detect
from i_am_the_director_now.models import layout
from i_am_the_director_now.models import picks as picks_module
from i_am_the_director_now.models.formats import FormatError, read_safetensors_header, refusal
from i_am_the_director_now.models.overrides import TRAINED_SLOT, HashCache
from i_am_the_director_now.safe_paths import inside

_log = logging.getLogger(__name__)

IDENTITY = "identity"  # the role of an actor's picture LoRA (a job's ``loras`` entry)
MAX_ACTORS = 4  # as many as Generate sends (``start_jobs.MAX_ACTORS``)
DISABLED = "the actors' picture LoRAs are ignored (IATDN_DISABLE_OVERRIDES)"
STRENGTH_ZERO = "its actor's picture strength is 0, so it fuses nothing"
TOO_MANY = f"a picture takes at most {MAX_ACTORS} actors' picture LoRAs (the first {MAX_ACTORS} by LoRA id)"


@dataclass(frozen=True)
class CastMember:
    """An actor a picture is made with: their id, the name the prompt calls them, their picture LoRA (None: none)."""

    actor_id: str
    name: str
    lora_id: str | None


@dataclass(frozen=True)
class ActorLora:
    """An actor's picture LoRA as a job fuses it (``lora``: role :data:`IDENTITY`, at the actor's strength)."""

    actor_id: str
    name: str
    trigger: str | None
    lora: detect.ImageLora


def members(rows: Iterable[Mapping[str, Any]], names: Mapping[str, str] | None = None,
            only: Iterable[str] | None = None) -> list[CastMember]:  # fmt: skip
    """The cast members of the actor ``rows`` (the ``actors`` table's): ``only`` those actors when given, in its order;
    each named as ``names`` says (a scene's labels), else by the actor's name."""
    by_id = {str(r["actor_id"]): r for r in rows}
    ids = list(by_id) if only is None else [a for a in only if a in by_id]
    out = []
    for actor_id in ids:
        row = by_id[actor_id]
        name = (names or {}).get(actor_id) or str(row["name"])
        out.append(CastMember(actor_id, name, row.get("image_lora_id") or None))
    return out


def shape_of(model: detect.ImageModel) -> tuple[int, int]:
    """(blocks, width) of the image model's transformer (its folder's config; a single file's paired folder's)."""
    return detect.transformer_dir_shape(detect.part_path(model, "transformer"))


def _size(meta: Mapping[str, str]) -> tuple[int, int] | None:
    try:
        return int(meta["iatdn.transformer_blocks"]), int(meta["iatdn.transformer_width"])
    except (KeyError, ValueError):
        return None


def read(trained: Path, member: CastMember, model: detect.ImageModel, shape: tuple[int, int],
         sha256: Callable[[Path], str] | None = None) -> tuple[ActorLora | None, str | None]:  # fmt: skip
    """``member``'s picture LoRA for ``model`` (whose transformer is ``shape``), or (None, why it is not used).
    ``sha256``: the file's SHA-256 for a job's record (``HashCache.sha256``); None: the header only (its ``sha256``
    stays None)."""
    lora_id = str(member.lora_id)
    folder = inside(trained, lora_id) if is_lora_id(lora_id) else None
    if folder is None:
        return None, "its id cannot name a LoRA folder"
    file = folder / f"{lora_id}.safetensors"
    if not file.is_file():
        return None, "its file is not there any more"
    try:
        found = detect.detect_single(folder, file, {}, 1)
        meta = read_safetensors_header(file).metadata
    except (detect.ImageModelRejected, FormatError, OSError) as exc:
        return None, refusal(exc) if not isinstance(exc, detect.ImageModelRejected) else words_or_raise(exc)
    if not isinstance(found, detect.ImageLora):
        return None, "it is not a LoRA"
    if meta.get("iatdn.kind") != IDENTITY:
        return None, "it is not an actor's picture LoRA (its header names no identity kind)"
    if meta.get("iatdn.actor_id") != member.actor_id:
        return None, "it was trained for another actor"
    if found.family != model.family:
        return None, f"it is a LoRA for {detect.FAMILIES[found.family].label}, not for {model.id}"
    size = _size(meta)
    if size is None:
        return None, "its header does not say which transformer size it was trained for"
    if size != shape:
        return None, (f"it was trained for a transformer of {size[0]} blocks and width {size[1]}; {model.id} has "
                      f"{shape[0]} blocks and width {shape[1]}")  # fmt: skip
    trigger, _ = usable_trigger(meta.get("iatdn.trigger"))
    digest = found.sha256
    if sha256 is not None:
        try:
            digest = sha256(file)
        except OSError as exc:
            return None, refusal(exc)
    lora = replace(found, id=lora_id, role=IDENTITY, model=model.id, source=layout.OVERRIDE, where="", sha256=digest,
                   evidence=f"{found.evidence}; an actor's picture LoRA")  # fmt: skip
    return ActorLora(member.actor_id, member.name, trigger, lora), None


def hash_cache(settings: Any) -> HashCache:
    """The model files' hash cache (``.local\\cache\\model-hashes.json``, ``models.resolver.hash_cache_file``): the
    one the video LoRAs' SHA-256 are kept in, by path, size and time."""
    from i_am_the_director_now.models.resolver import hash_cache_file

    return HashCache(hash_cache_file(settings))


def choose(trained: Path | None, model: detect.ImageModel, cast: Sequence[Any], picks: Mapping[str, str] | None,
           disabled: Iterable[str] = (),
           hashes: HashCache | None = None) -> tuple[tuple[ActorLora, ...], tuple[tuple[str, str], ...]]:  # fmt: skip
    """The picture LoRAs a job on ``model`` fuses for ``cast`` (members with ``actor_id``, ``name``, ``lora_id``), each
    at its actor's strength, in LoRA-id order, at most :data:`MAX_ACTORS`; and ``(LoRA id, why)`` of each bound one not
    used. Nothing is read for a cast without a picture LoRA. ``hashes`` (a :func:`hash_cache`): each used LoRA's
    SHA-256 from it (a job's record); None: none (Settings)."""
    bound: dict[str, Any] = {}
    for m in cast:
        if m.lora_id and m.lora_id not in bound:
            bound[m.lora_id] = m
    if not bound:
        return (), ()
    ordered = [bound[k] for k in sorted(bound)]
    if TRAINED_SLOT in set(disabled) or trained is None:
        return (), tuple((m.lora_id, DISABLED) for m in ordered)
    applied: list[ActorLora] = []
    skipped: list[tuple[str, str]] = []
    shape: tuple[int, int] | None = None
    for m in ordered:
        member = CastMember(str(m.actor_id), str(m.name), str(m.lora_id))
        strength = picks_module.picture_strength(picks, member.actor_id)
        if strength == 0:
            skipped.append((member.lora_id or "", STRENGTH_ZERO))
            continue
        if shape is None:
            try:
                shape = shape_of(model)
            except detect.ImageModelRejected as exc:
                return (), tuple((x.lora_id, words_or_raise(exc)) for x in ordered)
        found, why = read(Path(trained), member, model, shape, None if hashes is None else hashes.sha256)
        if found is None:
            skipped.append((member.lora_id or "", str(why)))
            continue
        if len(applied) >= MAX_ACTORS:
            skipped.append((member.lora_id or "", TOO_MANY))
            continue
        applied.append(replace(found, lora=replace(found.lora, strength=strength)))
    return tuple(applied), tuple(skipped)


def with_cast(chosen: detect.Chosen, trained: Path | None, cast: Sequence[Any], picks: Mapping[str, str] | None,
              disabled: Iterable[str] = (), hashes: HashCache | None = None) -> detect.Chosen:  # fmt: skip
    """``chosen`` with the cast's picture LoRAs (:func:`choose`, each with its SHA-256 from ``hashes`` when given, the
    cache saved after); those not used are added to its ``skipped``."""
    applied, skipped = choose(trained, chosen.model, cast, picks, disabled, hashes)
    if hashes is not None:
        try:
            hashes.save()
        except OSError as exc:  # only the cache: the next job hashes the file again
            _log.warning("the model files' hash cache was not saved: %s", exc)
    if not applied and not skipped:
        return chosen
    return replace(chosen, cast=applied, skipped=(*chosen.skipped, *skipped))


def trigger_slots(cast: Sequence[ActorLora]) -> list[dict[str, Any]]:
    """What :func:`insert_triggers` puts in the prompt: each fused LoRA's trigger, where its actor's name is."""
    return [{"ref_id": x.actor_id, "label": x.name, "lora": x.lora.id, "trigger": x.trigger} for x in cast if x.trigger]


def with_triggers(prompt: str, cast: Sequence[ActorLora]) -> tuple[str, dict[str, Any] | None]:
    """The finished image prompt with the fused LoRAs' triggers (``insert_triggers``), and its record (None: no
    trigger, the prompt as it was)."""
    slots = trigger_slots(cast)
    if not slots:
        return prompt, None
    return insert_triggers(prompt, slots)
