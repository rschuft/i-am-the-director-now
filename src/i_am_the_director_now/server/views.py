"""The JSON views the routes answer with: the scene, its queue, records, references, holds and scenes."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now import page_errors
import i_am_the_director_now.application.scene_model as scene_models
import i_am_the_director_now.domain.takes as takes
from i_am_the_director_now.domain.coordinator import MAX_WAITING_DIRECTIONS
from i_am_the_director_now.domain.types import (
    TERMINAL_PHASES,
    IdentityLora,
    ReferenceImage,
    SceneSnapshot,
    SessionRecord,
)
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.media.anchors import MAX_REFERENCE_SIDE, MAX_UPLOAD_BYTES, MAX_UPLOAD_PIXELS
from i_am_the_director_now.media.export import ExportClip, MissingClip
from i_am_the_director_now.server.media_library import ACTION_FILE, UPLOAD_FILE, MediaLibrary, media_url
from i_am_the_director_now.steering import scene_context as ctx_limits


# --- views -------------------------------------------------------------------------------


def queue_view(snap: SceneSnapshot) -> dict[str, Any]:
    """The direction queue as the page shows it near the direction bar: each waiting direction in order
    (its words, its place in line, how far it is), the failed direction holding the queue, and the last clear."""
    waiting: list[dict[str, Any]] = []
    for revision in (snap.pending_revision, *snap.queued_revisions):
        record = None if revision is None else snap.record(revision)
        if record is None or record.status in TERMINAL_PHASES:
            continue
        part = record.part if record.part and record.part.get("count", 1) > 1 else None
        waiting.append({
            "revision": record.revision,
            "place": len(waiting) + 1,
            "instruction": record.instruction,  # the user's words (a part: its beat)
            "status": str(record.status),
            "direct": record.direction_mode == "direct",
            "part": None if part is None else {k: part.get(k) for k in ("direction", "index", "count", "text")},
            "redo": None if record.redo is None else {k: record.redo.get(k) for k in ("mode", "slot", "position")},
        })  # fmt: skip
    held = None
    record = None if snap.held_revision is None else snap.record(snap.held_revision)
    if record is not None:
        held = {"revision": record.revision, "instruction": record.instruction,
                "interrupted": (record.error or "").startswith(page_errors.INTERRUPTED)}  # fmt: skip
    count = len({(w["part"] or {}).get("direction") or w["revision"] for w in waiting if w["redo"] is None})
    return {"max": MAX_WAITING_DIRECTIONS, "count": count, "full": count >= MAX_WAITING_DIRECTIONS,
            "waiting": waiting, "held": held, "cleared": snap.queue_cleared}  # fmt: skip


def failure_view(error: str | None) -> dict[str, Any]:
    """What the page says of a revision's ``error`` (``page_errors.stored_words``; None: nothing but that it failed), and
    whether its render ran out of the card's memory (the page says what may help)."""
    return {"error_text": page_errors.stored_words(error), "out_of_memory": page_errors.stored_out_of_memory(error)}


def _revision_view(record: SessionRecord, library: MediaLibrary, *, light: bool = False,
                   scene_model: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    """A session record for the page. ``light`` (history lists): no verified media view, only the
    bundle id and whether its segment can still be played (checked without hashing). ``scene_model``:
    the GPU bundle its scene was given when it started (``scene_model.view``)."""
    published = record.status == "published" and record.result.bundle_id is not None
    bundle = library.bundle_view(record.result.bundle_id) if published and not light else None
    extra: dict[str, Any] = {}
    if light:
        playable = published and record.kind != "literal_anchor"
        there = playable and library.segment_timing(record.result.bundle_id or "") is not None
        extra = {"bundle_id": record.result.bundle_id if published else None, "segment": there,
                 "segment_missing": playable and not there}  # fmt: skip
    return {**extra,
        "revision": record.revision,
        "epoch": record.epoch,
        "kind": str(record.kind),
        "status": str(record.status),
        "instruction": record.instruction,  # the user's words, verbatim (seed prompt for an opening)
        "resolved_prompt": record.resolved_prompt,
        "direction_mode": None if record.direction_mode is None else str(record.direction_mode),
        "direct": record.direction_mode == "direct",  # the director was off: rendered as typed
        "director_failure": page_errors.stored_words(record.director_failure),
        "error": record.error,
        **failure_view(record.error),
        "media": bundle,
        "timings_ms": record.timings_ms,
        "size": {"width": record.render_profile.width, "height": record.render_profile.height},
        "prompts": record.prompts,  # the fingerprint of every built-in prompt it used
        "references": record.references,  # its effective reference set; None: an earlier build's
        # W41: the end keyframe it was sent with and what its render did with it (a thumbnail url once rendered).
        "keyframe": keyframe_record_view(record),
        # The segment slot it belongs to, and how a redo made it (latest | body; no paths).
        "slot": record.slot_id,
        "redo": record.redo,
        # The GPU bundle this revision rendered with (name@hash), and its scene's bundle choice.
        "gpu_bundle_id": record.gpu_bundle_id,
        "scene_model": scene_model,
        # The direction part it is (None: not split) and its segment length (None: none yet / pre-D6).
        "part": part_view(record.part),
        # What the queue did with it (removed by you, cleared and why, held the queue); None: nothing.
        "queue": record.queue,
        "length": length_view(record),
        "frames": record.render_profile.frames if record.recipe and "length" in record.recipe else None,
    }


def last_error_text(error: str | None) -> str | None:
    """The same of the session's last error (``revision N stage: error``, or one without a revision)."""
    found = re.match(r"revision \d+ \w+: ", error or "")
    return page_errors.stored_words(error if found is None else error[found.end():])  # type: ignore[index]


def scene_models_of(rt: Any) -> dict[int, dict[str, Any] | None]:
    """Every scene's GPU bundle choice by epoch (None: an earlier build's scene)."""
    return {row.epoch: scene_models.view(scene_models.SceneModel.from_json(getattr(row, "model", None)))
            for row, _ in rt.scene_list()}  # fmt: skip


def scene_model_view(rt: Any) -> dict[str, Any] | None:
    """The current scene's GPU bundle choice; None without a scene."""
    return rt.scene_model_view()


def _with_takes(views: list[dict[str, Any]], active: Mapping[int, int]) -> list[dict[str, Any]]:
    """History entries marked with whether each published take is its segment's active take."""
    for view in views:
        if view.get("bundle_id"):
            view["active_take"] = view["revision"] == active.get(view["slot"], view["slot"])
    return views


def _reference_view(slot: int, ref: ReferenceImage, loras: dict[str, IdentityLora] | None = None) -> dict[str, Any]:
    view = _reference_fields(slot, ref, loras)
    if ref.actor_id is not None:  # filled from a cast actor (and its view kinds)
        view["actor_id"] = ref.actor_id
        view["views"] = [v.kind for v in ref.views]
    return view


def _reference_fields(slot: int, ref: ReferenceImage, loras: dict[str, IdentityLora] | None) -> dict[str, Any]:
    return {
        "ref_id": ref.ref_id, "slot": slot, "role": ref.role, "label": ref.label, "sha256": ref.sha256,
        "width": ref.width, "height": ref.height, "status": ref.status,
        "url": None if ref.status == refs.STATUS_MISSING else media_url(ref.ref_id, UPLOAD_FILE, ref.sha256),
        # The bound identity LoRA (bound with its trigger, or unavailable and why); None: unbound.
        "lora": None if ref.lora_id is None else refs.binding_record(ref.lora_id, loras or {}),
        # The person the picture is for (the faces found, the pick, the boxes) and the Face only switch.
        "person": refs.person_view(ref),
    }  # fmt: skip


def gpu_view(rt: Any) -> dict[str, Any] | None:
    """The GPU lane's early work as the page shows it."""
    return rt.gpu_view()


def keyframes_view(rt: Any) -> dict[str, Any] | None:
    """W41: what the end keyframe's menu can do now (each source, the preview's cost)."""
    return rt.keyframes_view()


def keyframe_record_view(record: SessionRecord) -> dict[str, Any] | None:
    """A revision's end keyframe as the history shows it: what its render did (``recipe["keyframe"]``), else what
    was sent (a waiting direction); None: none (every earlier build's revision)."""
    from i_am_the_director_now.application.runtime_keyframes import RECORD_KEY, record_view

    done = (record.recipe or {}).get(RECORD_KEY)
    if done:
        return record_view(done, record.job_id)
    return record_view(record.keyframe, None)


def split_view(rt: Any) -> dict[str, Any] | None:
    """The runtime's "Split directions into parts" setting."""
    return rt.split_view()


def segment_length_view(rt: Any) -> dict[str, Any] | None:
    """W38: the runtime's segment length settings (the longest segment, predicting)."""
    return rt.segment_length_view()


def part_view(part: dict[str, Any] | None) -> dict[str, Any] | None:
    """The direction part a revision is, with what the page may say of a failed split."""
    split = (part or {}).get("split")
    if not isinstance(split, dict) or not split.get("failure"):
        return part
    return {**part, "split": {**split, "failure": page_errors.stored_words(split["failure"])}}  # type: ignore[dict-item]


def length_view(record: SessionRecord) -> dict[str, Any] | None:
    """A revision's segment length (its ``recipe["length"]``: predicted, chosen, source, why it fell
    back, and since W38 the longest segment it was made under); None: no render yet, or a segment made before D6
    (12 s)."""
    length = (record.recipe or {}).get("length")
    if not isinstance(length, dict):
        return None
    keys = ("frames", "seconds", "source", "predicted_s", "reason", "head", "ms", "longest_s")
    view = {k: length.get(k) for k in keys if k in length}
    if view.get("reason"):  # with a head, the reason is that head's own error
        own = None if view.get("head") else view["reason"]
        view["reason"] = page_errors.stored_page_text(own, "the prediction failed")
    return view


def identity_loras(rt: Any) -> tuple[IdentityLora, ...]:
    """The runtime's loaded identity LoRAs."""
    return tuple(rt.identity_loras)


def references_view(snap: SceneSnapshot, library: MediaLibrary,
                    loras: tuple[IdentityLora, ...] = ()) -> dict[str, Any]:  # fmt: skip
    """The scene's reference images, the plain status line, the limits and the bindable LoRAs."""
    loaded = {lora.id: lora for lora in loras}
    items = [_reference_view(slot, ref, loaded) for slot, ref in enumerate(snap.references, 1)]
    usable = [r for r in snap.references if r.status == refs.STATUS_OK]
    scene = snap.epoch_status in ("initializing", "ready")
    return {
        "slots": items,
        # No usable references: the starting image is the implicit reference 1.
        "implicit": scene and not usable,
        "implicit_label": refs.IMPLICIT_LABEL,
        "editable": scene,
        "status": refs.USE_NOTE,
        "applies_to": "the next segment",
        # The identity LoRAs this launch loaded a subject can be bound to (each is fused only
        # into the segments its actor is in).
        "loras": [{"id": lora.id, "trigger": refs.usable_trigger(lora.trigger)[0], "strength": lora.strength,
                   "note": refs.usable_trigger(lora.trigger)[1]} for lora in loras],
        "lora_note": refs.LORA_EFFECT_NOTE,
        "limits": {"references": refs.MAX_REFERENCES, "subjects": refs.MAX_SUBJECTS,
                   "backgrounds": refs.MAX_BACKGROUNDS, "label_chars": refs.MAX_LABEL_CHARS,
                   "image_bytes": MAX_UPLOAD_BYTES, "image_pixels": MAX_UPLOAD_PIXELS,
                   "long_side": MAX_REFERENCE_SIDE},
    }  # fmt: skip


def _seed_prompt(snap: SceneSnapshot) -> str | None:
    for record in snap.records:
        if record.epoch == snap.epoch and record.kind == "seeded_opening":
            return record.instruction
    return None


def _planned(snap: SceneSnapshot) -> list[dict[str, Any]]:
    """This epoch's directions that are requested but not rendered yet (never asserted)."""
    return [
        {"revision": r.revision, "requested": r.instruction, "status": str(r.status)}
        for r in snap.records
        if r.epoch == snap.epoch and r.kind == "continuation" and r.status not in TERMINAL_PHASES
    ]


def scene_context_view(snap: SceneSnapshot) -> dict[str, Any]:
    """User-stated, planned, rendered and visually observed facts as distinct, labelled fields."""
    c = snap.context
    seed = _seed_prompt(snap)
    return {
        "epoch": snap.epoch,
        "mode": None if snap.mode is None else str(snap.mode),
        "context_revision": c.context_revision,
        "anchor_revision": c.anchor_revision,
        "summary": c.summary,
        "user_stated": {
            "label": "stated by the user; requested, not visually verified",
            "seed_prompt": seed,
            "constraints": list(c.user_constraints),
        },
        "planned": {
            "label": "requested by the user, not rendered yet; planned, not asserted",
            "items": _planned(snap),
        },
        "rendered": {
            "label": "requests that produced a committed render; not proof that the video shows them",
            "items": [
                {"revision": b.revision, "requested": b.requested, "outcome": b.outcome}
                for b in c.recent_beats
            ],
        },
        "visually_observed": {
            "label": "seen in a committed frame; probabilistic, with its confidence",
            "items": [{"fact": o.fact, "confidence": o.confidence} for o in c.observed]
            + [
                {"fact": b.observed, "confidence": "visual", "revision": b.revision}
                for b in c.recent_beats
                if b.observed
            ],
        },
    }


def director_context_view(snap: SceneSnapshot) -> dict[str, Any]:
    """The bounded context the director receives, with visible / user-specified / requested /
    uncertain facts in separate lists (no media bytes, no paths)."""
    c = snap.context
    seed = _seed_prompt(snap)
    requested = [{"revision": b.revision, "text": b.requested, "outcome": b.outcome} for b in c.recent_beats]
    if seed is not None and snap.head_revision is None:
        requested.insert(0, {"revision": None, "text": seed, "outcome": "seed prompt (opening not committed)"})
    return {
        "epoch": snap.epoch,
        "context_revision": c.context_revision,
        "anchor_revision": c.anchor_revision,
        "anchor_id": None if snap.head_anchor is None else snap.head_anchor.anchor_id,
        "prompt_revision": snap.director_prompt_sha256,
        "summary": c.summary,
        "visible": [o.fact for o in c.observed if o.confidence == "visual"],
        "uncertain": [{"fact": o.fact, "confidence": o.confidence} for o in c.observed if o.confidence != "visual"],
        "user_specified": list(c.user_constraints),
        "requested": requested,
        "director_input": c.render(),
        "limits": _context_limits(),
    }


def removed_segments(rt: Any, lib: MediaLibrary, snap: SceneSnapshot) -> int:
    """T9 (W83): how many segments of the current scene lost their video to the media cap (a scene continued after
    it was reclaimed in part); the player skips them, the page says how many."""
    if not snap.epoch:
        return 0
    active = rt.active_takes(snap.epoch)  # the take rows' columns only, never whole records (W46b, F8)
    playing = [row for row in rt.scene_takes(snap.epoch) if row.revision == active.get(row.slot_id, row.slot_id)]
    return sum(1 for row in playing if lib.segment_timing(row.bundle_id) is None)


def _segments(rt: Any, lib: MediaLibrary, snap: SceneSnapshot) -> list[dict[str, Any]]:
    """Every playable segment of the current scene, oldest first (the player's whole timeline)."""
    bundle_ids = rt.scene_bundle_ids()
    records = {r.result.bundle_id: r.revision for r in snap.records if r.result.bundle_id}
    views = (lib.segment_view(bundle_id, records.get(bundle_id)) for bundle_id in bundle_ids)
    return [view for view in views if view is not None]


# --- the timeline: every scene (another one is watched, or continued: W83), and the scene export ------------


def _segment_records(records: Sequence[SessionRecord], active: Mapping[int, int] | None = None) -> list[SessionRecord]:
    """The scene's segments: each slot's active take that carries a segment (an image-only opening has no
    video), in slot order."""
    return takes.active_segments(records, active or {})


def active_takes(rt: Any, epoch: int | None = None) -> dict[int, int]:
    """The runtime's active take per slot."""
    return rt.active_takes(epoch)


def scene_media(lib: MediaLibrary, records: Sequence[SessionRecord], active: Mapping[int, int] | None = None,
                ) -> tuple[list[dict[str, Any]], list[ExportClip], list[MissingClip]]:  # fmt: skip
    """One scene's playable segments (verified, as the player gets them), the same as export clips, and the
    published segments whose video is gone (reclaimed): the player skips those and the export reports them.
    Each segment is its slot's active take."""
    segments: list[dict[str, Any]] = []
    clips: list[ExportClip] = []
    missing: list[MissingClip] = []
    for record in _segment_records(records, active):
        bundle_id = record.result.bundle_id
        assert bundle_id is not None
        view = lib.segment_view(bundle_id, record.revision)
        resolved = None if view is None else lib.resolve(bundle_id, ACTION_FILE)
        if view is None or resolved is None:
            missing.append(MissingClip(bundle_id, record.revision))
            continue
        segments.append(view)
        try:
            size = resolved.path.stat().st_size
        except OSError:
            size = 0
        clips.append(ExportClip(bundle_id, record.revision, resolved.path, view["frames"], view["fps"], size))
    return segments, clips, missing


def _scene_title(row: Any, records: Sequence[SessionRecord]) -> str | None:
    """The scene's words: its seed prompt, else its first direction; ``None`` for an image alone."""
    if row.seed_prompt:
        return row.seed_prompt
    first = next((r.instruction for r in records if r.kind == "continuation" and r.instruction), None)
    return first


def scene_summary(lib: MediaLibrary, row: Any, started_at: str, records: Sequence[SessionRecord],
                  current_epoch: int, active: Mapping[int, int] | None = None,
                  refusal: str | None = None) -> dict[str, Any]:  # fmt: skip
    """One entry of the scene list (cheap: segment files are checked, not hashed). W83: ``refusal``, why another scene
    cannot be continued (None: it can)."""
    frames = fps = available = missing = 0
    for record in _segment_records(records, active):
        timing = lib.segment_timing(record.result.bundle_id or "")
        if timing is None:
            missing += 1
            continue
        available += 1
        frames += timing[0]
        fps = fps or timing[1]
    upload = row.upload
    preview = lib.upload_view(upload) if upload is not None and Path(upload.path).is_file() else None
    size = row.size or (576, 320)
    return {
        "epoch": row.epoch,
        "current": row.epoch == current_epoch,
        # W83: another scene can be continued (made the one being directed), unless this says why not.
        "continue": None if row.epoch == current_epoch else {"can": refusal is None, "why": refusal},
        "status": str(row.status),
        "mode": str(row.mode),
        "started_at": started_at,
        "title": _scene_title(row, records),
        "size": {"width": size[0], "height": size[1]},
        "segments": available,
        "missing": missing,
        "frames": frames,
        "fps": fps or recipe.FPS,
        "duration_s": frames / (fps or recipe.FPS),
        "directions": sum(1 for r in records if r.kind == "continuation" and r.slot is None),
        "redos": sum(1 for r in records if r.slot is not None),  # new takes of its segments
        "preview": preview,
        # The GPU bundle the scene was given when it started (None: an earlier build's scene).
        "model": scene_models.view(scene_models.SceneModel.from_json(getattr(row, "model", None))),
        # Where its starting image was cut and why (None: an earlier build's scene, centred).
        "framing": getattr(row, "framing", None),
        # How its first frame was made (fill | fit | generate; an earlier build's scene: fill).
        "start": start_summary(getattr(row, "framing", None)),
    }


def start_summary(framing: Mapping[str, Any] | None) -> dict[str, Any]:
    """The scene's start mode and, for Fit and Generate, the model, seed and prompt."""
    record = framing or {}
    mode = record.get("mode") if record.get("mode") in ("fit", "generate") else "fill"
    if mode == "fill":
        return {"mode": "fill"}
    out = {"mode": mode, "model": (record.get("model") or {}).get("id"), "seed": record.get("seed"),
           "prompt": record.get("prompt"), "text": record.get("text"), "box": record.get("box"),
           "exact": bool(record.get("exact"))}  # fmt: skip
    if mode == "fit":  # blurred or outpaint (a Fit before F2 with a model was an outpaint)
        out["fit_mode"] = record.get("fit_mode") or ("outpaint" if record.get("model") else None)
    return out


def _media_status(rt: Any) -> dict[str, Any] | None:
    return rt.media_status()


def _context_limits() -> dict[str, int]:
    return {
        "summary_chars": ctx_limits.MAX_SUMMARY_CHARS,
        "items": ctx_limits.MAX_ITEMS,
        "item_chars": ctx_limits.MAX_ITEM_CHARS,
        "recent_beats": ctx_limits.MAX_RECENT_BEATS,
    }


def context_health(snap: SceneSnapshot) -> dict[str, Any]:
    c = snap.context
    return {
        "context_revision": c.context_revision,
        "summary_chars": len(c.summary),
        "user_constraints": len(c.user_constraints),
        "observed": len(c.observed),
        "recent_beats": len(c.recent_beats),
        "limits": _context_limits(),
        "director_busy": snap.director_busy,
    }
