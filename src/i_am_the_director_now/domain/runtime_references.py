"""The scene's reference images: adding, replacing, ordering and binding them, and cast actors' photos."""

from __future__ import annotations

import dataclasses
import os
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.types import ReferenceImage, ReferencesChanged, SessionRecord


class ReferencesMixin:
    """Keeps the scene's reference images for :class:`~.runtime_core.SceneRuntime`."""

    # -- scene references ------------------------------------------------

    def _normalized_reference(self, source: Path, label: str, role: str) -> ReferenceImage:
        """A received reference image normalized into the managed uploads (raises AnchorError)."""
        ref_id = f"upload_{uuid.uuid4().hex[:16]}"  # see UPLOAD_ID_RE: served like the starting image
        done = self.media.normalize_reference(Path(source), self.media.uploads_root / f"{ref_id}.png")
        return ReferenceImage(ref_id, refs.checked_role(role), refs.checked_label(label, blank=True),
                              os.path.realpath(done.path), done.sha256, done.width, done.height)  # fmt: skip

    @staticmethod
    def _drop_files(paths: Any) -> None:
        for path in paths:
            Path(path).unlink(missing_ok=True)

    def references(self) -> tuple[ReferenceImage, ...]:
        with self._lock:
            return self._coordinator.snapshot().references

    def _change_references(self, change: str, compute: Callable[[tuple[ReferenceImage, ...]], Any],
                           new: ReferenceImage | None = None) -> tuple[ReferenceImage, ...]:  # fmt: skip
        """Apply one reference operation to the current set (inside the single writer); returns the new set.

        Raises ``SubmissionRejected`` (a rule) or ``KeyError`` (no such reference); a new image that was
        not taken is removed again.
        """
        try:
            with self._lock:
                self._check_open()
                current = self._coordinator.snapshot().references
                try:
                    updated = tuple(compute(current))
                except refs.ReferenceRejected as exc:
                    raise SubmissionRejected(str(exc)) from None
                self._deliver(ReferencesChanged(updated, change, self._clock()))
                return updated
        except BaseException:
            if new is not None:
                self._drop_files((new.path,))
            raise

    def add_reference(self, source: Path, label: str, role: str, *, position: int | None = None) -> ReferenceImage:
        """Add a reference image to the current scene (from its next revision on)."""
        self._check_open()
        try:
            refs.checked_label(label, blank=True), refs.checked_role(role)
        except refs.ReferenceRejected as exc:
            raise SubmissionRejected(str(exc)) from None
        if len(self.references()) >= refs.MAX_REFERENCES:
            raise SubmissionRejected(f"a scene has at most {refs.MAX_REFERENCES} references")
        new = self._normalized_reference(source, label, role)
        self._change_references("add", lambda current: refs.added(current, new, position), new)
        return new

    def _actor_reference(self, actor_id: str) -> ReferenceImage:
        """A subject slot filled from a cast actor: primary crop, name, views, loaded LoRA.

        Raises ``KeyError`` (no such actor) or ``SubmissionRejected`` (no cast, or no crop yet).
        """
        from i_am_the_director_now.cast.library import CastRejected

        if self.cast is None:
            raise SubmissionRejected("the cast is not available in this runtime")
        try:
            material = self.cast.scene_material(actor_id)
            refs.checked_label(material.name)
        except (CastRejected, refs.ReferenceRejected) as exc:
            raise SubmissionRejected(str(exc)) from None
        image = self._normalized_reference(material.primary, material.name, refs.ROLE_SUBJECT)
        loaded = {lora.id for lora in self.identity_loras}
        lora = material.lora_id if material.lora_id in loaded else None
        return dataclasses.replace(image, actor_id=material.actor_id, views=material.views, lora_id=lora)

    def add_actor_reference(self, actor_id: str, *, position: int | None = None) -> ReferenceImage:
        """Fill a subject slot of the current scene from a cast actor (from its next revision on)."""
        self._check_open()
        if len(self.references()) >= refs.MAX_REFERENCES:
            raise SubmissionRejected(f"a scene has at most {refs.MAX_REFERENCES} references")
        if any(r.actor_id == actor_id for r in self.references()):
            raise SubmissionRejected("this actor is already in the scene; an actor appears once")
        new = self._actor_reference(actor_id)
        self._change_references("add", lambda current: refs.added(current, new, position), new)
        return new

    def cast_view(self) -> dict[str, Any] | None:
        """The Cast screen's view, with the identity LoRAs an actor can be bound to; None: no cast."""
        if self.cast is None:
            return None
        loaded = [lora.id for lora in self.identity_loras]
        view = self.cast.view(loaded)
        view["loras"] = [{"id": lora.id, "trigger": refs.usable_trigger(lora.trigger)[0], "strength": lora.strength}
                         for lora in self.identity_loras]  # fmt: skip
        # The actor LoRA training (the running job, each actor's last job) and the render pause.
        view["training"] = None if self.training is None else {"available": True, **self.training.view()}
        result_view = getattr(self.training, "result_view", None)  # what each actor's LoRA learned
        for actor in view["actors"]:
            actor["training_result"] = None if result_view is None else result_view(actor["actor_id"], actor["lora_id"])
            actor["lora_strength"] = self._actor_strength_control(actor["actor_id"], actor["lora_id"])
        # Reference sheets (the running job, the image model, and each actor's views and card).
        library = getattr(self.cast, "sheets", None)
        if self.sheets is not None and library is not None:
            view["sheets"] = self.sheets.view()
            for actor in view["actors"]:
                actor["sheet"] = library.actor_view(actor["actor_id"])
        else:
            view["sheets"] = None
        view["renders_paused"] = self.renders_paused
        # The trained LoRAs on disk no actor is bound to (Restore actor), read from the storage each time.
        orphans = getattr(self.cast, "orphan_loras", None)
        view["orphan_loras"] = orphans() if orphans is not None else []
        return view

    def _actor_strength_control(self, actor_id: str, lora_id: str | None) -> dict[str, Any] | None:
        """W12: the strength control on an actor's card, kept by actor (None: the actor has no LoRA, or this runtime
        selects no models). Its file value is that of the LoRA the actor has now, when it is loaded."""
        from i_am_the_director_now.domain import models_in_use as miu

        ctx = getattr(self, "models_context", None)
        if ctx is None or not lora_id:
            return None
        bundle = ctx.bundles.get(ctx.plain)
        lora = next((x for x in getattr(bundle, "cast_loras", ()) if x.id == lora_id), None)
        return miu.video_strength_control(ctx.picks(), lora_id, {lora_id: actor_id}, getattr(lora, "file_strength", None))

    def replace_reference(self, ref_id: str, source: Path) -> ReferenceImage:
        """Replace a reference's image (it keeps its slot, label and role)."""
        self._check_open()
        current = {r.ref_id: r for r in self.references()}
        if ref_id not in current:
            raise KeyError(ref_id)
        new = self._normalized_reference(source, current[ref_id].label, current[ref_id].role)
        updated = self._change_references("replace", lambda now: refs.replaced(now, ref_id, new), new)
        return next(r for r in updated if r.ref_id == new.ref_id)

    def edit_reference(self, ref_id: str, *, label: str | None = None, role: str | None = None) -> ReferenceImage:
        updated = self._change_references("label", lambda now: refs.relabelled(now, ref_id, label, role))
        return next(r for r in updated if r.ref_id == ref_id)

    def remove_reference(self, ref_id: str) -> tuple[ReferenceImage, ...]:
        return self._change_references("remove", lambda now: refs.removed(now, ref_id))

    def reorder_references(self, order: Sequence[str]) -> tuple[ReferenceImage, ...]:
        return self._change_references("reorder", lambda now: refs.reordered(now, order))

    def bind_reference_lora(self, ref_id: str, lora_id: str | None) -> ReferenceImage:
        """Bind subject ``ref_id`` to a loaded identity LoRA (``None``: unbind), from the next revision.

        With the director on a binding puts the LoRA's trigger where the prompt names that subject; an
        actor's LoRA is fused into the renders whose cast includes that actor, and (L1b) a LoRA given to no actor into
        every render (a binding on a pre-R1 photo changes neither). Since R1 a new binding is refused on a reference
        photo (a LoRA comes with its cast actor); unbinding is always allowed.
        """
        loaded = [lora.id for lora in self.identity_loras]
        updated = self._change_references("lora", lambda now: refs.bound(now, ref_id, lora_id, loaded))
        return next(r for r in updated if r.ref_id == ref_id)

    def identity_lora_view(self) -> dict[str, Any]:
        """The loaded identity LoRAs a subject can be bound to, and what binding does (the panel's note)."""
        loras = []
        for lora in self.identity_loras:
            trigger, note = refs.usable_trigger(lora.trigger)
            loras.append({"id": lora.id, "trigger": trigger, "strength": lora.strength, "note": note})
        return {"loras": loras, "note": refs.LORA_EFFECT_NOTE}

    def _references_of(self, record: SessionRecord) -> tuple[ReferenceImage, ...]:
        """The reference set ``record`` was made with: kept with it, else none (the implicit starting
        image), else rebuilt from the scene's current images when every one it used is still there."""
        kept = self.store.reference_set(record.revision)
        if kept is not None:
            return kept
        used = record.references or {}
        if not used or used.get("source") != refs.SOURCE_USER:
            return ()
        current = {(r.ref_id, r.sha256): r for r in self._coordinator.snapshot().references}
        rebuilt = []
        for slot in used.get("slots") or ():
            found = current.get((slot.get("ref_id"), slot.get("sha256")))
            if found is None:
                raise SubmissionRejected("its reference images are no longer in the scene: type it again instead")
            rebuilt.append(found)
        return tuple(rebuilt)
