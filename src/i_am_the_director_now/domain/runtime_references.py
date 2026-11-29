"""The scene's reference images: adding, replacing, ordering and binding them, and cast actors' photos."""

from __future__ import annotations

import dataclasses
import os
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import i_am_the_director_now.domain.references as refs
from i_am_the_director_now.cast import geometry as geo
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.runtime_support import writes_uploads
from i_am_the_director_now.domain.types import (
    ReferenceCrop,
    ReferenceImage,
    ReferencePerson,
    ReferencesChanged,
    SessionRecord,
)
from i_am_the_director_now.media.anchors import AnchorError

NO_DETECTOR = "no face detector is installed"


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

    @staticmethod
    def _files_of(image: ReferenceImage) -> tuple[str, ...]:
        """A reference's files: its picture and the crops of its pick (W27: a starting-image face's picture is the
        scene's starting image, never one of its own)."""
        picture = () if image.from_start else (image.path,)
        return (*picture, *(c.path for c in (image.person.crops() if image.person is not None else ())))

    # -- the person a picture is for ------------------------------------------

    def _crop(self, picture: ReferenceImage, box: geo.Box) -> ReferenceCrop:
        """A box of ``picture`` cut into a managed upload of its own (raises AnchorError)."""
        return self._cut(picture.path, box)

    def _cut(self, path: str, box: geo.Box) -> ReferenceCrop:
        """A box of the picture at ``path`` cut into a managed upload of its own (raises AnchorError)."""
        from i_am_the_director_now.media.anchors import cut_reference

        crop_id = f"upload_{uuid.uuid4().hex[:16]}"  # see UPLOAD_ID_RE: served and reclaimed like any upload
        done = cut_reference(Path(path), (box.x, box.y, box.w, box.h), self.media.uploads_root / f"{crop_id}.png")
        return ReferenceCrop(crop_id, os.path.realpath(done.path), done.sha256, done.width, done.height,
                             (box.x, box.y, box.w, box.h))  # fmt: skip

    def _found(self, picture: ReferenceImage) -> ReferencePerson | None:
        """The faces the Cast's face detector finds in ``picture`` (the Cast's own detection); None: this runtime has
        no cast, so nothing is looked for and the picture is used whole, as before."""
        from i_am_the_director_now.cast.library import detect_faces

        if self.cast is None:
            return None
        faces, detector_id, note = detect_faces(self._face_detector(), Path(picture.path), NO_DETECTOR)
        return ReferencePerson(tuple((round(f.x, 1), round(f.y, 1), round(f.w, 1), round(f.h, 1)) for f in faces),
                               detector_id, note)  # fmt: skip

    def _picked(self, picture: ReferenceImage, person: ReferencePerson, *, face: int | None = None,
                drawn: geo.Box | None = None, origin: str) -> ReferencePerson:  # fmt: skip
        """``person`` with the face ``face`` (or the box ``drawn``) chosen: the Cast's full-body box for that face, kept
        clear of the other faces (a drawn box: the Cast's rules for a drawn box), cut into the person crop, and the face
        it holds widened to the hair, cut into the face crop. Raises ReferenceRejected / AnchorError."""
        faces = [geo.Face(x, y, w, h, 0.0) for x, y, w, h in person.faces]
        try:
            box, _, _, subject = geo.choose_box(faces, picture.width, picture.height, framing=geo.BODY, face=face,
                                                drawn=drawn)  # fmt: skip
        except geo.BoxRejected as exc:
            raise refs.ReferenceRejected(str(exc)) from None
        made: list[ReferenceCrop] = []
        try:
            made.append(self._crop(picture, box))
            if subject is not None:
                made.append(self._crop(picture, geo.face_and_hair(subject, picture.width, picture.height)))
        except BaseException:
            self._drop_files(c.path for c in made)
            raise
        index = face if face is not None else (None if subject is None else faces.index(subject))
        return dataclasses.replace(person, face=index, origin=origin, person=made[0],
                                   head=made[1] if len(made) > 1 else None)  # fmt: skip

    def _with_found(self, picture: ReferenceImage) -> ReferenceImage:
        """``picture`` with the faces found in it, the only face chosen at once (a failed cut leaves it unchosen)."""
        found = self._found(picture)
        if found is not None and len(found.faces) == 1:
            try:
                found = self._picked(picture, found, face=0, origin=refs.ORIGIN_PROPOSED)
            except (AnchorError, refs.ReferenceRejected):
                pass
        return dataclasses.replace(picture, person=found)

    def _starting_faces(self, path: str, sha256: str, width: int, height: int) -> list[ReferenceImage]:
        """W27: the faces of a scene's starting image (``path``) as references of their own (``domain/references.py``
        "Faces of the starting image"): one Face only subject per face :func:`refs.starting_faces` keeps, left to right,
        its picture the starting image, its face chosen as the app proposes it and cut like a pick. No cast, no face
        detector or no face: none (the starting image stays reference 1). A face that cannot be cut is left out."""
        from i_am_the_director_now.cast.faces import SCORE_FLOOR
        from i_am_the_director_now.cast.library import detect_faces

        detector = None if self.cast is None else self._face_detector()
        if detector is None:
            return []  # never asks for the detector: the starting image is used whole, as before
        faces, detector_id, note = detect_faces(detector, Path(path), NO_DETECTOR)
        found = ReferencePerson(tuple((round(f.x, 1), round(f.y, 1), round(f.w, 1), round(f.h, 1)) for f in faces),
                                detector_id, note)  # fmt: skip
        made: list[ReferenceImage] = []
        try:
            for index in refs.starting_faces(faces, SCORE_FLOOR):
                picture = ReferenceImage(f"upload_{uuid.uuid4().hex[:16]}", refs.ROLE_SUBJECT, "", path, sha256, width,
                                         height, face_only=True, from_start=True)  # fmt: skip
                try:
                    person = self._picked(picture, found, face=index, origin=refs.ORIGIN_PROPOSED)
                except (AnchorError, refs.ReferenceRejected):
                    continue
                made.append(dataclasses.replace(picture, person=person))
        except BaseException:
            self._drop_files(p for r in made for p in self._files_of(r))
            raise
        return made

    def _actor_face(self, image: ReferenceImage, face: tuple[float, float, float, float] | None) -> ReferenceImage:
        """An actor's slot with the actor's face (as the Cast chose it, ``face`` in fractions of the crop, else the
        largest found) and its face crop, which Face only uses; the picture is the actor's crop already, so it gets no
        person crop."""
        if face is not None:
            fx, fy, fw, fh = face
            person = ReferencePerson(((fx * image.width, fy * image.height, fw * image.width, fh * image.height),))
            origin = refs.ORIGIN_CAST
        else:
            person = self._found(image)
            origin = refs.ORIGIN_PROPOSED
        if person is None or not person.faces:
            return dataclasses.replace(image, person=person)
        x, y, w, h = person.faces[0]
        try:
            head = self._crop(image, geo.face_and_hair(geo.Face(x, y, w, h, 0.0), image.width, image.height))
        except AnchorError:
            return dataclasses.replace(image, person=person)
        return dataclasses.replace(image, person=dataclasses.replace(person, face=0, origin=origin, head=head))

    def _actor_view_heads(self, image: ReferenceImage, material: Any) -> ReferenceImage:
        """W34: an actor's slot with its further head views: the face of each head-and-shoulders view other than the
        primary crop's (as the Cast found it), cut with its hair like the face crop: the face sheet's further panels
        under the reference adapter (``refs.face_heads``). A view with no known face, the full-body view and a slot
        with no face crop get none; a view that cannot be cut is left out."""
        from PIL import Image

        p = image.person
        if p is None or p.head is None:
            return image
        primary = os.path.realpath(material.primary)
        made: list[ReferenceCrop] = []
        try:
            for view, face in zip(material.views, getattr(material, "view_faces", ()), strict=False):
                if view.kind not in geo.ANGLES or face is None or os.path.realpath(view.path) == primary:
                    continue
                try:
                    with Image.open(view.path) as opened:
                        width, height = opened.size
                    fx, fy, fw, fh = face
                    box = geo.face_and_hair(geo.Face(fx * width, fy * height, fw * width, fh * height, 0.0), width, height)
                    made.append(self._cut(view.path, box))
                except (AnchorError, OSError):
                    continue
        except BaseException:
            self._drop_files(c.path for c in made)
            raise
        return dataclasses.replace(image, person=dataclasses.replace(p, view_heads=tuple(made))) if made else image

    def _carried_person(self, copy: ReferenceImage, old: ReferenceImage) -> ReferenceImage:
        """A carried picture (a new managed copy of an earlier scene's) with that picture's faces, pick and Face only
        switch: its crops cut again at the same boxes (the same pixels); an actor's further head views (W34) copied
        (cut whole from the earlier scene's; one that cannot be copied is left out)."""
        p = old.person
        if p is None:
            return dataclasses.replace(copy, face_only=old.face_only)
        made: list[ReferenceCrop] = []
        try:
            person = None if p.person is None else self._crop(copy, geo.Box(*p.person.box))
            made += [person] if person is not None else []
            head = None if p.head is None else self._crop(copy, geo.Box(*p.head.box))
        except AnchorError:
            self._drop_files(c.path for c in made)
            return dataclasses.replace(self._with_found(copy), face_only=old.face_only)
        views: list[ReferenceCrop] = []
        try:
            for c in p.view_heads:
                try:
                    views.append(self._cut(c.path, geo.Box(0, 0, c.width, c.height)))
                except AnchorError:
                    continue
        except BaseException:
            self._drop_files([*(c.path for c in made), *(c.path for c in views)] + ([head.path] if head else []))
            raise
        person_now = dataclasses.replace(p, person=person, head=head, view_heads=tuple(views))
        return dataclasses.replace(copy, person=person_now, face_only=old.face_only)

    def references(self) -> tuple[ReferenceImage, ...]:
        with self._lock:
            return self._coordinator.snapshot().references

    def _change_references(self, change: str, compute: Callable[[tuple[ReferenceImage, ...]], Any],
                           new: ReferenceImage | None = None,
                           files: Sequence[str] = ()) -> tuple[ReferenceImage, ...]:  # fmt: skip
        """Apply one reference operation to the current set (inside the single writer); returns the new set.

        Raises ``SubmissionRejected`` (a rule) or ``KeyError`` (no such reference); a new image (with its crops) or new
        ``files`` that were not taken are removed again.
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
            self._drop_files([*(self._files_of(new) if new is not None else ()), *files])
            raise

    @writes_uploads
    def add_reference(self, source: Path, label: str, role: str, *, position: int | None = None,
                      face_only: bool = False) -> ReferenceImage:  # fmt: skip
        """Add a reference image to the current scene (from its next revision on); ``face_only``: a subject added with
        its Face & hair switch on (one change, as if switched on after adding)."""
        self._check_open()
        try:
            refs.checked_label(label, blank=True), refs.checked_role(role), refs.checked_face_only(face_only, role)
        except refs.ReferenceRejected as exc:
            raise SubmissionRejected(str(exc)) from None
        if len(self.references()) >= refs.MAX_REFERENCES:
            raise SubmissionRejected(f"a scene has at most {refs.MAX_REFERENCES} references")
        new = self._normalized_reference(source, label, role)
        try:
            new = dataclasses.replace(self._with_found(new), face_only=face_only)  # its faces, the only one chosen
        except BaseException:
            self._drop_files(self._files_of(new))
            raise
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
        try:
            image = self._actor_face(image, getattr(material, "face", None))  # the actor's face, for Face only
            image = self._actor_view_heads(image, material)  # W34: its further head views, for Face & hair
        except BaseException:
            self._drop_files(self._files_of(image))
            raise
        loaded = {lora.id for lora in self.identity_loras}
        lora = material.lora_id if material.lora_id in loaded else None
        return dataclasses.replace(image, actor_id=material.actor_id, views=material.views, lora_id=lora)

    @writes_uploads
    def add_actor_reference(self, actor_id: str, *, position: int | None = None,
                            face_only: bool = False) -> ReferenceImage:  # fmt: skip
        """Fill a subject slot of the current scene from a cast actor (from its next revision on); ``face_only``: with
        its Face & hair switch on."""
        self._check_open()
        if not isinstance(face_only, bool):
            raise SubmissionRejected(refs.FACE_ONLY_ON_OFF)
        if len(self.references()) >= refs.MAX_REFERENCES:
            raise SubmissionRejected(f"a scene has at most {refs.MAX_REFERENCES} references")
        if any(r.actor_id == actor_id for r in self.references()):
            raise SubmissionRejected("this actor is already in the scene; an actor appears once")
        new = dataclasses.replace(self._actor_reference(actor_id), face_only=face_only)
        self._change_references("add", lambda current: refs.added(current, new, position), new)
        return new

    def plain_lora_ids(self) -> frozenset[str]:
        """W23b: the plain video LoRAs the selection loaded (no declared role: fused into every render, no actor's)."""
        from i_am_the_director_now.models.lora import plain_lora

        ctx = getattr(self, "models_context", None)
        bundle = None if ctx is None else ctx.bundles.get(ctx.plain)
        return frozenset(lora.id for lora in getattr(bundle, "loras", ()) if plain_lora(lora))

    def cast_view(self) -> dict[str, Any] | None:
        """The Cast screen's view, with the identity LoRAs an actor can be bound to; None: no cast."""
        if self.cast is None:
            return None
        loaded = [lora.id for lora in self.identity_loras]
        view = self.cast.view(loaded, plain=self.plain_lora_ids())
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
        if ctx is None or not lora_id or lora_id in self.plain_lora_ids():
            return None  # W23b: a plain video LoRA's strength is set in Settings, never by the actor given it
        bundle = ctx.bundles.get(ctx.plain)
        lora = next((x for x in getattr(bundle, "cast_loras", ()) if x.id == lora_id), None)
        return miu.video_strength_control(ctx.picks(), lora_id, {lora_id: actor_id}, getattr(lora, "file_strength", None))

    @writes_uploads
    def replace_reference(self, ref_id: str, source: Path) -> ReferenceImage:
        """Replace a reference's image (it keeps its slot, label and role)."""
        self._check_open()
        current = {r.ref_id: r for r in self.references()}
        if ref_id not in current:
            raise KeyError(ref_id)
        new = self._normalized_reference(source, current[ref_id].label, current[ref_id].role)
        try:
            new = self._with_found(new)  # the new picture's faces (a pick was the old picture's)
        except BaseException:
            self._drop_files(self._files_of(new))
            raise
        updated = self._change_references("replace", lambda now: refs.replaced(now, ref_id, new), new)
        return next(r for r in updated if r.ref_id == new.ref_id)

    @writes_uploads
    def pick_reference_person(self, ref_id: str, *, face: int | None = None,
                              box: dict[str, Any] | None = None) -> ReferenceImage:  # fmt: skip
        """Choose the person a subject's picture is for: a face found in it (``face``) or a box drawn on it (``box``,
        ``{x, y, w, h}`` in the picture's pixels), from the next segment. Raises KeyError / SubmissionRejected."""
        self._check_open()
        current = {r.ref_id: r for r in self.references()}
        if ref_id not in current:
            raise KeyError(ref_id)
        picture = current[ref_id]
        if (face is None) == (box is None):
            raise SubmissionRejected("click a face, or draw a box around the person")
        if picture.role != refs.ROLE_SUBJECT:
            raise SubmissionRejected(refs.NOT_A_SUBJECT)
        if picture.actor_id is not None:
            raise SubmissionRejected(refs.ACTOR_PICK)
        drawn = None
        if box is not None:
            try:
                drawn = geo.Box.from_json(box)
            except (KeyError, TypeError, ValueError):
                raise SubmissionRejected("a box is {x, y, w, h} in the picture's pixels") from None
        found = picture.person or ReferencePerson()
        try:
            person = self._picked(picture, found, face=face, drawn=drawn, origin=refs.ORIGIN_USER)
        except refs.ReferenceRejected as exc:
            raise SubmissionRejected(str(exc)) from None
        except AnchorError as exc:
            raise SubmissionRejected(f"this picture cannot be cut: {exc}") from None

        def compute(now: tuple[ReferenceImage, ...]) -> tuple[ReferenceImage, ...]:
            same = next((r for r in now if r.ref_id == ref_id), None)
            if same is not None and same.sha256 != picture.sha256:
                raise refs.ReferenceRejected("the picture changed meanwhile: pick the person again")
            return refs.with_person(now, ref_id, person)

        updated = self._change_references("person", compute, files=[c.path for c in person.crops()])
        return next(r for r in updated if r.ref_id == ref_id)

    def set_reference_face_only(self, ref_id: str, on: bool) -> ReferenceImage:
        """A subject's Face only switch (the page's "Face & hair"), from the next segment: the director describes only
        the face, hair, age and build, and identity hold uses the face crop. Raises KeyError / SubmissionRejected."""
        if not isinstance(on, bool):
            raise SubmissionRejected(refs.FACE_ONLY_ON_OFF)
        updated = self._change_references("face_only", lambda now: refs.with_face_only(now, ref_id, on))
        return next(r for r in updated if r.ref_id == ref_id)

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
