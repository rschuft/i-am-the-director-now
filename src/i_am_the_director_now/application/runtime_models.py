"""Which model renders: the scene's model, identity LoRAs and model picks."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import i_am_the_director_now.domain.lora_bindings as bindings
import i_am_the_director_now.domain.references as refs
import i_am_the_director_now.application.scene_model as scene_models
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.application.runtime_bundles import GpuSelection, picks_subset
from i_am_the_director_now.application.runtime_ports import or_cannot
from i_am_the_director_now.application.runtime_support import _startup_log
from i_am_the_director_now.domain.types import ActorLorasObserved, GpuBundleRequested, NotFound
from i_am_the_director_now.domain.user_error import words_or_raise

NO_SUCH_ACTOR = "no such actor in the cast"  # #28: as Generate says it (``POST /api/seed/start-image``)


class ModelsMixin:
    """Chooses the render bundles for :class:`~.runtime_core.SceneRuntime`."""

    # -- the scene's GPU bundle ----------------------------------------------------------------------

    def _restored_scene_model(self) -> scene_models.SceneModel | None:
        """The live scene's recorded bundle choice (None: no scene)."""
        live = self.store.live_epoch()  # none after the live scene was deleted
        row = None if live is None else self.store.session(live)
        return None if row is None else scene_models.SceneModel.from_json(row.model)

    def _next_scene_bundle(self, planned: GpuSelection | None) -> str:
        """The bundle a scene starting now renders on (and keeps): the one of the models planned for it
        (:meth:`_plan_model_picks`), else the plain bundle now adopted."""
        if planned is not None:
            return planned.bundle_id
        with self._lock:
            return self._plain_bundle or self.snapshot().gpu_bundle_id

    def _bundle_request(self, planned: GpuSelection | None, why: str) -> GpuBundleRequested | None:
        """What a new scene tells the coordinator of its models (None: nothing changes; call under the lock). Models
        selected again may load other identity LoRAs (a LoRA switched off or on) with the same base bundle: the
        coordinator gets them and their per-cast bundles with it."""
        bundle_id = self._next_scene_bundle(planned)
        if planned is not None:
            return GpuBundleRequested(bundle_id, why, self._clock(), tuple(planned.identity_loras),
                                      self._cast_bundles_with(planned, keep=True))  # fmt: skip
        return None if bundle_id == self.snapshot().gpu_bundle_id else GpuBundleRequested(bundle_id, why, self._clock())

    def _with_parts(self, model: scene_models.SceneModel,
                    planned: GpuSelection | None = None) -> scene_models.SceneModel:  # fmt: skip
        """``model`` with what its bundle is made of (W25: the video model and the user's files it includes), taken
        from the selection that made the bundle (``planned``: one not adopted yet); unchanged (not recorded) when this
        runtime knows no such selection."""
        from i_am_the_director_now.application.models_in_use import scene_parts

        bundle = self._known_bundle(model.bundle_id, planned)
        if bundle is None:
            return model
        video_model, overrides = scene_parts(bundle)
        return dataclasses.replace(model, video_model=video_model, overrides=overrides,
                                   files=scene_models.model_files(bundle))  # fmt: skip

    def _known_bundle(self, bundle_id: str | None, planned: GpuSelection | None = None) -> Any:
        """The selected bundle ``bundle_id`` (a base bundle or a per-cast one) this runtime knows: this launch's
        selections, and ``planned`` (one not adopted yet); None: unknown, or no selection is known."""
        ctx = self.models_context
        if ctx is None or not bundle_id:
            return None
        if planned is not None and bundle_id in planned.bundles:
            return planned.bundles[bundle_id]
        return ctx.bundles.get(bundle_id)

    def _model_files(self, bundle_id: str | None, planned: GpuSelection | None = None) -> str | None:
        """W85 (Q51): the model files of bundle ``bundle_id`` (``scene_model.model_files``; None: unknown)."""
        bundle = self._known_bundle(bundle_id, planned)
        return None if bundle is None else scene_models.model_files(bundle)

    def scene_model_view(self) -> dict[str, Any] | None:
        """The current scene's bundle choice as the page shows it (None: no scene)."""
        with self._lock:
            if not self.snapshot().epoch:
                return None
            return scene_models.view(self._scene_model)

    def _render_target(self, base: str | None = None, *, scene: bool = True) -> str:
        """The bundle the current scene's next render uses: ``base`` (default: the scene's base bundle)
        with the identity LoRAs of the current reference set's cast actors fused, and (L1b) every loaded one given to no
        actor. ``scene`` False: a new scene's opening whose cast is not known yet (only the LoRAs of no actor)."""
        actor_loras = self._actor_loras_now()
        with self._lock:
            snap = self.snapshot()
            images = refs.usable(snap.references) if snap.epoch and scene else ()
            loaded = [lora.id for lora in self.identity_loras]
            person = [lora.id for lora in self.identity_loras if lora.person]
            cast_bundles = self.cast_bundles
        fused = bindings.fused_lora_ids(images, loaded, actor_loras, person)
        return bindings.cast_bundle(cast_bundles, base or snap.gpu_bundle_id, fused)

    def _actor_rows(self) -> Any:
        """The cast's actor rows (``rows.actors``: a callable), or None: no cast, or a cast without rows."""
        return None if self.cast is None or self.cast.rows is None else self.cast.rows.actors

    def picture_cast(self) -> tuple[Any, ...]:
        """W87: the cast of the scene's reference set now (ADR 0018's rule), whose picture LoRAs a keyframe edit in the
        scene and the early image-model load fuse: each actor slot's actor, named by its label, with their picture LoRA
        (``actor_loras.CastMember``). None without a cast or an actor in the scene, or when the cast cannot be read."""
        from i_am_the_director_now.imagegen.actor_loras import members

        rows = self._actor_rows()
        if rows is None:
            return ()
        with self._lock:
            images = self.snapshot().references
        labels = {r.actor_id: r.label for r in images if getattr(r, "actor_id", None)}
        if not labels:
            return ()
        try:
            return tuple(members(rows(), labels, labels))
        except Exception as exc:  # noqa: BLE001 - the edit goes on without the actors' picture LoRAs
            _startup_log.warning("the actors' picture LoRAs could not be read: %s", exc)
            return ()

    def checked_seed_cast(self, actor_ids: Sequence[str] | None) -> tuple[str, ...] | None:
        """#28: the cast chosen in the seed panel that a picture for the next new scene is made with (actor ids, as
        sent; None: none sent), checked when it is asked for: an actor that is not in the cast is refused (NotFound).
        When the cast cannot be read the picture goes on (:meth:`seed_picture_cast` reads it again when it is made)."""
        if actor_ids is None:
            return None
        ids = tuple(str(a) for a in actor_ids)
        rows = self._actor_rows()
        if not ids or rows is None:
            if ids:
                raise NotFound(NO_SUCH_ACTOR)
            return ids
        try:
            known = {str(r["actor_id"]) for r in rows()}
        except Exception as exc:  # noqa: BLE001 - the picture goes on; its LoRAs are read again when it is made
            _startup_log.warning("the cast could not be read to check a picture's actors: %s", exc)
            return ids
        if any(a not in known for a in ids):
            raise NotFound(NO_SUCH_ACTOR)
        return ids

    def seed_picture_cast(self, actor_ids: Sequence[str]) -> tuple[Any, ...]:
        """#28: the seed panel's cast for a picture of the next new scene (its opening's edits, its storyboard's
        pictures, their early load), whose picture LoRAs it fuses: each actor named by their name, as Generate names
        them (``actor_loras.CastMember``), read when the picture is made; an actor gone since is left out. None without
        actors or a cast, or when the cast cannot be read."""
        from i_am_the_director_now.imagegen.actor_loras import members

        rows = self._actor_rows()
        if rows is None or not actor_ids:
            return ()
        try:
            return tuple(members(rows(), None, actor_ids))
        except Exception as exc:  # noqa: BLE001 - the picture goes on without the actors' picture LoRAs
            _startup_log.warning("the actors' picture LoRAs could not be read: %s", exc)
            return ()

    def _actor_loras_now(self) -> frozenset[tuple[str, str]]:
        """The cast's ``(actor_id, lora_id)`` pairs now (read from the cast, the last ones seen when
        it cannot be read; none without a cast)."""
        rows = self._actor_rows()
        if rows is None:
            return frozenset()
        try:
            return frozenset((a["actor_id"], a["lora_id"]) for a in rows() if a.get("lora_id"))
        except Exception as exc:  # noqa: BLE001 - keep the last observed set
            _startup_log.warning("the actors' LoRAs could not be read (the last ones seen apply): %s", exc)
            return self._actor_loras

    def _observe_actor_loras(self) -> None:
        """Tell the coordinator when the actors' LoRAs changed (call under the lock, like the prompt)."""
        if self.cast is None:
            return
        now = self._actor_loras_now()
        if now != self._actor_loras:
            self._actor_loras = now
            self._apply(ActorLorasObserved(now, self._clock()))

    def record_model_launch(self, director_bundle_id: str, gpu_bundle_id: str, report: Mapping[str, Any]) -> dict:
        """Persist this launch's model selection (S11) and keep it, with the last-known-good, for diagnostics.

        The last-known-good bundle set is the newest earlier launch whose services started.
        """
        with self._lock:
            previous = self.store.last_model_launch()
            launch_id = self.store.record_model_launch(director_bundle_id, gpu_bundle_id, report)
        lkg = None
        if previous is not None:
            lkg = {k: previous[k] for k in ("launch_id", "started_at", "director_bundle_id", "gpu_bundle_id")}
            lkg["director_changed"] = previous["director_bundle_id"] != director_bundle_id
            lkg["gpu_changed"] = previous["gpu_bundle_id"] != gpu_bundle_id
        self.models = {**report, "launch_id": launch_id, "last_known_good": lkg}
        return self.models

    def reload_models(self) -> dict[str, Any]:
        """Re-select the GPU models (a trained LoRA joined the trained-LoRA folder, a model was downloaded).

        The coordinator gets the new bundle id and identity LoRAs (``GpuBundleRequested``: applied while nothing
        renders), the GPU client the bundle and its variants. No worker is started (W18: the next video job
        starts it on the new selection). Returns ``{"loaded": identity LoRA ids}``.
        """
        self._check_open()
        with self._selecting:
            self._reload_models()
        return {"loaded": [lora.id for lora in self.identity_loras]}

    def _reload_models(self) -> None:
        if self._reselect is not None:
            selection = self._reselect()
            self._adopt_selection(selection, "after a LoRA trained")
            target = selection.bundle_id
            self._deliver(GpuBundleRequested(target, "models re-selected (trained LoRA)", self._clock(),
                                             tuple(self.identity_loras), self._cast_bundles_now()))  # fmt: skip
            if self.cast_bundles:
                bundle = self._render_target(target)  # with the current scene's cast LoRAs
                or_cannot(lambda: self.renderer.select(bundle), None)

    def _adopt_selection(self, selection: GpuSelection, why: str, *, keep: bool = False,
                         previous: dict[str, Any] | None = None) -> None:  # fmt: skip
        """Adopt re-selected GPU models: what the runtime holds of them (:meth:`_take_selection`) and the GPU client's
        bundle and variants (``keep``: the known variants stay known, plus ``previous`` ones). Either way the plain
        bundle is a variant with the selection's picks (:meth:`_variants_of`), also without identity LoRAs: a worker
        started on it selects with them, never with the launch's."""
        self._take_selection(selection, why, keep=keep)
        if keep:
            variants = {**(previous or {}), **self._variants_of(selection)}
            or_cannot(lambda: self.renderer.adopt(selection.bundle_id, variants, keep=True), None)
        else:
            or_cannot(lambda: self.renderer.adopt(selection.bundle_id, self._variants_of(selection)), None)

    def _take_selection(self, selection: GpuSelection, why: str, *, keep: bool) -> None:
        """The runtime holds ``selection`` as the models adopted: identity LoRAs, the per-cast bundles (``keep``: the
        known ones too), the plain bundle and the context. State only, no renderer call."""
        with self._lock:
            self.cast_bundles = self._cast_bundles_with(selection, keep=keep)
            self.identity_loras = tuple(selection.identity_loras)
            if self.models is not None and selection.report is not None:
                self.models = {**self.models, "gpu": selection.report.get("gpu"), "reloaded": why}
            self._plain_bundle = selection.bundle_id
            ctx = self.models_context
            if ctx is not None:
                ctx.remember(selection)
                ctx.plain, ctx.adopted_picks, ctx.planned = selection.bundle_id, dict(selection.picks), None

    def _cast_bundles_with(self, selection: GpuSelection, *, keep: bool) -> dict[str, dict[tuple[str, ...], str]] | None:
        """The per-cast bundles once ``selection`` is adopted (``keep``: the known ones stay known)."""
        cast = None if selection.options is None else selection.options.cast_bundles
        with self._lock:
            if cast is None and self.cast_bundles is None:
                return None
            known = (self.cast_bundles or {}) if keep else {}
            return {b: dict(m) for b, m in {**known, **(cast or {})}.items()}

    @staticmethod
    def _variants_of(selection: GpuSelection) -> dict[str, Any]:
        """The worker variants of ``selection``: the plain bundle is one too, with the picks its worker selects with."""
        from i_am_the_director_now.models import picks as model_picks

        options = selection.options
        if options is not None and options.variants:
            return dict(options.variants)
        return {selection.bundle_id: ((model_picks.PICKS_ENV, model_picks.to_env(selection.picks)),)}

    def _plan_model_picks(self) -> GpuSelection | None:
        """The models the next scene starts on when video-model picks were made since the last selection: selected
        again with them (each slot's chain: the pick, else the first usable candidate, else the default). Nothing is
        adopted yet (W66): the caller's accepted step does that (:meth:`_adopt_planned`), so whatever refuses it
        leaves the models as they are and the picks pending; the caller holds ``_selecting`` from here to that step.
        The GPU client only learns the bundles, so the opening's render can name them. A failed selection keeps the
        current models, logged and shown in Models in use. None: nothing to adopt."""
        ctx = self.models_context
        if ctx is None or ctx.reselect is None or not ctx.dirty:
            return None
        previous_plain, previous_picks = self._plain_bundle, dict(ctx.adopted_picks)
        try:
            selection = ctx.reselect()
        except Exception as exc:  # noqa: BLE001 - the scene starts on the current models
            ctx.planned = None
            _startup_log.warning("model picks not applied (the current models stay): %s", str(exc).splitlines()[0][:300])
            return None
        from i_am_the_director_now.models import picks as model_picks

        # A render of the scene still running on the previous plain bundle can switch back to it (its own picks).
        previous = {previous_plain: ((model_picks.PICKS_ENV, model_picks.to_env(previous_picks)),)} \
            if previous_plain and previous_plain != selection.bundle_id else {}  # fmt: skip
        variants = {**previous, **self._variants_of(selection)}
        or_cannot(lambda: self.renderer.learn(variants), None)
        return selection

    def _adopt_planned(self, planned: GpuSelection | None) -> None:
        """The step that carried ``planned`` was accepted: the runtime holds those models from now on too (state only,
        inside the step)."""
        if planned is not None:
            self._take_selection(planned, "model picks applied at a scene start", keep=True)
            _startup_log.info("model picks applied at a scene start: GPU bundle %s", planned.bundle_id)

    def _apply_strengths(self, why: str, *, force: bool = False) -> bool:
        """W12: a LoRA strength set in the app applies from the next segment. The GPU models are selected again with
        the adopted picks and every strength as set now (a pending pick stays pending until the next scene start), the
        new bundle and its variants are adopted (the old ones stay known, so a render still running on them finishes
        with its strength), and the coordinator renders the next segment on the new bundle (``GpuBundleRequested``:
        applied when no transaction is active; the GPU client switches the worker before that render). A failed
        selection keeps the current models (logged; the next scene start selects again). ``force`` (W23): select
        again with the same picks too (a deleted actor's trained LoRA left the trained folder). Returns whether it
        applied. One selection at a time (``_selecting``): a scene start that selects meanwhile is never undone by it,
        nor it by the start."""
        with self._selecting:
            return self._applied_strengths(why, force=force)

    def _applied_strengths(self, why: str, *, force: bool) -> bool:
        ctx = self.models_context
        if ctx is None or ctx.reselect is None:
            return False
        picks = ctx.strength_picks()
        if picks == ctx.adopted_picks and not force:
            return False
        previous_plain, previous_picks = self._plain_bundle, dict(ctx.adopted_picks)
        try:
            selection = ctx.reselect(picks)
        except Exception as exc:  # noqa: BLE001 - the current models stay; the next scene start selects again
            _startup_log.warning("LoRA strength not applied (the current models stay): %s", str(exc).splitlines()[0][:300])
            return False
        from i_am_the_director_now.models import picks as model_picks

        previous = {previous_plain: ((model_picks.PICKS_ENV, model_picks.to_env(previous_picks)),)} \
            if previous_plain and previous_plain != selection.bundle_id else {}  # fmt: skip
        self._adopt_selection(selection, why, keep=True, previous=previous)
        if ctx.dirty:  # the picks still waiting for the next scene start, planned again on the new strengths
            try:
                ctx.planned = ctx.reselect()
                ctx.remember(ctx.planned)
            except Exception:  # noqa: BLE001 - shown as not selected; the next scene start tries again
                ctx.planned = None
        target = selection.bundle_id
        self._deliver(GpuBundleRequested(target, why, self._clock(), tuple(self.identity_loras),
                                         self._cast_bundles_now()))  # fmt: skip
        _startup_log.info("LoRA strength applied from the next segment: GPU bundle %s (%s)", target, why)
        return True

    def cast_loras_changed(self, *, force: bool = False) -> bool:
        """W12: after a Cast change: an actor's LoRA strength follows the LoRA the actor has now (from the next
        segment), and the strength of an actor that no longer exists is forgotten. ``force`` (W23: a deleted actor's
        trained LoRA was deleted): the models are selected again even with the same picks, so the deleted LoRA is no
        longer loaded or offered. Returns whether it applied."""
        ctx = self.models_context
        rows = self._actor_rows()
        if ctx is None or rows is None:
            return False
        from i_am_the_director_now.models import picks as model_picks

        try:
            actors = {a["actor_id"] for a in rows()}
        except Exception:  # noqa: BLE001 - nothing is forgotten when the cast cannot be read
            actors = None
        if actors is not None:
            with ctx.lock:
                stored = ctx.picks()
                gone = [k for k in stored for prefix in (model_picks.ACTOR_STRENGTH_PREFIX,
                                                         model_picks.PICTURE_STRENGTH_PREFIX)  # W87: the picture one too
                        if k.startswith(prefix) and k[len(prefix):] not in actors]  # fmt: skip
                if gone:
                    ctx.save_picks({k: v for k, v in stored.items() if k not in gone})
        return self._apply_strengths("an actor's LoRA deleted" if force else "an actor's LoRA changed", force=force)

    def set_lora_strength(self, key: str, value: Any) -> dict[str, Any]:
        """W12: store (``value``) or remove (None: "Reset") a LoRA strength set in the app, checked against the range
        and rounded to 3 decimals (W12b: never clamped). A video LoRA's (or an actor's) applies from the next segment
        (:meth:`_apply_strengths`), an image LoRA's at the next image job (which reads the stored picks). Returns
        Settings > Models in use."""
        from i_am_the_director_now.application import models_in_use as miu

        self._check_open()
        ctx = self.models_context
        if ctx is None:
            raise SubmissionRejected("LoRA strengths are not available in this runtime")
        try:
            _, applies = miu.set_strength(ctx, key, value)
        except miu.PickRejected as exc:
            raise SubmissionRejected(words_or_raise(exc)) from None
        if applies == miu.NEXT_SEGMENT:
            self._apply_strengths(f"LoRA strength {key} " + ("reset" if value is None else "set"))
        return self.models_in_use()

    def _cast_bundles_now(self) -> dict[str, dict[tuple[str, ...], str]] | None:
        """A copy of the per-cast bundles the runtime knows, for the coordinator."""
        with self._lock:
            return None if self.cast_bundles is None else {b: dict(m) for b, m in self.cast_bundles.items()}

    # -- Settings > Models in use ---------------------------------------------------------------------

    def model_picks(self) -> dict[str, str]:
        ctx = self.models_context
        return {} if ctx is None else ctx.picks()

    def set_model_pick(self, key: str, choice: str | None) -> dict[str, Any]:
        """Store (or clear) one pick and say when it applies; a video pick is selected at once (its files checked and
        hashed, so the panel shows the planned files and any fallback), adopted at the next scene start."""
        from i_am_the_director_now.application import models_in_use as miu

        self._check_open()
        ctx = self.models_context
        if ctx is None:
            raise SubmissionRejected("model picks are not available in this runtime")
        try:
            miu.set_pick(ctx, key, choice)
        except miu.PickRejected as exc:
            raise SubmissionRejected(words_or_raise(exc)) from None
        if miu.is_video_key(key) and ctx.reselect is not None:
            if ctx.dirty:
                try:
                    planned = ctx.reselect()
                except Exception as exc:  # noqa: BLE001 - shown; the next scene start tries again
                    planned = None
                    _startup_log.warning("model picks: the planned selection failed: %s", str(exc).splitlines()[0][:300])
                ctx.planned = planned
                if planned is not None:
                    ctx.remember(planned)
            else:
                ctx.planned = None
        if miu.is_director_key(key):
            ctx.director_planned = None
        return self.models_in_use()

    def models_in_use(self) -> dict[str, Any] | None:
        """Settings > Models in use: every model component, where it is, its source, what is loaded vs planned, and
        every refusal or fallback (``application.models_in_use``)."""
        from i_am_the_director_now.application import models_in_use as miu

        ctx = self.models_context
        if ctx is None:
            return None
        loaded = or_cannot(self.renderer.serving, None)
        with self._lock:
            scene = self.snapshot().gpu_bundle_id
        planned_selection = ctx.planned if ctx.dirty else None
        planned_id = planned_selection.bundle_id if planned_selection is not None else self._plain_bundle
        # The planned files with the LoRAs given to no actor fused (every render carries them).
        mapping = ((None if planned_selection.options is None else planned_selection.options.cast_bundles)
                   if planned_selection is not None else self.cast_bundles) or {}  # fmt: skip
        loaded_ids = [lora.id for lora in (planned_selection.identity_loras if planned_selection is not None
                                           else self.identity_loras)]  # fmt: skip
        person = [lora.id for lora in (planned_selection.identity_loras if planned_selection is not None
                                       else self.identity_loras) if lora.person]  # fmt: skip
        unbound = bindings.fused_lora_ids((), loaded_ids, self._actor_loras_now(), person)
        planned_id = mapping.get(planned_id, {}).get(unbound, planned_id) if unbound else planned_id
        planned = ctx.bundles.get(planned_id) or ctx.bundles.get(ctx.plain)
        bound = {}
        rows = self._actor_rows()
        if rows is not None:
            try:
                bound = {a["lora_id"]: a["name"] for a in rows() if a["lora_id"]}
            except Exception:  # noqa: BLE001 - names are a convenience
                bound = {}
        groups = []
        if planned is not None:
            group = miu.video_group(ctx, planned=planned, loaded_id=loaded, scene_id=scene or None, bound=bound,
                                    cast_bundles=self.cast_bundles, memory=self.host_memory())  # fmt: skip
            if ctx.dirty and planned_selection is None:  # the user's picks are not in effect
                group["attention"] = [miu.PICKS_NOT_SELECTED]
            groups.append(group)
        picks = ctx.picks()
        director_plan = None
        if ctx.director is not None:
            if picks.get("director") != ctx.director.picks.get("director"):
                if ctx.director_planned is None:
                    try:
                        from i_am_the_director_now.models.resolver import select_bundle

                        ctx.director_planned = select_bundle(ctx.settings, "director", disabled=ctx.disabled,
                                                             picks=picks_subset(picks, "director"))  # fmt: skip
                    except Exception:  # noqa: BLE001 - the running one is shown
                        ctx.director_planned = None
                director_plan = ctx.director_planned
            groups.append(miu.director_group(ctx, running=ctx.director, planned=director_plan,
                                             fallback=ctx.director_fallback, deferred=self.director_deferred))  # fmt: skip
        from i_am_the_director_now.imagegen import detect

        found = detect.installed(ctx.settings)
        klein = found.models[0] if found.models and self.stills is not None else None  # the keyframe edits' first found
        groups.append(miu.image_group(ctx, found, miu.picks_module.subset(picks, miu.is_image_key), klein))
        groups.append(miu.helper_group(ctx))
        from i_am_the_director_now.models.overrides import unknown_entries

        unassigned = [r.to_json() for r in unknown_entries(ctx.settings.models_overrides_dir)]
        moves = miu.moves_of(groups)
        for item in (*found.models, *found.loras):  # every folder of the old layout, used or not
            entry = {"from": item.where, "to": item.move_to}
            if item.move_to and entry not in moves:
                moves.append(entry)
        return {"groups": groups, "moves": moves, "picks": picks, "order": miu.ORDER_NOTE,
                "unassigned": unassigned, "disabled": sorted(ctx.disabled)}  # fmt: skip

    def render_model_notes(self, bundle_id: str) -> dict[str, Any] | None:
        """What a render on ``bundle_id`` records about its model selection: the picks and every
        fallback note and "move to" flag (None: nothing to record)."""
        ctx = self.models_context
        bundle = None if ctx is None else ctx.bundles.get(bundle_id)
        if bundle is None:
            return None
        # W12: each fused LoRA with the strength this render used and where it came from (the bundle id changes with
        # it; ``picks`` holds the switches and the strengths set in the app).
        loras = [{"id": lora.id, "kind": lora.kind, "strength": float(lora.strength),
                  "strength_from": getattr(lora, "strength_from", None)} for lora in getattr(bundle, "loras", ())]  # fmt: skip
        return {"bundle_id": bundle_id, "picks": dict(bundle.picks), "notes": bundle.selection_notes(), "loras": loras}
