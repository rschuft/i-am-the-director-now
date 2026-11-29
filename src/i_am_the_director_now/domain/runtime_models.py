"""Which model renders: the identity-hold mechanisms, the scene's model, identity LoRAs and model picks."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import i_am_the_director_now.domain.lora_bindings as bindings
import i_am_the_director_now.domain.references as refs
import i_am_the_director_now.domain.scene_model as scene_models
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.runtime_bundles import GpuSelection, picks_subset
from i_am_the_director_now.domain.runtime_support import _log, _sha256_file, _startup_log, _with_verified_views
from i_am_the_director_now.domain.types import ActorLorasObserved, GpuBundleRequested
from i_am_the_director_now.inference import recipe
from i_am_the_director_now.inference.protocol import ReferenceAdapterRef, ReferenceInput, ReferenceSheetRef
from i_am_the_director_now.media import reference_sheet as sheets
from i_am_the_director_now.models.reference_sheet import UNAVAILABLE_NO_SHEET_LORA


class ModelsMixin:
    """Chooses the render bundles for :class:`~.runtime_core.SceneRuntime`."""

    # -- identity hold --------------------------------------------------------

    def _mechanisms(self) -> list[str]:
        """The usable identity-hold mechanisms, in preference order (Ingredients first only when its
        measurement made it the preferred one, ``recipe.INGREDIENTS_PREFERRED``)."""
        found = []
        if self.reference_sheet is not None:
            found.append(refs.MECHANISM_INGREDIENTS)
        if self.reference_adapter is not None:
            found.append(refs.MECHANISM_MSR)
        if not recipe.INGREDIENTS_PREFERRED:  # its measurement decides which one is used when the Owner never chose
            found.sort(key=lambda m: m != refs.MECHANISM_MSR)
        return found

    def _mechanism(self) -> str | None:
        """The mechanism identity hold uses: the Owner's choice when it is usable, else the preferred usable one."""
        usable = self._mechanisms()
        with self._lock:
            chosen = self._hold_mechanism
        if chosen in usable:
            return chosen
        return usable[0] if usable else None

    @staticmethod
    def _experimental(mechanism: str | None) -> bool:
        return mechanism == refs.MECHANISM_INGREDIENTS and bool(recipe.INGREDIENTS_EXPERIMENTAL)

    def _mechanism_note(self, mechanism: str | None) -> str:
        if mechanism == refs.MECHANISM_INGREDIENTS:
            return self.reference_sheet_note
        if mechanism == refs.MECHANISM_MSR:
            return self.reference_adapter_note
        # None usable: the reason of the one that was installed but refused, else the MSR text (I5's wording).
        installed_but_refused = self.reference_sheet_note != UNAVAILABLE_NO_SHEET_LORA
        return self.reference_sheet_note if installed_but_refused else self.reference_adapter_note

    def _hold_bundle(self, enabled: bool) -> str:
        """The GPU bundle for identity hold ``enabled`` with the current mechanism (``hold_bundles`` set)."""
        assert self.hold_bundles is not None
        mechanism = self._mechanism() if enabled else None
        return self.hold_bundles.get(mechanism, self.hold_bundles[False]) if mechanism else self.hold_bundles[False]

    # -- the scene's GPU bundle ----------------------------------------------------------------------

    def _default_bundle(self, enabled: bool) -> str:
        """The bundle a scene WITHOUT Ingredients renders on: the plain launch bundle, or MSR's identity-hold bundle
        (exactly the pre-I8 choice; Ingredients never starts inside a scene, so its preference maps to the plain)."""
        assert self.hold_bundles is not None
        bundle = self._hold_bundle(enabled)
        if bundle == self.hold_bundles.get(refs.MECHANISM_INGREDIENTS):
            return self.hold_bundles[False]
        return bundle

    def _scene_target(self) -> str:
        """The bundle the current scene renders on now (``hold_bundles`` set): an Ingredients scene's official bundle,
        else the default bundle for the identity-hold preference."""
        assert self.hold_bundles is not None
        model = self._scene_model
        official = self.hold_bundles.get(refs.MECHANISM_INGREDIENTS)
        if model is not None and model.ingredients and official is not None:
            return official
        return self._default_bundle(self._identity_hold)

    def _restored_scene_model(self) -> scene_models.SceneModel | None:
        """The live scene's recorded bundle choice (None: no scene, or a scene of an earlier build)."""
        live = self.store.live_epoch()  # none after the live scene was deleted
        row = None if live is None else self.store.session(live)
        return None if row is None else scene_models.SceneModel.from_json(row.model)

    def _choose_scene_model(self) -> scene_models.SceneModel:
        """The bundle a scene starting now renders on (and keeps): official when it uses Ingredients, else default."""
        with self._lock:
            enabled = self._identity_hold
            current = self._coordinator.snapshot().gpu_bundle_id
        if self.hold_bundles is None:
            return scene_models.SceneModel(self._plain_bundle or current, scene_models.DEFAULT, False)
        mechanism = self._mechanism() if enabled else None
        if mechanism != refs.MECHANISM_INGREDIENTS:
            return scene_models.SceneModel(self._default_bundle(enabled), scene_models.DEFAULT, False)
        default = self.hold_bundles[False]
        official = self.hold_bundles.get(refs.MECHANISM_INGREDIENTS)
        if official is None:
            return scene_models.released(default, self.official_note or scene_models.NOT_INSTALLED)
        if self._official_check is not None:
            try:
                problem = self._official_check(official)
            except Exception as exc:  # noqa: BLE001 - a failed check releases Ingredients, never the scene
                problem = f"{scene_models.NOT_INSTALLED} ({type(exc).__name__})"
            if problem:
                return scene_models.released(default, problem)
        return scene_models.SceneModel(official, scene_models.OFFICIAL, True, True)

    def _with_parts(self, model: scene_models.SceneModel) -> scene_models.SceneModel:
        """``model`` with what its bundle is made of (W25: the video model and the user's files it includes), taken
        from the selection that made the bundle; unchanged (not recorded) when this runtime knows no such selection."""
        from i_am_the_director_now.domain.models_in_use import scene_parts

        ctx = self.models_context
        bundle = None if ctx is None else ctx.bundles.get(model.bundle_id)
        if bundle is None:
            return model
        video_model, overrides = scene_parts(bundle)
        return dataclasses.replace(model, video_model=video_model, overrides=overrides)

    def scene_model_view(self) -> dict[str, Any] | None:
        """The current scene's bundle choice as the page shows it (None: no scene, or an earlier build's scene)."""
        with self._lock:
            if not self._coordinator.snapshot().epoch:
                return None
            return scene_models.view(self._scene_model)

    def _ingredients_waits_reason(self) -> str:
        """Why a render of this scene is not conditioned through Ingredients although it is the chosen mechanism."""
        model = self._scene_model
        if model is not None and model.wanted and model.reason:
            return f"{scene_models.RELEASED_PREFIX}: {model.reason}"
        return scene_models.NEXT_SCENE

    def _render_target(self, base: str | None = None, *, scene: bool = True) -> str:
        """The bundle the current scene's next render uses: ``base`` (default: the scene's base bundle)
        with the identity LoRAs of the current reference set's cast actors fused, and (L1b) every loaded one given to no
        actor. ``scene`` False: a new scene's opening whose cast is not known yet (only the LoRAs of no actor)."""
        actor_loras = self._actor_loras_now()
        with self._lock:
            snap = self._coordinator.snapshot()
            images = refs.usable(snap.references) if snap.epoch and scene else ()
            loaded = [lora.id for lora in self.identity_loras]
            person = [lora.id for lora in self.identity_loras if lora.person]
            cast_bundles = self.cast_bundles
        fused = bindings.fused_lora_ids(images, loaded, actor_loras, person)
        return bindings.cast_bundle(cast_bundles, base or snap.gpu_bundle_id, fused)

    def _actor_loras_now(self) -> frozenset[tuple[str, str]]:
        """The cast's ``(actor_id, lora_id)`` pairs now (read from the cast, the last ones seen when
        it cannot be read; none without a cast)."""
        rows = getattr(getattr(self.cast, "rows", None), "actors", None)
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

    def identity_hold_view(self) -> dict[str, Any]:
        """The identity-hold switch as Settings and the reference panel show it."""
        with self._lock:
            enabled = self._identity_hold
        mechanism = self._mechanism()
        available = mechanism is not None
        note = self._mechanism_note(mechanism)
        current = self._coordinator.snapshot().gpu_bundle_id
        bundles = self.hold_bundles
        usable = self._mechanisms()
        return {
            "enabled": enabled,
            "available": available,
            "active": enabled and available,
            "default": refs.IDENTITY_HOLD_DEFAULT,
            # Which mechanism identity hold uses, and each one's state (the Owner chooses when both load).
            "mechanism": mechanism,
            "mechanisms": [
                {"id": m, "label": refs.mechanism_label(m, self._experimental(m)), "experimental": self._experimental(m),
                 "available": m in usable,
                 "note": self._mechanism_note(m) if m in usable else (
                     self.reference_sheet_note if m == refs.MECHANISM_INGREDIENTS else self.reference_adapter_note)}
                for m in refs.HOLD_MECHANISMS
            ],  # fmt: skip
            "adapter": None if self.reference_adapter is None else self.reference_adapter.to_json(),
            "reference_sheet": None if self.reference_sheet is None else self.reference_sheet.to_json(),
            "note": note,
            # The measured limitation of the mechanism in use (None: the page's own I5 caveat).
            "caveat": recipe.INGREDIENTS_CAVEAT if self._experimental(mechanism) else None,
            "status": refs.identity_hold_status(enabled, available, note, mechanism),
            # Ingredients (and leaving an Ingredients scene) waits for the next scene.
            "applies_to": "the next scene" if mechanism == refs.MECHANISM_INGREDIENTS or (
                self._scene_model is not None and self._scene_model.ingredients) else "the next segment",
            "official_note": self.official_note,
            # Switching changes the GPU bundle (the mechanism's LoRA is fused only with identity hold on):
            # the next segment starts a GPU worker for it and fills its weights once.
            "bundles": None if bundles is None else {
                "off": bundles[False], "on": bundles.get(mechanism) if mechanism else None, "current": current},
            "reload_s": recipe.MEASURED_HOLD_SWITCH_S,
            "reload_note": refs.reload_note(recipe.MEASURED_HOLD_SWITCH_S),
        }

    def set_identity_hold(self, enabled: bool, mechanism: str | None = None) -> dict[str, Any]:
        """Switch identity hold and/or choose its mechanism (persisted; applies from the next dispatched render).

        Raises ``SubmissionRejected`` when it is switched on without a usable mechanism, or when ``mechanism`` is
        not one that loaded.
        """
        if not isinstance(enabled, bool):
            raise SubmissionRejected("identity hold is on or off")
        if mechanism is not None:
            if mechanism not in refs.HOLD_MECHANISMS:
                raise SubmissionRejected(f"identity hold's mechanism is one of {', '.join(refs.HOLD_MECHANISMS)}")
            if mechanism not in self._mechanisms():
                raise SubmissionRejected(self._mechanism_note(None) if not self._mechanisms() else (
                    self.reference_sheet_note if mechanism == refs.MECHANISM_INGREDIENTS else self.reference_adapter_note))
        if enabled and self._mechanism() is None and mechanism is None:
            raise SubmissionRejected(self._mechanism_note(None))
        before = self._scene_target() if self.hold_bundles is not None else None
        with self._lock:
            self._check_open()
            changes: dict[str, Any] = {refs.IDENTITY_HOLD_KEY: enabled}
            if mechanism is not None:
                changes[refs.IDENTITY_HOLD_MECHANISM_KEY] = mechanism
            self.store.save_preferences(changes)
            self._identity_hold = enabled
            if mechanism is not None:
                self._hold_mechanism = mechanism
        if self.hold_bundles is not None:
            target = self._scene_target()  # never Ingredients inside a scene, never out of one either
            if mechanism is None or target != before:
                reason = "identity hold " + ("on" if enabled else "off")
                if enabled and mechanism is not None:
                    reason += f" ({mechanism})"
                self._deliver(GpuBundleRequested(target, reason, self._clock()))
            self._intend(bundle=self._settings_intent())  # switch early for what changed
        return self.identity_hold_view()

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
        renders), the GPU client the bundle and identity-hold variants. No worker is started (W18: the next video job
        starts it on the new selection). Returns ``{"loaded": identity LoRA ids}``.
        """
        self._check_open()
        if self._reselect is not None:
            selection = self._reselect()
            self._adopt_selection(selection, "after a LoRA trained")
            target = self._scene_target() if self.hold_bundles is not None else selection.bundle_id
            self._deliver(GpuBundleRequested(target, "models re-selected (trained LoRA)", self._clock(),
                                             tuple(self.identity_loras), self._cast_bundles_now()))  # fmt: skip
            select = getattr(self.renderer, "select", None)
            if select is not None and (self.hold_bundles is not None or self.cast_bundles):
                select(self._render_target(target))  # with the current scene's cast LoRAs
        return {"loaded": [lora.id for lora in self.identity_loras]}

    def _adopt_selection(self, selection: GpuSelection, why: str, *, keep: bool = False,
                         previous: dict[str, Any] | None = None) -> None:  # fmt: skip
        """Adopt re-selected GPU models: identity LoRAs, identity-hold options and bundles, the plain bundle, and the
        GPU client's bundle and variants (``keep``: the known variants stay known, plus ``previous`` ones)."""
        hold = selection.hold
        with self._lock:
            self.identity_loras = tuple(selection.identity_loras)
            cast = None if hold is None else getattr(hold, "cast_bundles", None)
            if cast is not None or self.cast_bundles is not None:  # the new selection's per-cast bundles
                fresh = {b: dict(m) for b, m in (cast or {}).items()}
                self.cast_bundles = {**(self.cast_bundles or {}), **fresh} if keep else fresh
            if hold is not None:
                self.reference_adapter, self.reference_adapter_note = hold.adapter, hold.adapter_note
                self.reference_sheet, self.reference_sheet_note = hold.sheet, hold.sheet_note
                self.hold_bundles = None if hold.hold_bundles is None else dict(hold.hold_bundles)
                self.official_note = hold.official_note
            if self.models is not None and selection.report is not None:
                self.models = {**self.models, "gpu": selection.report.get("gpu"), "reloaded": why}
            self._plain_bundle = selection.bundle_id
            ctx = self.models_context
            if ctx is not None:
                ctx.remember(selection)
                ctx.plain, ctx.adopted_picks, ctx.planned = selection.bundle_id, dict(selection.picks), None
        variants = dict(hold.variants or {}) if hold is not None and hold.variants else {}
        if not variants:  # the plain bundle is a variant too, with the picks its worker selects with
            from i_am_the_director_now.models import picks as model_picks

            variants[selection.bundle_id] = ((model_picks.PICKS_ENV, model_picks.to_env(selection.picks)),)
        adopt = getattr(self.renderer, "adopt", None)
        if adopt is not None:
            if keep:
                adopt(selection.bundle_id, {**(previous or {}), **variants}, keep=True)
            else:
                adopt(selection.bundle_id, None if hold is None else hold.variants)

    def _apply_model_picks(self) -> bool:
        """At a scene start, the video-model picks made since the last selection are adopted: the GPU
        models are selected again with them (each slot's chain: the pick, else the first usable candidate, else the
        default) and the scene starts on that bundle (the scene-start switch). A failed selection keeps the current
        models, logged and shown in Models in use. Returns whether a selection was adopted."""
        ctx = self.models_context
        if ctx is None or ctx.reselect is None or not ctx.dirty:
            return False
        previous_plain, previous_picks = self._plain_bundle, dict(ctx.adopted_picks)
        try:
            selection = ctx.reselect()
        except Exception as exc:  # noqa: BLE001 - the scene starts on the current models
            ctx.planned = None
            _startup_log.warning("model picks not applied (the current models stay): %s", str(exc).splitlines()[0][:300])
            return False
        from i_am_the_director_now.models import picks as model_picks

        # A render of the scene still running on the previous plain bundle can switch back to it (its own picks).
        previous = {previous_plain: ((model_picks.PICKS_ENV, model_picks.to_env(previous_picks)),)} \
            if previous_plain and previous_plain != selection.bundle_id else {}  # fmt: skip
        self._adopt_selection(selection, "model picks applied at a scene start", keep=True, previous=previous)
        _startup_log.info("model picks applied at a scene start: GPU bundle %s", selection.bundle_id)
        return True

    def _apply_strengths(self, why: str, *, force: bool = False) -> bool:
        """W12: a LoRA strength set in the app applies from the next segment. The GPU models are selected again with
        the adopted picks and every strength as set now (a pending pick stays pending until the next scene start), the
        new bundle and its variants are adopted (the old ones stay known, so a render still running on them finishes
        with its strength), and the coordinator renders the next segment on the new bundle (``GpuBundleRequested``:
        applied when no transaction is active; the GPU client switches the worker before that render). A failed
        selection keeps the current models (logged; the next scene start selects again). ``force`` (W23): select
        again with the same picks too (a deleted actor's trained LoRA left the trained folder). Returns whether it
        applied."""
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
        target = self._scene_target() if self.hold_bundles is not None else selection.bundle_id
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
        rows = getattr(getattr(self.cast, "rows", None), "actors", None)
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
                gone = [k for k in stored if k.startswith(model_picks.ACTOR_STRENGTH_PREFIX)
                        and k[len(model_picks.ACTOR_STRENGTH_PREFIX):] not in actors]  # fmt: skip
                if gone:
                    ctx.save_picks({k: v for k, v in stored.items() if k not in gone})
        return self._apply_strengths("an actor's LoRA deleted" if force else "an actor's LoRA changed", force=force)

    def set_lora_strength(self, key: str, value: Any) -> dict[str, Any]:
        """W12: store (``value``) or remove (None: "Reset") a LoRA strength set in the app, checked against the range
        and rounded to 3 decimals (W12b: never clamped). A video LoRA's (or an actor's) applies from the next segment
        (:meth:`_apply_strengths`), an image LoRA's at the next image job (which reads the stored picks). Returns
        Settings > Models in use."""
        from i_am_the_director_now.domain import models_in_use as miu

        self._check_open()
        ctx = self.models_context
        if ctx is None:
            raise SubmissionRejected("LoRA strengths are not available in this runtime")
        try:
            _, applies = miu.set_strength(ctx, key, value)
        except miu.PickRejected as exc:
            raise SubmissionRejected(str(exc)) from None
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
        from i_am_the_director_now.domain import models_in_use as miu

        self._check_open()
        ctx = self.models_context
        if ctx is None:
            raise SubmissionRejected("model picks are not available in this runtime")
        try:
            miu.set_pick(ctx, key, choice)
        except miu.PickRejected as exc:
            raise SubmissionRejected(str(exc)) from None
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
        every refusal or fallback (``domain.models_in_use``)."""
        from i_am_the_director_now.domain import models_in_use as miu

        ctx = self.models_context
        if ctx is None:
            return None
        serving = getattr(self.renderer, "serving", None)
        loaded = serving() if serving is not None else None
        with self._lock:
            scene = self._coordinator.snapshot().gpu_bundle_id
            hold_bundles = None if self.hold_bundles is None else dict(self.hold_bundles)
        planned_selection = ctx.planned if ctx.dirty else None
        if planned_selection is not None:
            hold = planned_selection.hold
            plan_holds = None if hold is None or hold.hold_bundles is None else dict(hold.hold_bundles)
            planned_id = self._scene_bundle_with(plan_holds, planned_selection.bundle_id)
        else:
            planned_id = self._scene_bundle_with(hold_bundles, self._plain_bundle)
        # The planned files with the LoRAs given to no actor fused (every render carries them).
        mapping = (getattr(planned_selection.hold, "cast_bundles", None) if planned_selection is not None
                   else self.cast_bundles) or {}  # fmt: skip
        loaded_ids = [lora.id for lora in (planned_selection.identity_loras if planned_selection is not None
                                           else self.identity_loras)]  # fmt: skip
        person = [lora.id for lora in (planned_selection.identity_loras if planned_selection is not None
                                       else self.identity_loras) if lora.person]  # fmt: skip
        unbound = bindings.fused_lora_ids((), loaded_ids, self._actor_loras_now(), person)
        planned_id = mapping.get(planned_id, {}).get(unbound, planned_id) if unbound else planned_id
        planned = ctx.bundles.get(planned_id) or ctx.bundles.get(ctx.plain)
        bound = {}
        rows = getattr(getattr(self.cast, "rows", None), "actors", None)
        if rows is not None:
            try:
                bound = {a["lora_id"]: a["name"] for a in rows() if a["lora_id"]}
            except Exception:  # noqa: BLE001 - names are a convenience
                bound = {}
        groups = []
        if planned is not None:
            with self._lock:
                hold_on = self._identity_hold
            group = miu.video_group(ctx, planned=planned, loaded_id=loaded, scene_id=scene or None, bound=bound,
                                    cast_bundles=self.cast_bundles,
                                    identity_hold=(hold_on, self._mechanism()))  # W4  # fmt: skip
            if ctx.dirty and planned_selection is None:  # the Owner's picks are not in effect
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
                                             fallback=ctx.director_fallback))  # fmt: skip
        from i_am_the_director_now.imagegen import detect

        found = detect.installed(ctx.settings)
        stills = getattr(self, "stills", None)
        klein = next((m for m in found.models if m.family == "flux2-klein"), None) if stills is not None else None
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

    def _scene_bundle_with(self, hold_bundles: Mapping[Any, str] | None, plain: str) -> str:
        """The bundle a scene started now renders on, for ``hold_bundles`` (no official-file check: the view's)."""
        if hold_bundles is None:
            return plain
        with self._lock:
            enabled = self._identity_hold
        mechanism = self._mechanism() if enabled else None
        official = hold_bundles.get(refs.MECHANISM_INGREDIENTS)
        if mechanism == refs.MECHANISM_INGREDIENTS and official is not None:
            return official
        bundle = hold_bundles.get(mechanism, hold_bundles[False]) if mechanism else hold_bundles[False]
        return hold_bundles[False] if bundle == official else bundle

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

    def _identity_hold_plan(self, job: Any, sent: Sequence[ReferenceInput],
                            dropped: Sequence[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any]]:  # fmt: skip
        """Identity hold for this render: the request keywords (``None``: not active) and its recipe record."""
        with self._lock:
            enabled = self._identity_hold
        mechanism = self._mechanism()
        available = mechanism is not None
        if self.hold_bundles is not None:
            # The job's bundle decides: only a mechanism's own bundle has its LoRA fused.
            # A bundle with a cast's identity LoRAs fused counts as its base (the hold LoRA is the base's).
            base = bindings.cast_of(self.cast_bundles, job.gpu_bundle_id)[0]
            of_job = [m for m in refs.HOLD_MECHANISMS if self.hold_bundles.get(m) == base]
            job_mechanism = of_job[0] if of_job and of_job[0] in self._mechanisms() else None
            enabled_now = job_mechanism is not None
            if enabled_now != enabled:
                reason = "identity hold changed while this render was queued; it applies from the next segment"
                if mechanism == refs.MECHANISM_INGREDIENTS and enabled:  # the scene's bundle decides
                    reason = self._ingredients_waits_reason()
                if not enabled_now:
                    return None, refs.recipe_record(mode="none", identity_hold=enabled, available=available, reason=reason)
            enabled, mechanism = enabled_now, job_mechanism
        if not (enabled and available):
            reason = None if not enabled else self._mechanism_note(None)
            return None, refs.recipe_record(mode="none", identity_hold=enabled, available=available, reason=reason)
        dropped_ids = {d["ref_id"] for d in dropped}
        user = list(zip(sent, [_with_verified_views(r) for r in job.references if r.ref_id not in dropped_ids],
                        strict=True))  # fmt: skip
        starting = None
        if not user and job.starting_image is not None:
            path = os.path.realpath(job.starting_image.path)
            try:
                if _sha256_file(Path(path)) == job.starting_image.sha256:
                    starting = (path, job.starting_image.sha256)
            except OSError:
                pass
        slots = refs.msr_slots(user, starting)
        if not slots:
            return None, refs.recipe_record(mode="none", identity_hold=True, available=True,
                                            reason="no usable reference image (the starting image does not verify)")  # fmt: skip
        if mechanism == refs.MECHANISM_INGREDIENTS:
            return self._ingredients_plan(job, slots)
        adapter = self.reference_adapter
        slots = refs.msr_face_slots(slots, {image.ref_id: image for _, image in user}, recipe.MSR_FACE_SHEET_VIEWS)
        try:
            slots = self._with_face_sheets(slots, job.profile.width, job.profile.height)
        except (OSError, ValueError) as exc:
            _log.warning("face sheet not built: %s: %s", type(exc).__name__, exc)
            reason = "a Face & hair reference's face sheet could not be built (the log has the details)"
            return None, refs.recipe_record(mode="none", identity_hold=True, available=True, reason=reason)
        prompt, prefix = refs.reference_prompt(job.prompt, slots)
        references = tuple(ReferenceInput(s["path"], s["role"], s["label"], s["slot"]) for s in slots)
        record = refs.recipe_record(
            mode="msr", identity_hold=True, available=True,
            adapter={"id": adapter.id, "sha256": adapter.sha256, "method": adapter.method}, slots=slots,
            prefix=prefix, frames=recipe.MSR_REFERENCE_FRAMES, strength=recipe.MSR_GUIDE_STRENGTH,
            stage_2_sigmas=recipe.MSR_STAGE_2_SIGMAS, placement=recipe.MSR_PLACEMENT,
        )  # fmt: skip
        hold = {"references": references, "reference_adapter": ReferenceAdapterRef(adapter.id, adapter.sha256),
                "prompt": prompt}  # fmt: skip
        return hold, record

    def _with_face_sheets(self, slots: Sequence[dict[str, Any]], width: int, height: int) -> list[dict[str, Any]]:
        """W34: each slot held by its faces (``refs.msr_face_slots``) with its face sheet as the image the adapter reads
        (``path``), recorded as ``used_sha256`` and ``face_sheet``; a face crop that no longer matches its SHA-256 is
        left out (none left: ValueError). Raises OSError when a sheet cannot be written."""
        out = []
        for slot in slots:
            faces = slot.get("faces")
            if not faces:
                out.append(slot)
                continue
            kept = []
            for face in faces:
                try:
                    if _sha256_file(Path(face["path"])) == face["sha256"]:
                        kept.append(face)
                except OSError:
                    continue
            if not kept:
                raise ValueError(f"no face crop of reference slot {slot['slot']} matches its SHA-256")
            sheet = self._sheets.face_sheet([(f["path"], f["sha256"]) for f in kept], width, height, slot["slot"])
            record = {**sheet.record(), "faces": [f["sha256"] for f in kept]}
            rest = {k: v for k, v in slot.items() if k != "faces"}
            out.append({**rest, "path": str(sheet.path), "used_sha256": sheet.sha256, "face_sheet": record})
        return out

    def _ingredients_plan(self, job: Any, slots: Sequence[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Identity hold through the reference-sheet IC-LoRA: the sheet, the two-part prompt, the record."""
        lora = self.reference_sheet
        sources = [sheets.SheetSource.from_slot(s) for s in slots]
        try:
            sheet = self._sheets.sheet(sources, job.profile.width, job.profile.height)
        except (OSError, ValueError) as exc:
            _log.warning("reference sheet not built: %s: %s", type(exc).__name__, exc)
            reason = "the reference sheet could not be built (the log has the details)"
            return None, refs.recipe_record(mode="none", identity_hold=True, available=True, reason=reason)
        composed = sheets.two_part_prompt(sources, job.prompt, refs.MAX_PROMPT_CHARS)
        if composed is None:
            reason = "the two-part reference-sheet prompt would exceed the prompt limit"
            return None, refs.recipe_record(mode="none", identity_hold=True, available=True, reason=reason)
        prompt, prefix = composed
        record = refs.recipe_record(
            mode=refs.MECHANISM_INGREDIENTS, identity_hold=True, available=True,
            adapter={"id": lora.id, "sha256": lora.sha256, "method": lora.method, "lora_strength": float(lora.strength)},
            slots=slots, prefix=prefix, frames=recipe.INGREDIENTS_REFERENCE_FRAMES or "render",
            strength=recipe.INGREDIENTS_STRENGTH, sheet=sheet.record(),
            prompt_convention=recipe.INGREDIENTS_PROMPT_CONVENTION,
        )  # fmt: skip
        hold = {"reference_sheet": ReferenceSheetRef(str(sheet.path), sheet.sha256, lora.id, lora.sha256), "prompt": prompt}
        return hold, record
