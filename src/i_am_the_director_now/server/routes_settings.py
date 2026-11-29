"""Preferences and settings: sizes, holds, models, splitting and the editable prompts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.models import picks as model_picks
from i_am_the_director_now.server.bodies import (
    IdentityHoldBody,
    LoraStrengthBody,
    ModelPickBody,
    PreferencesPatch,
    PromptBody,
    SegmentLengthBody,
    SplitBody,
    ToneHoldBody,
)
from i_am_the_director_now.server.routes_common import PROFILES, RouteContext, _json, gated
from i_am_the_director_now.server.views import (
    identity_hold_view,
    segment_length_view,
    split_view,
    tone_hold_view,
)
from i_am_the_director_now.steering.prompt_loader import PromptRejected


def register(app: FastAPI, context: RouteContext) -> None:
    """The preferences and every setting the page changes."""
    preferences_lock = context.preferences_lock
    preferences = context.preferences
    supported = context.supported
    runtime = context.runtime

    # -- preferences and playback ---------------------------------------------------------

    @app.patch("/api/preferences")
    def patch_preferences(body: PreferencesPatch) -> JSONResponse:
        changes = body.model_dump(exclude_none=True)
        rt = runtime()
        with preferences_lock:
            merged = {**preferences, **changes}
            if merged not in supported:
                return _json(
                    {"detail": "only validated render profiles can be selected", "supported": supported}, 422
                )  # fmt: skip
            rt.save_preferences(merged)  # durable first; the runtime is the single writer
            preferences.update(merged)
            prefs = dict(preferences)
        # A running scene keeps its size: a mid-scene change would condition the next action on
        # frames of another size than what just played.
        return _json({"preferences": prefs, "applies_to": "the next new scene"})

    # -- settings: the editable prompts ------------------------------------

    def catalog() -> Any:
        prompts = getattr(runtime(), "prompts", None)
        if prompts is None:
            raise HTTPException(503, "the editable prompts are not available in this runtime")
        return prompts

    def prompt_view(prompt_id: str) -> dict[str, Any]:
        try:
            return catalog().view(prompt_id)
        except KeyError:
            raise HTTPException(404, f"no prompt {prompt_id!r}") from None

    @app.get("/api/settings")
    def get_settings() -> JSONResponse:
        rt = runtime()
        snap = rt.snapshot()
        with preferences_lock:
            prefs = dict(preferences)
        return _json({
            "prompts": catalog().views(),
            "size": {
                "next": {"width": prefs["width"], "height": prefs["height"]},
                "scene": None if not snap.epoch else {"width": snap.profile.width, "height": snap.profile.height},
                "choices": list(PROFILES),
                "applies_to": "the next new scene",
            },
            "prompts_apply_to": "the next direction",
            "identity_hold": identity_hold_view(rt),
            "tone_hold": tone_hold_view(rt),
            "split": split_view(rt),
            "segment_length": segment_length_view(rt),
        })  # fmt: skip

    @app.put("/api/settings/identity-hold")
    def put_identity_hold(body: IdentityHoldBody) -> JSONResponse:
        """Identity hold on or off (through the MSR reference adapter). W16: turning it on without the adapter asks to
        download it (409 ``models_needed``); a yes turns it on after the download (the models are selected again: no
        restart), a no leaves it off."""
        rt = runtime()
        setter = getattr(rt, "set_identity_hold", None)
        if setter is None:
            return _json({"detail": "identity hold is not available in this runtime"}, 409)
        gates = [rt.identity_gate(body.enabled)] if hasattr(rt, "identity_gate") else []
        if body.download is False and gates and rt.needed_offer(gates) is not None:
            return _json({"identity_hold": identity_hold_view(rt), "declined": True})

        def turn() -> dict[str, Any]:
            if gates and gates[0].names:
                return rt.set_identity_hold_with_models(body.enabled)
            return setter(body.enabled)

        try:
            status, result = gated(lambda: rt.models_gate(gates, body.download, turn) if gates else turn(),
                                   lambda view: (200, {"identity_hold": view}),
                                   extra=lambda: {"identity_hold": identity_hold_view(rt)})  # fmt: skip
        except RuntimeError:
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json(result, status)

    @app.put("/api/settings/tone-hold")
    def put_tone_hold(body: ToneHoldBody) -> JSONResponse:
        rt = runtime()
        setter = getattr(rt, "set_tone_hold", None)
        if setter is None:
            return _json({"detail": "hold opening look is not available in this runtime"}, 409)
        try:
            view = setter(body.enabled)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc), "tone_hold": tone_hold_view(rt)}, 409)
        except RuntimeError:
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json({"tone_hold": view})

    @app.get("/api/settings/models")
    def get_models_in_use() -> JSONResponse:
        rt = runtime()
        view = getattr(rt, "models_in_use", None)
        return _json({"models": None if view is None else view()})

    @app.put("/api/settings/model-pick")
    def put_model_pick(body: ModelPickBody) -> JSONResponse:
        rt = runtime()
        setter = getattr(rt, "set_model_pick", None)
        if setter is None:
            return _json({"detail": "model picks are not available in this runtime"}, 409)
        try:
            view = setter(body.key, body.choice)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc)}, 409)
        except RuntimeError:
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json({"models": view})

    @app.put("/api/settings/lora-strength")
    def put_lora_strength(body: LoraStrengthBody) -> JSONResponse:
        """W12: a LoRA's strength set in the app (null: Reset)."""
        rt = runtime()
        setter = getattr(rt, "set_lora_strength", None)
        if setter is None:
            return _json({"detail": "LoRA strengths are not available in this runtime"}, 409)
        value = body.value
        if value is not None:  # W12b: a value outside -10..10 is refused (422), never clamped; kept to 3 decimals
            try:
                value = model_picks.checked_strength(value)
            except ValueError as exc:
                return _json({"detail": str(exc)}, 422)
        try:
            view = setter(body.key, value)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc)}, 409)
        except RuntimeError:
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json({"models": view})

    @app.put("/api/settings/split-directions")
    def put_split_directions(body: SplitBody) -> JSONResponse:
        rt = runtime()
        setter = getattr(rt, "set_split_directions", None)
        if setter is None:
            return _json({"detail": "splitting directions is not available in this runtime"}, 409)
        try:
            view = setter(body.enabled)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc), "split": split_view(rt)}, 409)
        except RuntimeError:
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json({"split": view})

    @app.put("/api/settings/segment-length")
    def put_segment_length(body: SegmentLengthBody) -> JSONResponse:
        """W38: the longest segment and predicting the length, from the next segment."""
        rt = runtime()
        setter = getattr(rt, "set_segment_length", None)
        if setter is None:
            return _json({"detail": "the segment length settings are not available in this runtime"}, 409)
        if body.longest_s is None and body.predict is None:
            return _json({"detail": "name longest_s, predict or both"}, 422)
        try:
            view = setter(longest_s=body.longest_s, predict=body.predict)
        except SubmissionRejected as exc:
            return _json({"detail": str(exc), "segment_length": segment_length_view(rt)}, 409)
        except RuntimeError:
            raise HTTPException(503, "the scene runtime is not running") from None
        return _json({"segment_length": view, "split": split_view(rt)})

    def _changed_prompt(prompt_id: str, change: Callable[[Any], Any]) -> JSONResponse:
        rt = runtime()
        try:
            loader = catalog().loader(prompt_id)
        except KeyError:
            raise HTTPException(404, f"no prompt {prompt_id!r}") from None
        try:
            change(loader)
        except PromptRejected as exc:
            return _json({"detail": str(exc)}, 422)
        refresh = getattr(rt, "refresh_prompts", None)
        if refresh is not None:
            refresh()  # the runtime observes the new revision now (it applies at the next direction)
        return _json(prompt_view(prompt_id))

    @app.put("/api/settings/prompts/{prompt_id}")
    def put_prompt(prompt_id: str, body: PromptBody) -> JSONResponse:
        return _changed_prompt(prompt_id, lambda loader: loader.save(body.text))

    @app.post("/api/settings/prompts/{prompt_id}/restore")
    def restore_prompt(prompt_id: str) -> JSONResponse:
        return _changed_prompt(prompt_id, lambda loader: loader.restore())
