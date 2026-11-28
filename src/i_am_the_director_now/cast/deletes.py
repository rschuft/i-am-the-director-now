"""Deleting an actor (the Cast's Delete actor, and Settings > Storage's Delete all actors): one path for both.

The actor, their photos and folder go (``CastLibrary.delete_actor``); then the training runner deletes the LoRAs the app
trained for them (``TrainingRunner.actor_deleted``, post-S13 W23: a LoRA whose file a render holds is hidden at once
and deleted when it is let go, and it is never offered for Restore). Refused while their LoRA trains or their
reference sheet is being made. The caller selects the models again afterwards (the scene's cast slots of a deleted
actor bring no LoRA any more: ``domain.lora_bindings``).
"""

from __future__ import annotations

from typing import Any

TRAINING_NOW = "this actor's LoRA is training; cancel the training first"
SHEET_NOW = "this actor's reference sheet is being made; cancel it first"


def delete_actor(cast: Any, runner: Any | None, sheets: Any | None, actor_id: str) -> tuple[list[str], list[str]]:
    """Delete one actor (raises ``KeyError`` for an unknown actor, ``CastRejected`` while their LoRA trains or their
    sheet is made). Returns ``(removed, pending)`` LoRA folder names (pending: in use, hidden, deleted when free)."""
    from i_am_the_director_now.cast.library import CastRejected

    if runner is not None and runner.training_actor() == actor_id:
        raise CastRejected(TRAINING_NOW)
    if sheets is not None and sheets.sheet_actor() == actor_id:
        raise CastRejected(SHEET_NOW)
    lora_id = cast.delete_actor(actor_id)
    if runner is None:
        return [], []
    removed, pending = runner.actor_deleted(actor_id, lora_id)
    return list(removed), list(pending)
