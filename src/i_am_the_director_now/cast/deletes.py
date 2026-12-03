"""Deleting an actor (the Cast's Delete actor, and Settings > Storage's Delete all actors): one path for both.

The actor, their photos and folder go (``CastLibrary.delete_actor``); then the training runner deletes the LoRAs the app
trained for them, video and picture (``TrainingRunner.actor_deleted``, post-S13 W23: a LoRA whose file a render holds is hidden at once
and deleted when it is let go, and it is never offered for Restore). Refused while their LoRA trains. The caller
selects the models again afterwards (the scene's cast slots of a deleted actor bring no LoRA any more:
``domain.lora_bindings``).
"""

from __future__ import annotations

from typing import Any

TRAINING_NOW = "this actor's LoRA is training; cancel the training first"


def delete_actor(cast: Any, runner: Any | None, actor_id: str) -> tuple[list[str], list[str]]:
    """Delete one actor (raises ``KeyError`` for an unknown actor, ``CastRejected`` while their LoRA trains). Returns
    ``(removed, pending)`` LoRA folder names (pending: in use, hidden, deleted when free)."""
    from i_am_the_director_now.cast.library import CastRejected

    if runner is not None and runner.training_actor() == actor_id:
        raise CastRejected(TRAINING_NOW)
    row = cast.rows.actor(actor_id)  # W87 (#27): the picture LoRA they had goes too
    image_lora_id = None if row is None else row.get("image_lora_id") or None
    lora_id = cast.delete_actor(actor_id)
    if runner is None:
        return [], []
    removed, pending = runner.actor_deleted(actor_id, lora_id, image_lora_id)
    return list(removed), list(pending)
