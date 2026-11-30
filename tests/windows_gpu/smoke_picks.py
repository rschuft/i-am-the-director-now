"""The model picks the opt-in GPU smokes set on a scratch root, taken from the environment (stdlib only).

A scratch root has no picks of its own (the user's live in the protected database), so without a pick each slot takes
its candidates in name order. A smoke that must run on a particular selection names it at run time, never in the
repository:

* ``IATDN_SMOKE_TRANSFORMER``: the transformer file the smoke picks by name (unset or empty: no pick);
* ``IATDN_SMOKE_LORAS_OFF``: comma-separated names of plain video LoRAs the smoke switches off (``lora-on:<base>:<name>``
  set to ``off``; unset or empty: none).

A smoke with its own ``--transformer`` argument takes that first. The run's evidence records the picks it set.
"""

from __future__ import annotations

import os

TRANSFORMER_ENV = "IATDN_SMOKE_TRANSFORMER"
LORAS_OFF_ENV = "IATDN_SMOKE_LORAS_OFF"
VIDEO_BASE = "ltx-2.5"


def transformer(given: str | None = None) -> str | None:
    """The transformer file name to pick: ``given``, else the environment's, else None (no pick)."""
    name = (given if given is not None else os.environ.get(TRANSFORMER_ENV, "")).strip()
    return name or None


def loras_off(base: str = VIDEO_BASE) -> tuple[str, ...]:
    """The pick keys of the plain video LoRAs to switch off (``lora-on:<base>:<name>``), from the environment."""
    names = [n.strip() for n in os.environ.get(LORAS_OFF_ENV, "").split(",")]
    return tuple(f"lora-on:{base}:{n}" for n in names if n)


def apply(runtime, transformer_name: str | None, off: tuple[str, ...]) -> dict[str, str]:  # noqa: ANN001
    """Set the picks on ``runtime`` (a :class:`SceneRuntime`) and return them as recorded evidence."""
    picks: dict[str, str] = {}
    if transformer_name:
        runtime.set_model_pick("transformer", transformer_name)
        picks["transformer"] = transformer_name
    for key in off:
        runtime.set_model_pick(key, "off")
        picks[key] = "off"
    return picks
