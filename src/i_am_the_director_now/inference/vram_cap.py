"""A measurement-only VRAM cap: the app on its real card behaves as if the card had only so much memory (W48b).

``IATDN_GPU_WORKER_VRAM_CAP_GIB=<GiB>`` (a positive number, at most the card's own memory) in the app's environment
makes the card look ``<GiB>`` large to every GPU decision the app takes, so a measurement on a 32 GB card can ask what
a smaller card would do. It is not a user setting (no page shows it) and changes nothing when unset. Like every
``IATDN_GPU_WORKER_*`` name it is never inherited by the worker: the client hands it on explicitly
(``client.default_worker_config``).

A capped card of ``C`` GiB has ``C - used`` free, where ``used`` is everything the real card has in use now (the
desktop, other programs, the app's own processes): :func:`capped_free`. It applies in three places:

* the GPU worker caps its own allocator at its start (:func:`cap_worker`): ``torch.cuda.set_per_process_memory_fraction``
  to what the capped card had free when the worker's CUDA context was made, so the worker's allocations fail where a
  ``C`` GiB card would run out (torch's out-of-memory error, reported as a failed render, not a crash);
* the GPU lane's room check (``runtime_support.device_free_gib``) reads the capped card's free memory;
* the image model's child (``imagegen/driver.py`` ``serve``) gets the cap in its job's ``fit`` and checks its load
  against the capped card's free memory and caps its allocator to it.

What it cannot model: a smaller real card's speed, its memory bandwidth, and the driver's own reserve on that card; the
per-process fraction bounds torch's caching allocator only (the CUDA context and cuBLAS workspaces outside it still
come from the real card, a few hundred MiB per process). A capped run is therefore evidence about the app's memory
decisions and torch's allocations, not about a slower card.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

VRAM_CAP_ENV = "IATDN_GPU_WORKER_VRAM_CAP_GIB"
_GIB = float(2**30)


class VramCapError(ValueError):
    """The cap setting is not a positive number of GiB."""


def cap_gib(environ: Mapping[str, str] | None = None) -> float | None:
    """The cap in GiB from ``environ`` (default: this process's environment); None when unset or empty."""
    raw = (os.environ if environ is None else environ).get(VRAM_CAP_ENV, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        raise VramCapError(f"{VRAM_CAP_ENV}={raw!r} is not a number of GiB") from None
    if not value > 0 or value != value or value == float("inf"):
        raise VramCapError(f"{VRAM_CAP_ENV}={raw!r} must be a positive number of GiB")
    return value


def capped_free(free_gib: float, total_gib: float, cap: float | None) -> tuple[float, float]:
    """``(free, total)`` GiB of the card as the cap makes it look: a ``cap`` GiB card with the same memory in use
    (never more than the real card has); without a cap, the real figures."""
    if cap is None:
        return free_gib, total_gib
    total = min(cap, total_gib)
    used = max(0.0, total_gib - free_gib)
    return max(0.0, round(total - used, 2)), round(total, 2)


def worker_env(environ: Mapping[str, str] | None = None) -> tuple[tuple[str, str], ...]:
    """The worker's explicit environment entry for the cap (``()`` without one); a bad value is refused here, in
    the app, before any worker starts."""
    cap = cap_gib(environ)
    return () if cap is None else ((VRAM_CAP_ENV, repr(cap)),)


def cap_worker(device: Any, environ: Mapping[str, str] | None = None) -> dict[str, float] | None:
    """In the GPU worker, after CUDA is initialized: cap this process's allocator to what the capped card has free
    now (see the module). Returns the figures for the log (None: no cap)."""
    cap = cap_gib(environ)
    if cap is None:
        return None
    import torch

    free, total = torch.cuda.mem_get_info(device)
    capped, capped_total = capped_free(free / _GIB, total / _GIB, cap)
    fraction = max(0.01, min(1.0, capped * _GIB / total))
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    return {"cap_gib": cap, "card_total_gib": round(total / _GIB, 2), "card_free_gib": round(free / _GIB, 2),
            "capped_total_gib": capped_total, "allocator_limit_gib": round(fraction * total / _GIB, 2)}  # fmt: skip
