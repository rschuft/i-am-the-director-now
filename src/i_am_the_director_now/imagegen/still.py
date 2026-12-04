"""Keyframe edits (post-S13 W41; before it the end-frame hold's end still): one image edit, made beside the idle LTX
worker where both fit, else in its place (on a small card always, ADR 0031).

W41: the user asks for an edit of a picture (the current keyframe, the previous segment's last frame or the starting
image) from a short description; the edit uses :data:`KEYFRAME_PROMPT` (W40 phase 2's pose-following prompt: the person,
face, hair, clothing, lighting, place and style are kept; pose and position follow the description) and a new seed each
time (Redo). What follows describes the machinery as the end-frame hold built it; the hold's own still (H1) is gone.

The image-edit backend is the one the starting images use (``imagegen/detect.py`` finds what the user installed,
``imagegen/driver.py`` runs it in a windowless child of the app's ``.venv``), here with the one image family,
**FLUX.2 [klein]** (:data:`FAMILY`): AM measured it resident beside the loaded, idle LTX worker.

**The edit** (:func:`plan`): the picture to edit as image 1, DC's edit prompt with the
director's end-state clause (:data:`EDIT_PROMPT`, AM's klein wording), the klein recipe (4 steps, guidance 1.0,
``imagegen/recipe.py``), at about one megapixel with the scene's aspect (:func:`edit_size`: 1344x784 for 768x448),
seeded with the render's own seed. The output is then normalized like an upload to the scene's size
(``media/keyframes.py``) and guides the render's last frame.

**Memory custody** (the Owner's 2026-11-23 approval: the image model may share the RTX 5090 during a held scene when it
fits safely). Before the model is loaded: host RAM available must exceed the app's 6 GiB floor plus klein's load
need (:data:`KLEIN_HOST_LOAD_GIB`, klein's measured load transient beside the resident LTX worker and director plus a
margin), checked here; and the child reads the card device-wide (``device_memory.read``, ADR 0031: torch's own view
leaves the video worker out) right before it loads and before its own CUDA context exists, for klein's measured load
peak (:data:`KLEIN_LOAD_PEAK_GIB`) plus :data:`HEADROOM_GIB` free, refusing to load otherwise, and limits its own
allocator to what was free minus that headroom and its context. After a still the child reports the
device's free memory with klein loaded and idle; klein **stays resident** (``resident``) while the scene's hold
switch is on, otherwise the child exits after each still (``unload``). Whether it may stay beside the video work is
decided where the GPU lane hands over to it (post-S13 W18, the Owner: "just wait if it doesn't have room and run
sequentially"; ``runtime_gpu._make_room``): right before a render or a worker's start, the device's free VRAM is
measured and klein is released first unless the render's need at the scene's size (:func:`ltx_render_gib`), the
worker's own when none runs yet (:data:`LTX_WORKER_GIB`) and the headroom fit. It is also released when the scene
ends, the hold switch goes off, rendering is paused for a starting image or a training, and when the app stops.
Every still's choice and figures are returned for the render's recipe record.

**One rule when klein has the card to itself** (:func:`exclusive_mode`, ADR 0031; edits with no worker running,
Generate and Fit): **whole** when it fits now, else **offloaded** (diffusers' standard sequential CPU offload, W54: its
weights kept in host RAM and brought to the GPU layer by layer, the same picture, slower) when its offload peak
(:data:`KLEIN_OFFLOAD_PEAK_GIB`) plus the headroom fits now, else no fit, refused in plain words. A card that cannot be
read loads it offloaded, which needs the least (its allocator limited to the offload's measured need). An offloaded load
holds klein's weights in host RAM, so the child also needs the floor plus :data:`KLEIN_OFFLOAD_HOST_GIB` available. A
card too small even for that is refused (:data:`CARD_TOO_SMALL`).

**Beside the video worker** klein loads only whole, and only on a card that is not small (:func:`small_card`, by its
whole memory: the owner's direction of 2026-11-30, one model on a low-memory card at a time; ADR 0031). On a small card
an edit stops the worker first; on a larger card only when klein does not fit beside it. Either way the stop comes only
after a check that it can make room (:meth:`KleinStills.shortfall`; ``runtime_gpu.GpuOwner.make_picture``), with what
the worker's stop returns on the card by measurement (:data:`WORKER_STOP_GIB`) and in host RAM. Going back to the video,
klein is released before a worker starts, renders or fills on a small card, and an offloaded one before any worker
starts (its RAM is the worker's).

**Lean** (W58, the project owner; ADR 0029). Only a new prompt needs the text encoder, 7.5 of an offloaded klein's
GiB of host RAM. The child chooses right before an offloaded load (:func:`offload_retention`, from the app's one memory
table): **full** (as before) when the computer's RAM is large enough for the app's whole budget and the full need
(:data:`KLEIN_OFFLOAD_HOST_GIB`) is available; otherwise **lean**: the text encoder stays in its files and each layer's
weights are read straight to the GPU while a new prompt is encoded (``imagegen/driver.py``), the same picture bit for
bit, and the need is :data:`KLEIN_LEAN_HOST_GIB`. No fit is answered only below that. (Offloaded klein never runs beside
the worker since ADR 0031; a whole one that is short of host RAM there tries the worker's release of its optional parts,
W57, before its stop.) A resident klein keeps the way it loaded; the choice is made again at its next load.

**Preload** (:meth:`KleinStills.preload`): when a scene's Hold switch turns on while the GPU is idle, the
runtime loads klein early with the same checks and the same residency rule, but no edit (a job without views), so the
first held direction finds it resident.

**LoRAs** (the Owner's decisions of 2026-11-25): the stills take klein's LoRAs that are on for the use
*Hold stills* (``detect.default_use``: the user's own LoRA of no known role by default; a system one when switched on),
fused into klein's BF16 transformer when it loads (``imagegen/driver.py fuse_loras``). A resident klein is fused once:
when the set of LoRAs on for the stills changes (a switch, a LoRA file added, removed or replaced), the next still or
preload stops it and loads it again with the new set (:meth:`KleinStills._run`), and the driver refuses a job whose
LoRAs differ from the ones it fused, so a stale fusion is never used. The steps are klein's own 4
(``recipe.sampling``). Each still records its LoRAs and the ones skipped, why. W87: after them, the picture LoRAs of
the cast of the scene's reference set now (``actor_loras``; the runtime's ``picture_cast``, asked outside this maker's
locks), for an edit in a scene and the early load alike; #28: for an edit of the next new scene (and its early load)
those of the actors chosen in the seed panel (``StillJob.cast``; none chosen: ``()``, none); their triggers go in the
edit's prompt, and a changed cast is a changed set (loaded again once).
"""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import shutil
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from i_am_the_director_now import device_memory, host_memory, page_errors
from i_am_the_director_now.childproc import ManagedChild, child_environment, describe_exit_code, end_confirmed
from i_am_the_director_now.domain.user_error import UserError
from i_am_the_director_now.imagegen import actor_loras, detect, recipe
from i_am_the_director_now.imagegen.jobs import NOT_LOADED_AGAIN
from i_am_the_director_now.inference import vram_cap

_log = logging.getLogger("i_am_the_director_now.imagegen.still")

FAMILY = "flux2-klein"
RECIPE_ID = "iatdn-end-still-v1"
# DC's measured edit prompt with the input named as klein's pipeline names it (AM).
# The style follows the picture (the product accepts artwork as a starting image): "the same style as
# image 1" instead of a fixed "Photorealistic.", which turned a drawn or painted scene into a photograph.
EDIT_PROMPT = ("Show the same scene as in image 1 a few seconds later: {end}. Keep the same lighting, the same "
               "exposure and colours, the same framing and camera position, the same person, the same clothing, "
               "the same background and the same style as image 1.")  # fmt: skip
# The keyframe edit's prompt, the measured pose-following wording: with it klein moved the
# pose to the end state and kept her face, where EDIT_PROMPT kept the reference's framing and so its pose.
KEYFRAME_PROMPT = ("Show the same scene as in image 1 a few seconds later: {end}. The person's pose and position in the "
                   "frame change to match this, and the whole person stays in view. Keep the same person with the same "
                   "face, the same hair, the same clothing, the same lighting, the same exposure and colours, the same "
                   "place and background, and the same style as image 1.")  # fmt: skip
EDIT_AREA = 1344 * 784  # DK/DC/AM's edit size for 768x448 (about one megapixel, the family's native area)
SIZE_MULTIPLE = 16
# Memory (GiB). HEADROOM: the project's rule. KLEIN_LOAD_PEAK (device): klein whole, load and picture, the card's use
# minus its use before the child started (NVML every 20 ms), over every size the app allows: at most 20.97 GiB (W60:
# Generate with four actors at 1280x704, one LoRA; torch reserved 20.35 plus the 0.62 context), rounded up to 0.1. Edits
# reached 20.74 (a 1536x896 scene), Fit 20.79. The LoRA there was one synthetic rank-128 LoRA on every block's linear
# weights: fusing adds nothing to the weights, and it changed what torch reserved by -0.51 to +0.46 GiB, so it is not a
# bound for other LoRAs or for several. Before W61: 20.7 (AM M2, at 768x448 beside the idle worker).
# HOST_FLOOR and KLEIN_HOST_LOAD (host RAM; W56: stated with their measurements in the app's one memory table,
# ``host_memory.HOST_FLOOR_GIB`` and ``IMAGE_LOAD_GIB``): the free-RAM floor, and klein's whole load beside the
# resident worker and the director (3.0 = the largest measured fall + 0.7 GiB).
HEADROOM_GIB = 1.5
HOST_FLOOR_GIB = host_memory.HOST_FLOOR_GIB
KLEIN_HOST_LOAD_GIB = host_memory.IMAGE_LOAD_GIB
KLEIN_LOAD_PEAK_GIB = 21.0
# Fusing LoRAs while klein loads holds their tensors on the host (driver.lora_deltas reads each A and B,
# klein_lora_deltas adds B in FP32, diffusers' converter its copies). Measured (arm STILLS, klein alone): with
# the user's t2gloss LoRA (369,644,360 bytes, 0.344 GiB) klein's load lowered available RAM by 2.71 GiB against 2.09 GiB
# without it, +0.62 GiB = 1.80x the file. 2.0x the LoRA files' size (rounded up to 0.1 GiB) is added to the load need, so
# the 0.7 GiB margin over the measured fall (KLEIN_HOST_LOAD_GIB) still holds with LoRAs. The device peak with the LoRA
# stayed under KLEIN_LOAD_PEAK_GIB (18.98 GiB reserved).
LORA_HOST_FACTOR = 2.0
# An LTX render's need beside klein (the GPU lane's room check, runtime_gpu._make_room), from the card's free memory
# right before the GPU turn to the turn's peak (the length prediction, the render, the decode). #36 (ADR 0031), the
# RTX 5090, 768x448, 2-20 s, official files, no LoRA, the device-wide use every 20 ms (NVML) and 250 ms (nvidia-smi),
# 34 turns: the peak is the prompt's encoding, the same at every length. Beside an idle worker that has rendered, at
# most 6.63 GiB; a worker's cold first turn, 8.62 above the card without it (the figure + LTX_WORKER_GIB covers it);
# a worker serving the bundle that has not rendered yet (only its 0.44 GiB context), 8.18: so 8.2, for every render.
LTX_RENDER_GIB_768 = 8.2
# Sizes above 768x448, by the same method (#127): 1536x896, 20 s (the largest size at the longest length), 6 turns
# in 2 runs. The peak is in the denoising, not the encoding. Beside an idle worker that has rendered, 15.92 GiB
# (4 turns, all equal); a cold first turn, 15.98 above the card without the worker; a worker serving the bundle that
# has not rendered (only its 0.42-0.44 GiB context), 15.54-15.56. So 16.0.
LTX_RENDER_GIB_LARGE = 16.0
# The LTX worker's own device memory, counted when no worker runs yet (its CUDA context and idle allocations; the
# render figures above were measured beside an idle worker): AM M2 measured the idle worker at ~1.8 GiB beside klein;
# W18's smoke saw 0.45 GiB right after a cold start and ~2.6 GiB idle after its first render (the desktop excluded).
# 2.6 = the larger, and what it holds is at most that in W61 too (2.53, below). This is what a worker takes (a need).
LTX_WORKER_GIB = 2.6
# What the idle worker's stop gives back on the card, the other way round (a promise, so the smallest, rounded down to
# 0.1): W61's runs at no cap, 16 and 12 GiB, idle after an opening and after a continuation (768x448, official files),
# NVML's used minus the same after its process had exited: 2.527-2.533 GiB. Torch's own view of the card in another
# process changed by nothing, which is why ADR 0026 took the idle worker to hold about 0. Not measured: after a larger
# render, or a lean worker.
WORKER_STOP_GIB = 2.5
# W51 (the project owner, 2026-11-30: "allow for slower processing on small cards"; ADR 0026): where klein does not fit
# whole it loads OFFLOADED (:func:`exclusive_mode`): its parts are kept in host RAM and placed on
# the GPU layer by layer while each layer runs (W54: diffusers' standard sequential CPU offload; W51's model CPU offload
# placed whole parts), the same picture (bit for bit, measured).
# Measured on the RTX 5090 with nothing else on it (W51 run m1: the product's KleinStills over the real serve child, a
# 1344x784 keyframe edit with the user's 0.34 GiB klein LoRA fused, nvidia-smi every 0.1 s, host RAM every 0.1 s; two
# offloaded loads and two whole ones): the card's used memory over the load and the edit minus its use before the child
# started was 10.36 GiB (torch reserved 9.74, so 0.62 GiB is the child's CUDA context; whole: 19.83 GiB, torch 19.22).
# W54 (the same measurement on the official files, no LoRA; Fit and Generate traced phase by phase in the image child
# under a 12 GiB cap): whole parts kept the 7.6 GiB text encoder on the GPU while the VAE encoded a picture (Fit's canvas,
# an edit's reference) and the 7.3 GiB transformer whole through the denoising, so Fit ran out of a 12 GiB card; layer by
# layer torch reserved at most 3.01 GiB (an edit: 3.01, alloc 2.44; Fit 2.97; Generate 3.01: the VAE's decode at
# about a megapixel is the peak now), which the card's 0.1 s samples (2.32-2.54 GiB) catch only partly.
# KLEIN_OFFLOAD_PEAK (device): W60 measured it over every size the app allows, with and without its synthetic LoRA, the
# card's use minus its use before the child started (NVML every 20 ms): at most 3.85 GiB, rounded up to 0.1. Before W61:
# 3.7 (W54's 3.01 plus the 0.62 context).
# KLEIN_OFFLOAD_HOST (host RAM; W56: in the app's one memory table, ``host_memory.IMAGE_OFFLOAD_GIB``) = the fall in
# available RAM over an offloaded load and edit (W51, W54) plus the 0.7 GiB margin; the LoRA's own term
# (LORA_HOST_FACTOR) is still added on top, so the need is conservative.
KLEIN_OFFLOAD_PEAK_GIB = 3.9
KLEIN_OFFLOAD_HOST_GIB = host_memory.IMAGE_OFFLOAD_GIB
# W58: the same for a lean offloaded load, the text encoder left in its files (``host_memory.IMAGE_OFFLOAD_LEAN_GIB``).
KLEIN_LEAN_HOST_GIB = host_memory.IMAGE_OFFLOAD_LEAN_GIB
WHOLE, OFFLOAD = "whole", "offload"  # how the child loaded klein (its RESULT's ``mode``)
RESIDENT, UNLOAD = "resident", "unload"
RESULT_MARK = "RESULT "
LOG_NAME = "imagegen.log"
JOB_TIMEOUT_S = 600.0  # a ceiling on one still (load included), not an estimate
NO_KLEIN = f"No image model that can edit keyframes is installed. {detect.KLEIN_DOWNLOAD}."


# Why no edit can be made now (:class:`StillUnavailable` ``code``).
NO_IMAGE_MODEL = "no_image_model"  # no image model that can make the edit is installed
MEMORY = "memory"  # it does not fit in memory beside the render right now
# W48b2: the card's whole memory (as the measurement-only cap makes it look) is below klein's offload peak plus the
# headroom: it cannot load even with nothing else on the card, so stopping the video worker would not help.
CARD_TOO_SMALL = "card_too_small"
# ADR 0031, the owner's direction: on a card with less than this, one model at a time. The whole need of klein, the
# worker's own and the headroom; the card's whole memory decides, never what is free, so other programs cannot change it
# (a card just above still needs the live check, which they can).
SMALL_CARD_GIB = round(KLEIN_LOAD_PEAK_GIB + LTX_WORKER_GIB + HEADROOM_GIB, 1)  # 25.1


gb = host_memory.gb  # a memory figure for the page: whole GB at 10 and above, one decimal below (the app counts GiB)
short_figures = host_memory.short_figures  # both figures of a refusal


def _whole_gb(need_gib: float) -> str:
    """What the image model needs of the card, for the page ("about 6 GB"): rounded up."""
    return str(math.ceil(need_gib))


def whole_need_gib() -> float:
    """The free memory klein needs to load whole (its load peak plus the headroom): 22.5."""
    return round(KLEIN_LOAD_PEAK_GIB + HEADROOM_GIB, 1)


def offload_need_gib() -> float:
    """W51: the free memory klein needs to load offloaded (its offload peak plus the headroom): 5.4."""
    return round(KLEIN_OFFLOAD_PEAK_GIB + HEADROOM_GIB, 1)


def small_card(total_gib: Any) -> bool:
    """Whether one model at a time is the rule on a card of ``total_gib`` (its whole memory, as the cap makes it look):
    the video worker and the image model are never on it together (ADR 0031). Unreadable: small, the safe answer."""
    return not isinstance(total_gib, int | float) or total_gib < SMALL_CARD_GIB


def loads_in_parts(total_gib: Any) -> bool:
    """Whether a card of ``total_gib`` can never hold klein whole, not even alone, so it always loads offloaded (slower):
    what the status lines and the doctor say. Not :func:`small_card`: a 24 GB card is small, but may hold it whole
    alone. Not measured: False (nothing is claimed)."""
    return isinstance(total_gib, int | float) and total_gib < whole_need_gib()


def exclusive_mode(free_gib: float | None) -> str | None:
    """THE rule for klein with the card to itself (an edit with no worker running, Generate, Fit; ADR 0031), with
    ``free_gib`` free device-wide: :data:`WHOLE` when it fits, else :data:`OFFLOAD` when that fits, else None.
    Unreadable (None): :data:`OFFLOAD`, which needs the least."""
    if free_gib is None:
        return OFFLOAD
    if free_gib >= whole_need_gib():
        return WHOLE
    return OFFLOAD if free_gib >= offload_need_gib() else None


def beside_worker_mode(free_gib: float | None) -> str | None:
    """How klein loads beside the running video worker (never on a small card): :data:`WHOLE` when it fits, else None."""
    return WHOLE if free_gib is not None and free_gib >= whole_need_gib() else None


def allocator_limit_gib(free_gib: float | None) -> float:
    """What torch may reserve in klein's process, whose CUDA context it does not count: what was free before that
    context, minus the headroom and the context. Unreadable: what klein offloaded was measured to reserve, which
    needs no reading of the card (it can never take more than that peak; past it torch runs out of memory, a plain
    failure)."""
    if free_gib is None:
        return round(KLEIN_OFFLOAD_PEAK_GIB - device_memory.CUDA_CONTEXT_GIB, 2)
    return free_gib - HEADROOM_GIB - device_memory.CUDA_CONTEXT_GIB


def host_need_gib(mode: str, loras: list[dict[str, Any]]) -> float:
    """The least host RAM available klein needs to load in ``mode`` (offloaded: lean), the floor and the LoRAs' fusing
    included."""
    if mode == OFFLOAD:
        return offload_host_need_gib(loras, host_memory.LEAN)
    return round(HOST_FLOOR_GIB + KLEIN_HOST_LOAD_GIB + lora_host_gib(loras), 1)


def offload_host_need_gib(loras: list[dict[str, Any]], retention: str = host_memory.FULL) -> float:
    """W51: the host RAM available an offloaded load needs: the floor, klein's weights held in RAM and its load
    transient (:data:`KLEIN_OFFLOAD_HOST_GIB`; W58 lean: :data:`KLEIN_LEAN_HOST_GIB`) and the LoRAs' fusing
    (:func:`lora_host_gib`)."""
    weights = KLEIN_OFFLOAD_HOST_GIB if retention == host_memory.FULL else KLEIN_LEAN_HOST_GIB
    return round(HOST_FLOOR_GIB + weights + lora_host_gib(loras), 1)


def offload_retention(memory: host_memory.Memory | None, loras: list[dict[str, Any]]) -> str:
    """W58: how an offloaded klein keeps its text encoder with the computer's memory now: ``host_memory.FULL`` or
    ``LEAN`` (``host_memory.image_retention`` with the full need of these LoRAs)."""
    return host_memory.image_retention(memory, offload_host_need_gib(loras))


def card_too_small(total_gib: Any) -> bool:
    """W48b2: whether a card of ``total_gib`` (its whole memory, as the cap makes it look) is too small for klein even
    alone; W51: even offloaded (below the offload peak plus the headroom). Not measured (None): False, so the caller
    keeps its old path."""
    return isinstance(total_gib, int | float) and total_gib < offload_need_gib()


def card_too_small_text(total_gib: float) -> str:
    """The plain refusal for a card too small for the image model (no figure the user cannot act on)."""
    have, need = short_figures(total_gib, offload_need_gib(), need_as=_whole_gb)
    return (f"this graphics card has {have} GB of memory, and changing a picture with the image model needs "
            f"about {need} GB; upload a picture instead")  # fmt: skip


def vram_busy_text(free_gib: Any) -> str:
    """The plain refusal when too little of the card is free now, even for klein offloaded (what it needs at least)."""
    have, need = "has too little memory free", _whole_gb(offload_need_gib())
    if isinstance(free_gib, int | float):
        free, need = short_figures(float(free_gib), offload_need_gib(), need_as=_whole_gb)
        have = f"has {free} GB free"
    return (f"the graphics card {have}, and changing a picture with the image model needs about {need} GB free; "
            "close other programs that use the graphics card, then try again")  # fmt: skip


def host_busy_text(avail_gib: float, need_gib: float) -> str:
    """The plain refusal when the computer's memory (RAM) available is below the image model's load need."""
    have, need = short_figures(avail_gib, need_gib)
    return (f"the computer has {have} GB of memory available, and loading the image model needs "
            f"{need} GB; close other programs, then try again")  # fmt: skip


def stop_no_help_text(have_gib: float, need_gib: float, *, card: bool) -> str:
    """The plain refusal when unloading the video model could not make room either, so it stays loaded (ADR 0031):
    ``have_gib`` is what would then be there at most, on the ``card`` or in the computer's memory."""
    have, need = short_figures(have_gib, need_gib, need_as=_whole_gb if card else gb)
    if card:
        return (f"even with the video model unloaded, the graphics card would have about {have} GB free, and the "
                f"image model needs about {need} GB; close other programs that use the card, then try again")
    return (f"even with the video model unloaded, the computer would have about {have} GB of memory available, "
            f"and the image model needs {need} GB; close other programs, then try again")  # fmt: skip


CARD_UNREADABLE_TEXT = "the graphics card's free memory could not be read"


class StillUnavailable(UserError):
    """No still now (nothing loaded or a model refused to load); ``code`` is :data:`NO_IMAGE_MODEL`, :data:`MEMORY`
    or :data:`CARD_TOO_SMALL`. The message is user-facing (plain words); the figures go to the log and the record.
    ``host_short_gib`` (W57): how much host RAM a load beside the video worker lacked (its need minus what was
    available), else None: the worker may then give that back by releasing its optional parts instead of stopping
    (``GpuOwner.make_picture``)."""

    def __init__(self, code: str, message: str, figures: dict[str, Any] | None = None, *,
                 host_short_gib: float | None = None) -> None:  # fmt: skip
        super().__init__(message)
        self.code = code
        self.figures = figures or {}
        self.host_short_gib = host_short_gib


class StillFailed(RuntimeError):
    """The still job ran and failed."""


class StillStopped(UserError, StillFailed):
    """The still job failed for a reason that is known; the message is user-facing."""


CARD, HOST = "card", "host"  # which memory ran out while the image model worked (its child's RESULT ``ran_out``)
HOST_RAN_OUT = ("the computer ran out of memory (RAM plus the page file) while the image model was working; close other "
                f"programs, or let Windows size the page file ({host_memory.PAGE_FILE_SHORT}), then try again")
RAN_OUT = {HOST: HOST_RAN_OUT,
           CARD: "the graphics card ran out of memory while the image model was working; close other programs that use "
                 "it, then try again"}  # fmt: skip
EDIT_FAILED = "the image model could not make the picture; try again, and restart the app if it fails again"
APP_STOPPING = "the app is stopping"


def failed_text(error: BaseException) -> str:
    """What the page says of an edit that failed."""
    return HOST_RAN_OUT if host_memory.ran_out(error) else page_errors.page_text(error, EDIT_FAILED)


def edit_size(width: int, height: int) -> tuple[int, int]:
    """The edit's size: about :data:`EDIT_AREA` pixels with the scene's aspect, multiples of 16."""
    scale = math.sqrt(EDIT_AREA / (width * height))
    return (max(SIZE_MULTIPLE, round(width * scale / SIZE_MULTIPLE) * SIZE_MULTIPLE),
            max(SIZE_MULTIPLE, round(height * scale / SIZE_MULTIPLE) * SIZE_MULTIPLE))  # fmt: skip


def edit_prompt(clause: str, template: str = EDIT_PROMPT) -> str:
    return template.format(end=clause)


def description_clause(text: str) -> str:
    """The user's description as the edit prompt's clause (lower-case start, no final period; one line)."""
    t = " ".join((text or "").split()).strip().rstrip(".").strip()
    return t[:1].lower() + t[1:] if t else t


def ltx_render_gib(width: int, height: int) -> float:
    """What an LTX render needs on the device at this size (measured; see the module)."""
    return LTX_RENDER_GIB_768 if width * height <= 768 * 448 else LTX_RENDER_GIB_LARGE


def plan(reference: str, clause: str, seed: int, width: int, height: int, output: str,
         sample: Mapping[str, Any] | None = None, template: str = EDIT_PROMPT) -> dict[str, Any]:  # fmt: skip
    """The driver's view of one edit (the klein family recipe, no pose guide; ``sample``: the
    sampling, default the family's own; ``template``: the prompt)."""
    sample = sample or recipe.sampling(FAMILY)
    w, h = edit_size(width, height)
    return {"kind": "end_still", "seed": int(seed) % 2**63, "prompt": edit_prompt(clause, template), "width": w,
            "height": h,
            "steps": sample["steps"], "guidance": sample["guidance"], "images": [reference],
            "output": output}  # fmt: skip


def lora_host_gib(loras: list[dict[str, Any]]) -> float:
    """What fusing ``loras`` adds to klein's host load need (:data:`LORA_HOST_FACTOR`; 0 without LoRAs)."""
    total = 0
    for x in loras:
        try:
            total += os.stat(str(x["path"])).st_size
        except OSError:
            continue
    return math.ceil(LORA_HOST_FACTOR * total / 2**30 * 10) / 10 if total else 0.0


def lora_signature(loras: list[dict[str, Any]]) -> tuple[tuple[Any, ...], ...]:
    """What a fused klein was built with: each LoRA's id, file, strength and the file's size and
    modification time (a replaced file is another LoRA)."""
    out = []
    for x in loras:
        try:
            st = os.stat(str(x["path"]))
            stamp: tuple[Any, ...] = (st.st_size, st.st_mtime_ns)
        except OSError:
            stamp = (None, None)
        out.append((x["id"], str(x["path"]), float(x["strength"]), *stamp))
    return tuple(out)


def recipe_summary() -> dict[str, Any]:
    fam = recipe.FAMILY_RECIPES[FAMILY]
    return {"id": RECIPE_ID, "family": FAMILY, "steps": fam.steps, "guidance": fam.guidance, "edit_area": EDIT_AREA,
            "prompt": EDIT_PROMPT}  # fmt: skip


def host_available_gib() -> float | None:
    """Available physical memory now (Windows), else None."""
    if sys.platform != "win32":
        return None
    import ctypes

    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "avail", "pt", "pa", "vt", "va", "ext")]  # fmt: skip

    status = _Status()
    status.dwLength = ctypes.sizeof(_Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.avail / 2**30


def card_total_gib() -> float | None:
    """W51: the card's whole memory (GiB) as nvidia-smi counts it and the measurement-only cap makes it look, or None
    when it cannot be read (:func:`small_card` and the status lines)."""
    try:
        cap = vram_cap.cap_gib()
    except vram_cap.VramCapError:
        cap = None
    card = vram_cap.read_card(cap)
    return None if card is None else card.total_gib


def choose_for(found: detect.ImageModels, picks: Mapping[str, str]) -> tuple[detect.Chosen | None, str]:
    """The first klein found (override models first; the image-model pick is the starting images') and its
    LoRAs on for the use *Keyframe edits* (``detect.STILLS``), or None and why there is none."""
    picks = {k: v for k, v in picks.items() if k != detect.IMAGE_MODEL_PICK}
    chosen = found.choose(picks, detect.STILLS)
    if chosen is not None:
        return chosen, f"{detect.FAMILIES[FAMILY].label} ({chosen.model.id}) makes the keyframe edits."
    return None, NO_KLEIN


@dataclass(frozen=True)
class StillJob:
    job_id: str
    reference: str  # the picture edited (verified by the caller)
    clause: str  # what the edit shows (the user's description as a clause)
    seed: int
    width: int  # the scene's render size
    height: int
    work_dir: Path  # where the job file, events and the raw output go (emptied by the caller)
    template: str = KEYFRAME_PROMPT  # the edit prompt (W41: the keyframe edit's)
    # W87: the actors whose picture LoRAs the edit fuses (``actor_loras.CastMember``s); None: the maker's ``cast``
    # (the scene's reference-set cast now); #28: an edit for the next new scene, the seed panel's cast (none: ()).
    cast: Sequence[Any] | None = None


@dataclass
class StillOutcome:
    output: Path | None  # the raw edit (klein's size); None for a preload
    residency: str  # RESIDENT | UNLOAD
    seconds: float | None  # the edit itself
    load_s: float  # 0 when klein was already resident
    wall_s: float
    model: dict[str, Any]
    figures: dict[str, Any] = field(default_factory=dict)  # memory and fit figures
    loras: list[dict[str, Any]] = field(default_factory=list)  # the LoRAs fused (recipe.lora_record)
    loras_skipped: list[dict[str, str]] = field(default_factory=list)  # ... and klein's LoRAs not used, why
    sampling: dict[str, Any] = field(default_factory=dict)  # ... the steps / guidance and their source
    triggers: dict[str, Any] | None = None  # W87: the picture LoRAs' triggers put in the prompt (None: none)


def default_python(settings: Any) -> Path:
    return Path(settings.venv_dir) / "Scripts" / "python.exe"


class KleinStills:
    """The end-still maker: a ``serve`` driver child, resident or one per still (see the module)."""

    def __init__(self, settings: Any, *, spawn: Callable[..., Any] = ManagedChild,
                 scan: Callable[[Any], detect.ImageModels] | None = None, python: Path | None = None,
                 host_available: Callable[[], float | None] = host_available_gib,
                 timeout_s: float = JOB_TIMEOUT_S, picks: Callable[[], Mapping[str, str]] | None = None,
                 card_total: Callable[[], float | None] = card_total_gib,
                 cast: Callable[[], Sequence[Any]] | None = None) -> None:  # fmt: skip
        self.settings = settings
        self._picks = picks or (lambda: {})  # the user's image picks (jobs.image_picks)
        # W87: the cast of the scene's reference set now (``actor_loras.CastMember``s): whose picture LoRAs an edit in
        # the scene and the early load fuse. Called outside this maker's locks (it reads the scene).
        self._cast: Callable[[], Sequence[Any]] = cast or (lambda: ())
        self._fused: tuple[tuple[Any, ...], ...] | None = None  # the LoRA set the running child fused
        self._mode: str | None = None  # W51: how the running child loaded klein (WHOLE | OFFLOAD)
        self._retention: str | None = None  # W58: how an offloaded one keeps its text encoder (full | lean)
        self._card_total = card_total
        self._card: float | None = None  # the card's whole memory once it has been read (it does not change)
        self._spawn = spawn
        self._scan = scan or detect.installed  # the first klein found (override models first)
        self._python = python
        self._host_available = host_available
        self.timeout_s = timeout_s
        self._lock = threading.RLock()
        # The app's close (:meth:`close`) and a child's start exclude each other with this one (a leaf, held only while
        # a child is created): the close sees every child started, and none starts after it. ``_lock`` is held by an
        # edit while it waits for its result, so the close never takes that one first.
        self._starting = threading.Lock()
        self._closing = False
        self._child: Any = None
        self._ending = False  # ADR 0031: the child is to go (its exit not confirmed yet): never used again
        self._lines: queue.Queue[str | None] | None = None
        self.last: dict[str, Any] | None = None  # the last still's mode and figures (diagnostics)
        self.released: str | None = None  # why klein was last released

    # -- what is installed --------------------------------------------------------------------------

    def selection(self, cast: Sequence[Any] | None = None) -> tuple[detect.Chosen | None, str]:
        """The first klein found and its LoRAs on for hold stills (:func:`choose_for`), or None and why; W87: with the
        picture LoRAs of ``cast`` (None: the scene's cast now, :attr:`_cast`), ``actor_loras.with_cast``, each with its
        SHA-256 (#74)."""
        picks = self._picks() or {}
        chosen, note = choose_for(self._scan(self.settings), picks)
        members = list(self._cast() if cast is None else cast)
        if chosen is None or not any(getattr(m, "lora_id", None) for m in members):
            return chosen, note
        from i_am_the_director_now.models.overrides import disabled_slots

        trained = Path(self.settings.trained_picture_lora_dir)
        return actor_loras.with_cast(chosen, trained, members, picks, disabled_slots(),
                                     actor_loras.hash_cache(self.settings)), note  # fmt: skip

    def model(self) -> tuple[detect.ImageModel | None, str]:
        chosen, note = self.selection(())
        return (None if chosen is None else chosen.model), note

    def view(self) -> dict[str, Any]:
        chosen, note = self.selection(())
        model = None if chosen is None else chosen.model
        with self._lock:
            resident = self._alive()
            offloaded = resident and self._mode == OFFLOAD
            retention = self._retention if offloaded else None
        return {"available": model is not None, "note": note,
                "model": None if model is None else {"id": model.id, "family": model.family, "revision": model.revision},
                "loras": [] if chosen is None else [x.id for x in chosen.applied],
                "resident": resident, "offloaded": offloaded, "retention": retention, "last": self.last,
                "released": self.released}  # fmt: skip

    # -- the child --------------------------------------------------------------------------------

    def _alive(self) -> bool:
        return self._child is not None and not self._ending and self._child.poll() is None

    def process_left(self) -> bool:
        """Whether a process of the image model may be there, loaded or not (``resident`` says whether it is usable)."""
        child = self._child
        return child is not None and not child.gone()

    def _start(self) -> None:
        python = self._python or default_python(self.settings)
        env = child_environment(drop_names=("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"),
                                extra={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})  # fmt: skip
        logs = Path(self.settings.logs_dir)
        logs.mkdir(parents=True, exist_ok=True)
        with self._starting:
            if self._closing:
                raise StillStopped(APP_STOPPING)
            child = self._spawn([str(python), "-I", "-m", "i_am_the_director_now.imagegen.driver", "serve"], env=env,
                                cwd=logs, log_file=logs / LOG_NAME, protocol_pipes=True)  # fmt: skip
            lines: queue.Queue[str | None] = queue.Queue()

            def read() -> None:
                try:
                    for raw in child.stdout:
                        lines.put(raw.decode("utf-8", "replace").rstrip("\r\n"))
                except (OSError, ValueError):
                    pass
                finally:
                    lines.put(None)

            threading.Thread(target=read, name="end-still-reader", daemon=True).start()
            self._child, self._lines = child, lines

    def _stop(self, reason: str) -> None:
        """Unload klein. Its process is forgotten only once its exit is confirmed (ADR 0031): until then it is never
        used again (:meth:`process_left`), and the next stop tries again, without asking it first. Never raises."""
        child, again = self._child, self._ending
        self._lines = self._fused = self._mode = self._retention = None
        if child is None:
            return
        self._ending = True
        try:
            if not again and child.poll() is None:
                child.stdin.write(b"EXIT\n")
                child.stdin.flush()
                child.wait(30.0)  # its own exit (a ceiling, not an estimate)
        except Exception:  # noqa: BLE001 - killed below either way
            pass
        if not end_confirmed(child):
            return
        self._child, self._ending = None, False
        self.released = reason
        _log.info("end-still model released: %s", reason)

    def resident(self) -> bool:
        """Whether klein is loaded now (the GPU hand-off reports what it released)."""
        with self._lock:
            return self._alive()

    def offloaded(self) -> bool:
        """W51: whether klein is loaded now offloaded: resident means its weights are kept in host RAM between edits
        (the GPU holds only the child's CUDA context), so the GPU hand-off releases it before a video worker starts."""
        with self._lock:
            return self._alive() and self._mode == OFFLOAD

    def _card_memory(self) -> float | None:
        """The card's whole memory, read until it can be (no lock: an edit holds it while it loads and renders)."""
        if self._card is None:
            self._card = self._card_total()
        return self._card

    def small_card(self) -> bool:
        """Whether one model at a time is the rule on this card (:func:`small_card`)."""
        return small_card(self._card_memory())

    def loads_in_parts(self) -> bool:
        """W51: whether this card can never hold klein whole, so an edit always takes longer (the status lines)."""
        return loads_in_parts(self._card_memory())

    def shortfall(self, free_gib: float | None, avail_gib: float | None) -> StillUnavailable | None:
        """ADR 0031, before the video worker stops for an edit: why klein could not load by :func:`exclusive_mode` even
        with ``free_gib`` free on the card and ``avail_gib`` of RAM available (what there would be without the worker;
        None: unreadable, unchecked), or None when it could. Each way counts with its own needs: whole needs less RAM
        than offloaded."""
        chosen, note = self.selection()
        if chosen is None:
            return StillUnavailable(NO_IMAGE_MODEL, note)
        total = self._card_memory()
        if card_too_small(total):
            return StillUnavailable(CARD_TOO_SMALL, card_too_small_text(float(total)))  # type: ignore[arg-type]
        figures = {"card_without_worker_gib": free_gib, "ram_without_worker_gib": avail_gib}
        mode = exclusive_mode(free_gib)
        if mode is None:
            assert free_gib is not None
            return StillUnavailable(MEMORY, stop_no_help_text(free_gib, offload_need_gib(), card=True), figures)
        need = host_need_gib(mode, recipe.job_loras(chosen))
        if avail_gib is not None and avail_gib < need:
            return StillUnavailable(MEMORY, stop_no_help_text(avail_gib, need, card=False), figures)
        return None

    def release(self, reason: str) -> None:
        """Unload klein (scene ended, holds off, the GPU is needed elsewhere, the app stops)."""
        with self._lock:
            if self._child is not None:
                self._stop(reason)

    def _result(self) -> dict[str, Any]:
        assert self._lines is not None
        deadline = time.monotonic() + self.timeout_s
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise StillFailed(f"the image model gave no result within {self.timeout_s:.0f} s")
            try:
                line = self._lines.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                if self._closing:  # :meth:`close` ended it
                    raise StillStopped(APP_STOPPING)
                code = self._child.wait(10.0) if self._child is not None else None
                if host_memory.exit_ran_out(code):
                    _log.warning("the image model stopped (exit %s)", describe_exit_code(code))
                    raise StillStopped(HOST_RAN_OUT)
                raise StillFailed(f"the image model stopped (exit {describe_exit_code(code)}); see logs\\{LOG_NAME}")
            if line.startswith(RESULT_MARK):
                return json.loads(line[len(RESULT_MARK):])

    # -- one still --------------------------------------------------------------------------------

    def make(self, job: StillJob, *, keep_resident: bool, exclusive: bool = False) -> StillOutcome:
        """Make ``job``'s end still (raises :class:`StillUnavailable` / :class:`StillFailed`). ``exclusive``: no video
        worker runs, so a klein that is not loaded yet loads by :func:`exclusive_mode`; else only whole, beside it."""

        chosen, note = self.selection(job.cast)
        if chosen is None:
            raise StillUnavailable(NO_IMAGE_MODEL, note)
        with self._lock:
            output = job.work_dir / "edit.png"
            sample = recipe.sampling(FAMILY)
            view = plan(job.reference, job.clause, job.seed, job.width, job.height, str(output), sample, job.template)
            view["prompt"], triggers = actor_loras.with_triggers(view["prompt"], chosen.cast)  # W87: the finished prompt
            outcome = self._run(chosen, [view], job.width, job.height, job.work_dir, keep_resident, exclusive)
            outcome.output = output
            outcome.triggers = triggers
            if not output.is_file():
                raise StillFailed("the image model reported a still but wrote none")
            return outcome

    def preload(self, width: int, height: int, work_dir: Path, *, cast: Sequence[Any] | None = None) -> StillOutcome:
        """Load klein now without an edit (a scene's Hold switch turned on while the GPU is idle), with
        the same memory checks (beside the worker: only whole) and residency rule as a still for a scene of ``width`` x
        ``height``; it stays resident only when that rule allows. Already resident: nothing to do. Raises :class:`StillUnavailable` /
        :class:`StillFailed`. ``cast`` (#28): whose picture LoRAs it fuses, as :attr:`StillJob.cast` (None: the scene's
        cast now; the next new scene's early load: the seed panel's)."""

        chosen, note = self.selection(cast)
        if chosen is None:
            raise StillUnavailable(NO_IMAGE_MODEL, note)
        model = chosen.model
        with self._lock:
            loras = recipe.job_loras(chosen)
            if self._alive() and self._fused == lora_signature(loras):
                return StillOutcome(None, RESIDENT, None, 0.0, 0.0,
                                    {k: model.to_json().get(k) for k in ("id", "family", "revision", "layout")},
                                    {"was_resident": True}, recipe.lora_record(loras), recipe.skipped_record(chosen))  # fmt: skip
            outcome = self._run(chosen, [], width, height, work_dir, True)
            self.last = {**(self.last or {}), "preload": True}
            return outcome

    def _run(self, chosen: detect.Chosen, views: list[dict[str, Any]], width: int, height: int, work_dir: Path,
             keep_resident: bool, exclusive: bool = False) -> StillOutcome:  # fmt: skip
        """One driver job (its views; none for a preload) under the memory checks and the residency rule; call with
        the lock held. A resident klein fused with another LoRA set is stopped first and loaded again."""

        model = chosen.model
        loras = recipe.job_loras(chosen)
        signature = lora_signature(loras)
        sample = recipe.sampling(FAMILY)
        started = time.perf_counter()
        loaded = self._alive()
        if self._child is not None and not loaded:
            self._stop("the image model had exited")
        if loaded and self._fused != signature:
            self._stop("the LoRAs on for keyframe edits changed: klein is loaded again with them")
            loaded = False
        if not loaded and self._child is not None:
            raise StillStopped(NOT_LOADED_AGAIN)
        avail = self._host_available()
        need = round(HOST_FLOOR_GIB + (0.0 if loaded else KLEIN_HOST_LOAD_GIB + lora_host_gib(loras)), 1)
        figures: dict[str, Any] = {"host_avail_gib": None if avail is None else round(avail, 2),
                                   "host_need_gib": need, "was_resident": loaded}  # fmt: skip
        if avail is not None and avail < need:
            if not loaded and self.loads_in_parts():
                # W58: too little even for the child to start; on this card it would load offloaded, so the refusal
                # states what that needs at least: lean.
                figures["host_need_gib"] = need = host_need_gib(OFFLOAD, loras)
            _log.info("klein not loaded: host RAM %.1f GiB available, %.1f GiB needed", avail, need)
            raise StillUnavailable(MEMORY, host_busy_text(avail, need), figures, host_short_gib=need - avail)
        work_dir.mkdir(parents=True, exist_ok=True)
        body = {"family": FAMILY, "model": model.to_json(), "loras": loras, "views": views,
                "use": detect.STILLS, "loras_skipped": recipe.skipped_record(chosen),
                "fit": {**({"exclusive": True} if exclusive else {}),
                        **({"vram_cap_gib": cap} if (cap := vram_cap.cap_gib()) is not None else {})},
                "recipe": recipe_summary()}  # fmt: skip
        path = work_dir / "job.json"
        path.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
        if not loaded:
            self._start()
            self._fused = signature
        try:
            self._child.stdin.write((str(path) + "\n").encode("utf-8"))
            self._child.stdin.flush()
            result = self._result()
        except Exception as exc:
            self._stop("the still job failed")
            if isinstance(exc, StillFailed):
                raise
            raise StillFailed(f"{type(exc).__name__}: {exc}"[:500]) from exc
        figures.update({k: result.get(k) for k in ("free_gib_before", "total_gib", "cap_gib", "idle", "fused_lora_weights",
                                                   "mode", "retention", "host_short", "card_unreadable")
                        if result.get(k) is not None})  # fmt: skip
        for key in ("free_gib_before", "total_gib"):  # for the record; what decides below is what the child read
            if key in figures:
                figures[key] = round(figures[key], 2)
        total = result.get("total_gib")
        if isinstance(total, int | float):
            self._card = float(total)  # the child's own reading of the card
        if result.get("no_fit"):
            short = result.get("host_short")
            if isinstance(short, dict):  # W51: an offloaded load needs klein's weights in host RAM
                self._stop("it does not fit in the computer's memory")
                _log.info("klein not loaded offloaded (%s): host RAM %s GiB available, %s GiB needed",
                          result.get("retention"), short.get("avail_gib"), short.get("need_gib"))  # fmt: skip
                raise StillUnavailable(MEMORY, host_busy_text(float(short["avail_gib"]), float(short["need_gib"])),
                                       figures)  # fmt: skip
            self._stop("it does not fit on the device")
            if result.get("card_unreadable"):  # beside the worker: the owner stops it, and klein loads offloaded
                raise StillUnavailable(MEMORY, CARD_UNREADABLE_TEXT, figures)
            _log.info("klein not loaded: VRAM %s GiB free of %s GiB, klein needs %s + %s GiB headroom (offloaded %s)",
                      result.get("free_gib_before"), total, KLEIN_LOAD_PEAK_GIB, HEADROOM_GIB,
                      KLEIN_OFFLOAD_PEAK_GIB)  # fmt: skip
            if card_too_small(total):  # W48b2: not even on an empty card (W51: not even offloaded)
                raise StillUnavailable(CARD_TOO_SMALL, card_too_small_text(float(total)), figures)
            # Beside the worker (a larger card): whether its stop could make room is the GPU owner's check
            # (:meth:`shortfall`, ADR 0031). With the card to itself even klein offloaded does not fit: refused.
            raise StillUnavailable(MEMORY, vram_busy_text(result.get("free_gib_before")), figures)
        if not result.get("ok"):
            self._stop("the still job failed")
            error = str(result.get("error") or "the image model reported no image")[:500]
            if result.get("ran_out") in RAN_OUT:
                _log.warning("the still job failed: %s", error)
                raise StillStopped(RAN_OUT[result["ran_out"]])
            if isinstance(result.get("refused"), str) and result["refused"].strip():  # the model names other code
                _log.warning("the still job was refused: %s", error)
                raise StillStopped(f"the image model was not loaded: {result['refused']}")
            raise StillFailed(error)
        if not loaded:
            self._mode = OFFLOAD if result.get("mode") == OFFLOAD else WHOLE
            if self._mode == OFFLOAD:
                self._retention = result.get("retention") or host_memory.FULL
                _log.info("klein loaded offloaded, %s (host RAM %s GiB available before it)", self._retention,
                          figures["host_avail_gib"])  # fmt: skip
        if self._mode == OFFLOAD:  # W58: also for a resident one, whose child names them only at its load
            figures.update(mode=OFFLOAD, retention=self._retention)
        idle_free = (result.get("idle") or {}).get("free_gib")
        figures["idle_free_gib"] = idle_free  # what the device had left with klein idle (the lane decides on room)
        residency = RESIDENT if keep_resident else UNLOAD
        if residency == UNLOAD:
            self._stop("unload after each still")
        outcome = StillOutcome(None, residency, result.get("seconds"), float(result.get("load_s") or 0.0),
                               round(time.perf_counter() - started, 2),
                               {k: model.to_json().get(k) for k in ("id", "family", "revision", "layout")},
                               figures, recipe.lora_record(loras), recipe.skipped_record(chosen),
                               {k: sample[k] for k in ("steps", "guidance", "source")})  # fmt: skip
        self.last = {"residency": residency, "wall_s": outcome.wall_s, "load_s": outcome.load_s,
                     "seconds": outcome.seconds, **figures}  # fmt: skip
        return outcome

    def close(self) -> None:
        """The app is stopping: from now on no process starts, and klein is released as at any release (its exit
        confirmed, else it is kept). An edit or a preload in progress holds the lock while it waits for its result (up
        to ``timeout_s``): then its process's tree is ended first, without that lock, so it stops waiting and fails."""
        with self._starting:
            self._closing = True
            child = self._child
        if self._lock.acquire(blocking=False):  # nothing in progress: one release, as before
            try:
                self.release(APP_STOPPING)
            finally:
                self._lock.release()
            return
        if child is not None:
            end_confirmed(child)
        self.release(APP_STOPPING)


def clear(work_dir: Path) -> None:
    shutil.rmtree(work_dir, ignore_errors=True)
