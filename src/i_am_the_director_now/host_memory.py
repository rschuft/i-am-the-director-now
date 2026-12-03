"""The computer's memory: what each part of the app needs of it (measured, one table), and what the computer has now.

Windows bounds every part of the app twice (post-S13 W56, ADR 0027):

* **Physical RAM available** (``GlobalMemoryStatusEx`` ``ullAvailPhys``). Memory a part page-locks (the video worker's
  retained weights) must stay resident: when too little RAM is available, Windows refuses to page-lock it.
* **Commit** (``ullTotalPageFile`` is the limit: RAM plus the page file; the charge is limit minus ``ullAvailPageFile``).
  Every private or page-file-backed allocation is charged to it, and on Windows (WDDM) every CUDA allocation of a process
  is charged to it 1:1 as well, with no RAM behind it (W55: a 4 GiB device allocation raised the process's private
  bytes and the system commit by 4.0 GiB and available RAM not at all). At the limit, allocations fail everywhere.

The figures are GiB. Each need was measured on the reference PC (RTX 5090, 61.6 GiB RAM, a 100.6 GiB commit limit)
with ``tests/windows_gpu/memwatch.py`` sampling the system and every process of the run once per second; the worker's
log lines (``mem ...``: working set, private bytes, available RAM, commit, ``retained_pinned``) give the same figures
from inside the worker. A need that a check compares with the computer's memory is the largest measured value plus
0.7 GiB (the margin the image model's host need has used since the hold measurement HR), rounded up to 0.1 GiB; a check
also keeps :data:`HOST_FLOOR_GIB` free on both quantities.

Who uses the table: the GPU owner's check before the video worker fills its weights
(``application/runtime_gpu.py`` ``GpuOwner.check_video_memory``, which also chooses whether the worker keeps all its
parts or runs lean, W57, ADR 0028) and its release of a full worker's optional parts before a stop
(``GpuOwner.release_parts``), its check that stopping the worker can make room for the image model
(``GpuOwner.make_picture``, ADR 0031), the image model's host-RAM checks and its choice to keep its text encoder or not (``imagegen/still.py``, whose names alias
the figures here, W58, ADR 0029) and the doctor's ``ram`` and ``commit`` checks.
Beside the standard library it imports only the user errors' base class: the app process, the doctor and the
worker client import it.
"""

from __future__ import annotations

import ctypes
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal

from i_am_the_director_now.domain.user_error import UserError

GIB = float(1 << 30)

# The project's rule: available RAM never goes below this while the app loads a model (the 6 GiB free-RAM floor of the
# GPU runs' memory guard). The video worker's check keeps the same amount of commit free too, so the rest of the
# computer can still allocate.
HOST_FLOOR_GIB = 6.0
# The margin added to a measured need before a check compares it (see the module).
MARGIN_GIB = 0.7


@dataclass(frozen=True)
class Need:
    """What one part of the app takes of the computer's memory at its measured peak (GiB): physical RAM available
    (``ram_gib``) and commit (``commit_gib``)."""

    ram_gib: float
    commit_gib: float


def with_margin(measured_gib: float) -> float:
    """A measured need plus :data:`MARGIN_GIB`, rounded up to 0.1 GiB."""
    return math.ceil(round((measured_gib + MARGIN_GIB) * 10, 6)) / 10


# --- the video worker (LTX-2.5) ----------------------------------------------------------------------------------
# The two transformer files the worker can load (the picked file's weight format decides: a format that keeps layers
# 4-bit is NVFP4, every other one the default FP8 path).
FP8, NVFP4 = "fp8", "nvfp4"
VIDEO_MODES = (FP8, NVFP4)
# W57 (ADR 0028): what the worker keeps page-locked between uses. FULL: every part but the text encoder (fastest, as
# before); LEAN: the transformer only, the other parts read from their files each time a render uses them.
FULL, LEAN = "full", "lean"
RETENTIONS = (FULL, LEAN)
# What the worker holds page-locked in host RAM once its first render filled it (the worker log's ``retained_pinned``
# after the first render): FP8 26.60 GiB = the transformer 18.12 + the embeddings processor 5.91 + the video encoder 0.59
# + the spatial upscaler 0.92 + the video and audio decoders 1.06 (W54 run new-u, official files); NVFP4 20.00 GiB (the
# transformer kept 4-bit, 11.51; W55 run nvfp4). A worker stops (a model switch) only by exiting, so this is what its
# stop gives back at least.
VIDEO_RETAINED_GIB = {FP8: 26.60, NVFP4: 20.00}
# The worker's whole need from no worker to its peak: its start, the RAM fill of its first render, and the text
# encoder's per-prompt pass (the 22.18 GiB Gemma file streamed through the file cache; the worker's peak working set,
# 31.18 GiB FP8, is during that pass on a warm worker). Measured from the last sample before the worker started to the
# lowest available RAM and the highest commit while it ran with no image-model child beside it, over an opening and a
# continuation at 768x448, 5 s each (the director loaded):
#   FP8, official files: available RAM fell 30.25 GiB (W54 new-u), 30.88 (new-c12), 29.60 (new-c16), 29.20 and 31.71
#   (W56 new, new2), 29.39 and 31.92 (W57 full1, full2: two more continuations, one with the same words); commit rose
#   40.06 GiB (new-u), 40.59 (W56 new2), 40.05 and 41.94 (W57 full1, full2; under the measurement-only VRAM caps of 12
#   and 16 GiB 36.21 and 36.03: card memory is commit).
#   NVFP4 (the official file): available RAM fell 23.52 GiB, commit rose 32.46 (W55 nvfp4).
# Before W56 the worker's start also mapped the transformer and the text encoder copy-on-write for an instant (78.4 GiB of
# commit; ``inference/ltx_adapter.py`` ``install_windows_metadata_shim`` reads their headers instead); W56 new caught it
# in one sample, which is why its commit rise (42.64) is not used.
# A larger or longer render can reserve more card memory, which is commit too; these figures do not cover that (the margin
# and the floor are what is left for it). W64 measured one, once: a 20 s opening at 1536x896 (FP8, official files, no
# LoRA, the director not loaded, under a 30.3 GiB VRAM cap). Available RAM fell 29.96 GiB, within this table's 32.7;
# commit rose 46.69, above its 42.7 and under the 48.7 the check requires, so it would use 4.0 of that check's 6 GiB
# floor. The figures and the check are deliberately unchanged.
VIDEO_WORKER = {
    FP8: Need(ram_gib=with_margin(31.92), commit_gib=with_margin(41.94)),  # 32.7, 42.7
    NVFP4: Need(ram_gib=with_margin(23.52), commit_gib=with_margin(32.46)),  # 24.3, 33.2
}
# W57 (ADR 0028), the lean worker (``inference/recipe.py`` ``RETENTION_LEAN``): it keeps only the transformer
# page-locked, and reads the embeddings processor, the video encoder, the upscaler and the decoders from their files when
# a render uses them (the same video, bit for bit). Measured as above (official files, 768x448, 5 s: an opening, two
# continuations with new words and one with the same words), the lean way chosen through an injected memory reading of a
# 32 GiB PC (W57 lean1, lean2, nvfp4lean1) or by the worker's own switch (leancall1):
#   retained_pinned after each render: FP8 18.11 GiB, NVFP4 11.51 (the transformer alone), so a release gives back 8.49.
#   FP8: available RAM fell 23.25 GiB (lean1), 23.40 (lean2) and 16.45 (leancall1); commit rose 32.00, 32.23 and 28.29;
#   the worker's peak working set 22.62-22.71 GiB (31.14-31.16 full).
#   NVFP4: available RAM fell 16.74 GiB, commit rose 28.09 (nvfp4lean1; peak working set 16.03).
VIDEO_RETAINED_LEAN_GIB = {FP8: 18.11, NVFP4: 11.51}
VIDEO_WORKER_LEAN = {
    FP8: Need(ram_gib=with_margin(23.40), commit_gib=with_margin(32.23)),  # 24.1, 33.0
    NVFP4: Need(ram_gib=with_margin(16.74), commit_gib=with_margin(28.09)),  # 17.5, 28.8
}
# What lean costs per segment, whole seconds rounded up (the doctor says so), the worker's total time of the same render
# lean minus full (W57, FP8: lean1 against full1, lean2 against full2): a render whose words the worker encoded before re-reads the
# video encoder, the upscaler and the decoders, +0.47 to +0.70 s (12.50-12.56 s against 11.86-12.03); a render with new
# words also the embeddings processor, +3.50 to +6.03 s (31.12-31.92 s against 25.19-28.42; 8.4 s more in leancall1,
# measured while Windows' Disk Cleanup ran).
LEAN_RENDER_S = 1
LEAN_PROMPT_S = 6
# What a full worker gives back when it drops those parts (the release before a stop, ``GpuOwner.release_parts``).
VIDEO_PARTS_GIB = {mode: round(VIDEO_RETAINED_GIB[mode] - VIDEO_RETAINED_LEAN_GIB[mode], 2) for mode in VIDEO_MODES}


def retained_gib(mode: str, retention: str = FULL) -> float:
    """What a worker in ``mode`` keeps page-locked once it rendered, full or lean (what its stop gives back at least)."""
    return (VIDEO_RETAINED_GIB if retention == FULL else VIDEO_RETAINED_LEAN_GIB)[mode]

# --- the director (llama.cpp, CPU) -------------------------------------------------------------------------------
# Measured from the run's start to the last sample before the video worker started (the director loaded and idle):
# available RAM fell 3.57 GiB (W54 new-u) and 3.06 (W55 nvfp4); commit rose 2.72 and 2.76. The run's
# start is before the app's own process, so the figures include it: without the director somewhat less comes back. Not
# checked by the app; below RAM_DIRECTOR_GIB the director is loaded only when something needs it (W59).
DIRECTOR = Need(ram_gib=3.6, commit_gib=2.8)

# --- the image model (FLUX.2 [klein] 4B, a child process) ----------------------------------------------------------
# IMAGE_LOAD (host RAM, a whole load): the hold measurement (HR) measured klein's load in the product beside the
# resident LTX worker (official default bundle) and the director at 50 ms: available RAM fell by 7.62-8.28 GiB over
# 4 loads (klein child working set peak 8.2-8.4 GiB: its single 7.2 GiB transformer file mapped while it loads), from
# 15.5-16.5 GiB; HR set 9.0 = the largest fall + 0.7 GiB. Loads klein's transformer and text encoder by
# positional per-tensor reads (imagegen/driver.py load_positional: nothing mapped): beside the resident worker and
# the director (run W1-H) available RAM fell by 2.17-2.20 GiB over 4 loads and a preload (child working
# set peak 1.6-2.1 GiB), and klein alone fell 1.27-1.75 GiB against the mapped loader's 7.12-8.30 (W1-K, the same
# PNG bytes). 3.0 = the largest in-situ fall (2.20) + 0.7 GiB, rounded up to 0.1: a load needs 9.0 GiB available
# instead of 15.0, and the 6 GiB floor still holds through it. (``imagegen/still.py`` ``KLEIN_HOST_LOAD_GIB``.)
# A GGUF transformer (ADR 0035, its blocks decoded chunk by chunk onto the card; #96, klein alone, sampled every 50 ms):
# available RAM fell 1.50 and 2.15 GiB over the load (an edit, Generate; child working set peak 1.68 GiB) against 1.27
# with the official folder in the same runs: within 3.0 (2.15 + 0.7 = 2.85). Not measured beside the resident worker.
# A safetensors single file (``from_single_file``) has no measurement.
IMAGE_LOAD_GIB = 3.0
# IMAGE_OFFLOAD (host RAM, an offloaded load, W51/W54): the fall in available RAM over the load and the edit, W51
# 16.97-17.12 GiB (klein's weights held in RAM; W54 layer by layer 16.95-16.98), plus the 0.7 GiB margin, rounded up to
# 0.1; the LoRAs' own term (``still.LORA_HOST_FACTOR``) is still added on top, so the need is conservative.
# (``imagegen/still.py`` ``KLEIN_OFFLOAD_HOST_GIB``.)
IMAGE_OFFLOAD_GIB = 17.9
# IMAGE_OFFLOAD_LEAN (host RAM, a lean offloaded load, W58, ADR 0029: the text encoder stays in its files): the fall in
# available RAM (sampled every 20 ms) from before the child's start over the load and four edits (the same words again,
# new words), 9.51, 9.61 and 9.87 GiB (W58 m2, m1; with a LoRA fused 9.50; the full way in the same runs 16.81-16.99);
# Generate 9.43 and Fit 9.60 (img-lean1); beside the idle video worker 9.11-9.23 (e2e-c12, e2e-c16, e2e-c20). One more
# run's 10.53 is not used: another program took 1 GiB meanwhile (available RAM was 0.99 GiB lower after the child ended).
# New words on a resident lean model took 0.1 GiB more for a moment. The text encoder loaded whole and dropped before the
# transformer (probe1) lowered it by 11.45 GiB: the freed memory stayed in the process (9.26 GiB before and after).
# (``imagegen/still.py`` ``KLEIN_LEAN_HOST_GIB``.)
IMAGE_OFFLOAD_LEAN_GIB = with_margin(9.87)  # 10.6
# The image child's commit at its peak (its private bytes: its card memory and its host memory): whole 20.81 GiB for an
# edit, 24.39 for Generate (W54 new-u), offloaded 25.22-26.22 (W54 new-c12, new-c16: its weights in RAM) and 27.20 (W58
# m1), offloaded lean 16.18-17.20 (W58 img-lean1, e2e-c12). Stated for the budget; the image model's own checks read the
# card and RAM.
IMAGE_WHOLE_COMMIT_GIB = 24.4
IMAGE_OFFLOAD_COMMIT_GIB = 27.2
IMAGE_OFFLOAD_LEAN_COMMIT_GIB = 17.2

# --- the whole app, and what the doctor checks ---------------------------------------------------------------------
# The app's peak (W54 new-u: an opening, an end-picture edit with the image model whole beside the resident worker, a
# continuation, Generate and Fit, the director loaded): available RAM fell 33.82 GiB from the run's start (49.99) to its
# lowest (16.17, the continuation's text-encoder pass); commit rose 60.27 GiB from 15.60 to 75.86 (the continuation
# starting while the image child, 24.39 GiB, was still exiting: the two models' commit at once).
APP_PEAK = Need(ram_gib=33.8, commit_gib=60.3)
# What Windows and the PC's other programs held before the app started on the reference PC: 61.55 GiB of RAM minus
# 49.99 / 49.30 / 51.61 GiB available (W54 new-u, W55 nvfp4, W54 new-c12) = 11.6-12.3 in use; commit 15.60 / 16.55 /
# 13.94 GiB.
SYSTEM = Need(ram_gib=12.3, commit_gib=16.6)
# The doctor's thresholds: what the app reaches at its peak beside what Windows held, plus the floor.
RAM_RECOMMENDED_GIB = round(SYSTEM.ram_gib + APP_PEAK.ram_gib + HOST_FLOOR_GIB, 1)  # 52.1
COMMIT_RECOMMENDED_GIB = round(SYSTEM.commit_gib + APP_PEAK.commit_gib + HOST_FLOOR_GIB, 1)  # 82.9


def _ram_beside_director(mode: str) -> float:
    """W59 (ADR 0030), derived, not measured on PCs this small: the total RAM at which the lean video worker in ``mode``
    still loads (its check, :func:`video_need`: the worker's need plus the floor) beside Windows and the director.
    Nothing is counted twice: the director's figure is the fall from the run's start to just before the worker started,
    the worker's the fall from then on. The image model is not in it."""
    return round(SYSTEM.ram_gib + HOST_FLOOR_GIB + VIDEO_WORKER_LEAN[mode].ram_gib + DIRECTOR.ram_gib, 1)


# Below RAM_RECOMMENDED_GIB the video worker runs lean (``video_retention``). Below RAM_LEAN_GIB even the default (FP8)
# worker's lean way does not fit beside Windows and the director, so the 4-bit model is recommended. Below
# RAM_DIRECTOR_GIB the 4-bit one's does not either, so the director starts off and is loaded only when something needs it.
RAM_LEAN_GIB = _ram_beside_director(FP8)  # 46.0
RAM_DIRECTOR_GIB = _ram_beside_director(NVFP4)  # 39.4


# --- what the computer has now -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Memory:
    """The computer's memory now (GiB): physical RAM ``total_gib`` / ``avail_gib``, the commit charge ``commit_gib``
    and its limit ``commit_limit_gib`` (RAM plus the page file)."""

    total_gib: float
    avail_gib: float
    commit_gib: float
    commit_limit_gib: float

    @property
    def commit_avail_gib(self) -> float:
        """What can still be committed before the limit."""
        return self.commit_limit_gib - self.commit_gib


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong)
        for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile", "ullTotalVirtual",
                  "ullAvailVirtual", "ullAvailExtendedVirtual")  # fmt: skip
    ]


def read() -> Memory | None:
    """The computer's memory now (``GlobalMemoryStatusEx``), or None when it cannot be read (not Windows)."""
    if sys.platform != "win32":
        return None
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return Memory(total_gib=status.ullTotalPhys / GIB, avail_gib=status.ullAvailPhys / GIB,
                  commit_gib=(status.ullTotalPageFile - status.ullAvailPageFile) / GIB,
                  commit_limit_gib=status.ullTotalPageFile / GIB)  # fmt: skip


def gb(value: float) -> str:
    """A memory figure for the page: whole GB at 10 and above, one decimal below (the app counts GiB)."""
    return f"{value:.0f}" if value >= 10 else f"{value:.1f}"


def _rounded_down(value: float, places: int) -> Decimal:
    return Decimal(str(value)).quantize(Decimal(1).scaleb(-places), ROUND_FLOOR)


def short_figures(have: float, need: float, have_as: Callable[[float], str] = gb,
                  need_as: Callable[[float], str] = gb) -> tuple[str, str]:  # fmt: skip
    """The two figures of every refusal that says what memory there is and what is needed (RAM, commit, the graphics
    card): ``have`` is short of ``need``, so they must not read as the same, nor the first as enough. As usual
    (``have_as``, ``need_as``) when that shows it, else with as many decimals as that takes, ``have`` rounded down."""
    texts, places = (have_as(have), need_as(need)), 0
    while have < need and float(texts[0]) >= float(texts[1]):
        places += 1
        texts = f"{_rounded_down(have, places)}", f"{need:.{places}f}"
    return texts


def short_reading(have: float, need: float) -> float:
    """``have`` (short of ``need``) with the two decimals it is reported with, never rounded up to ``need``."""
    near = round(have, 2)
    return near if near < need else float(_rounded_down(have, 2))


# --- the check before the video worker fills its weights ------------------------------------------------------------

RAM, COMMIT = "ram", "commit"  # which of the two is short (:class:`HostMemoryError` ``short``)
FOUR_BIT_PLACE = "Settings > Models > Video"
# Where Windows sets the page file's size: the page's short form (a status line stays under 200 characters) and the
# doctor's full one.
PAGE_FILE_SHORT = "Advanced system settings > Virtual memory"
PAGE_FILE_PLACE = ("System Properties > Advanced > Performance Settings > Advanced > Virtual memory: \"Automatically "
                   "manage paging file size for all drives\"")  # fmt: skip


class HostMemoryError(UserError, RuntimeError):
    """The video model was not loaded: the computer's memory is short (``short`` :data:`RAM` or :data:`COMMIT`). The
    message is user-facing (plain words, the specific figures and what to do); ``figures`` go to the log and the
    render's record."""

    def __init__(self, message: str, short: str, figures: dict[str, object]) -> None:
        super().__init__(message)
        self.short = short
        self.figures = figures


def image_retention(memory: Memory | None, full_need_gib: float) -> str:
    """W58 (ADR 0029): how an offloaded image model keeps its text encoder, by the same rule as :func:`video_retention`:
    :data:`FULL` (in host RAM, as before) when the computer's RAM is large enough for the app's whole budget
    (:data:`RAM_RECOMMENDED_GIB`) and the full need (``full_need_gib``, the floor and the LoRAs' term included) is
    available now; otherwise :data:`LEAN` (read from its files for each new prompt), whose smaller need the caller then
    checks. Unreadable memory (None): FULL, as before."""
    if memory is None or (memory.total_gib >= RAM_RECOMMENDED_GIB and memory.avail_gib >= full_need_gib):
        return FULL
    return LEAN


def video_need(mode: str, extra_gib: float = 0.0, retention: str = FULL) -> Need:
    """What loading the video worker in ``mode`` needs available now, the floor included (GiB), full or lean
    (``retention``); ``extra_gib`` is page-locked memory beyond the table's (an NVFP4 transformer's run-time LoRA
    factors)."""
    need = (VIDEO_WORKER if retention == FULL else VIDEO_WORKER_LEAN)[mode]
    return Need(ram_gib=round(HOST_FLOOR_GIB + need.ram_gib + extra_gib, 1),
                commit_gib=round(HOST_FLOOR_GIB + need.commit_gib + extra_gib, 1))  # fmt: skip


def video_retention(memory: Memory | None, mode: str, *, credit_gib: float = 0.0, extra_gib: float = 0.0) -> str:
    """W57 (ADR 0028): how the video worker about to fill its weights keeps them. :data:`FULL` (every part page-locked,
    the fastest) when the computer's RAM is large enough for the app's whole budget (:data:`RAM_RECOMMENDED_GIB`) and the
    full need fits the memory available now (``credit_gib`` as in :func:`video_shortfall`); otherwise :data:`LEAN` (the
    transformer only; :func:`video_shortfall` then checks the lean need). Unreadable memory (None): FULL, as before."""
    if memory is None:
        return FULL
    full = video_need(mode, extra_gib)
    if (memory.total_gib >= RAM_RECOMMENDED_GIB and memory.avail_gib + credit_gib >= full.ram_gib
            and memory.commit_avail_gib + credit_gib >= full.commit_gib):  # fmt: skip
        return FULL
    return LEAN


def video_shortfall(memory: Memory | None, mode: str, *, credit_gib: float = 0.0, extra_gib: float = 0.0,
                    retention: str = FULL, four_bit_extra_gib: float = 0.0) -> HostMemoryError | None:  # fmt: skip
    """None when the video worker in ``mode`` can fill its weights (full or lean: ``retention``) with the computer's
    memory now, else the refusal (not raised). ``credit_gib``: what a running worker's stop gives back first (a model
    switch: its retained weights, :func:`retained_gib`); ``four_bit_extra_gib``: what the 4-bit file would hold for the
    LoRAs, were it picked instead. Unreadable memory (None) passes: nothing to compare."""
    if memory is None:
        return None
    need = video_need(mode, extra_gib, retention)
    avail = memory.avail_gib + credit_gib
    commit_avail = memory.commit_avail_gib + credit_gib
    figures: dict[str, object] = {
        "mode": mode, "retention": retention, "avail_gib": round(memory.avail_gib, 2),
        "commit_gib": round(memory.commit_gib, 2), "commit_limit_gib": round(memory.commit_limit_gib, 2),
        "credit_gib": credit_gib, "extra_gib": extra_gib, "need_ram_gib": need.ram_gib,
        "need_commit_gib": need.commit_gib,
    }  # fmt: skip
    four = _four_bit_fits(mode, avail, commit_avail, four_bit_extra_gib)
    if avail < need.ram_gib:
        text = ram_short_text(avail, need.ram_gib, four_bit_gib=None if four is None else four.ram_gib)
        return HostMemoryError(text, RAM, {**figures, "short": RAM})
    if commit_avail < need.commit_gib:
        text = commit_short_text(commit_avail, need.commit_gib, four_bit_gib=None if four is None else four.commit_gib)
        return HostMemoryError(text, COMMIT, {**figures, "short": COMMIT})
    return None


def _four_bit_fits(mode: str, avail: float, commit_avail: float, extra_gib: float = 0.0) -> Need | None:
    """The 4-bit file's need when it is worth naming: another file is picked and the 4-bit one would load with the
    memory there is now, run lean (the smallest way, W59) and with the factors it would hold for the LoRAs
    (``extra_gib``); else None."""
    if mode != FP8:
        return None
    four = video_need(NVFP4, extra_gib, LEAN)
    return four if avail >= four.ram_gib and commit_avail >= four.commit_gib else None


def ram_short_text(avail_gib: float, need_gib: float, *, four_bit_gib: float | None = None) -> str:
    """The plain refusal when too little RAM is available to load the video model."""
    have, need = short_figures(avail_gib, need_gib)
    text = f"The computer has {have} GB of memory available; loading the video model needs {need} GB."
    if four_bit_gib is not None:
        return (f"{text} Close other programs, or pick the 4-bit model file (it needs {gb(four_bit_gib)} GB) in "
                f"{FOUR_BIT_PLACE}.")  # fmt: skip
    return f"{text} Close other programs, then try again."


def commit_short_text(avail_gib: float, need_gib: float, *, four_bit_gib: float | None = None) -> str:
    """The plain refusal when Windows cannot commit enough memory (RAM plus the page file) to load the video model. When
    it names the 4-bit file there is no room for the page file's place (the doctor's ``commit`` check names it)."""
    have, need = short_figures(max(0.0, avail_gib), need_gib)
    if four_bit_gib is not None:
        return (f"Windows can give {have} GB more (RAM plus page file); the video model needs {need} GB. Close programs, "
                f"enlarge the page file, or pick the 4-bit model ({gb(four_bit_gib)} GB) in {FOUR_BIT_PLACE}.")
    return (f"Windows can give the app {have} GB more memory (RAM plus page file); the video model needs {need} GB. Close "
            f"other programs, or let Windows size the page file ({PAGE_FILE_SHORT}).")  # fmt: skip


# --- W59 (ADR 0030): what a PC with little memory is told -------------------------------------------------------------


def four_bit_advice(memory: Memory | None, mode: str, extra_gib: float = 0.0) -> str | None:
    """The recommendation of the 4-bit video model where the user picks it, or None: the computer's RAM is below
    :data:`RAM_LEAN_GIB` (the default file's lean way does not fit beside Windows and the director), another file is
    picked, and the 4-bit one needs less with the factors it would hold for the LoRAs (``extra_gib``). Unreadable memory: None.
    Advice only: nothing is picked for the user (ADR 0016)."""
    if memory is None or mode == NVFP4 or memory.total_gib >= RAM_LEAN_GIB:
        return None
    now, four = video_need(FP8, retention=LEAN).ram_gib, video_need(NVFP4, extra_gib, LEAN).ram_gib
    if four >= now:
        return None
    text = (f"This PC has {gb(memory.total_gib)} GB of memory. The 4-bit video model needs {gb(four)} GB available to "
            f"load, instead of {gb(now)} GB. Videos made with it look different and take longer to make.")
    if memory.total_gib < round(RAM_DIRECTOR_GIB - DIRECTOR.ram_gib + extra_gib, 1):
        text += " Even the 4-bit model may need other programs closed first."
    return text


def director_starts_off(memory: Memory | None) -> bool:
    """Whether the director is off until the user turns it on, and loaded only when something needs it: the computer's
    RAM is below :data:`RAM_DIRECTOR_GIB`. Unreadable memory: False, as on a larger PC."""
    return memory is not None and memory.total_gib < RAM_DIRECTOR_GIB


def director_notes(memory: Memory | None) -> tuple[str | None, str | None]:
    """The line beside the director's switch on such a PC: while it is off because nobody chose (why, what off changes,
    and that it can be turned on), and while it is on (what it takes, and what off changes). (None, None) elsewhere."""
    if memory is None or not director_starts_off(memory):
        return None, None
    total, takes = gb(memory.total_gib), gb(DIRECTOR.ram_gib)
    return (f"Off because this PC has {total} GB of memory: the director takes up to {takes} GB that the video model "
            "needs. Your words go to the video model as typed. You can turn it on.",
            f"The director takes up to {takes} GB of this PC's {total} GB of memory, from its first use until the app "
            "closes. Turned off, your words go to the video model as typed.")  # fmt: skip


# What says by itself that Windows had no more memory to give (RAM plus the page file): its error codes
# (ERROR_NOT_ENOUGH_MEMORY, ERROR_OUTOFMEMORY, ERROR_COMMITMENT_LIMIT), a process's exit with STATUS_NO_MEMORY or
# STATUS_COMMITMENT_LIMIT, and the start of torch's own error for a refused host allocation, which has no type.
_NO_MEMORY_ERRORS = frozenset({8, 14, 1455})
_NO_MEMORY_EXITS = frozenset({0xC0000017, 0xC000012D})
_TORCH_NO_MEMORY = "DefaultCPUAllocator: not enough memory"


def ran_out(error: BaseException | None) -> bool:
    """Whether ``error``, or one that it was raised from, says that the computer ran out of memory. Nothing else counts:
    a cause is never guessed."""
    while error is not None:
        if isinstance(error, MemoryError) or getattr(error, "winerror", None) in _NO_MEMORY_ERRORS:
            return True
        if type(error) is RuntimeError and _TORCH_NO_MEMORY in str(error):
            return True
        error = error.__cause__
    return False


def exit_ran_out(code: int | None) -> bool:
    """Whether a process's exit ``code`` says that it ran out of memory (:func:`ran_out`)."""
    return code is not None and code & 0xFFFFFFFF in _NO_MEMORY_EXITS


FILL_FAILED = ("The computer ran out of memory while the video model was loading, so it was stopped and its memory given "
               "back. Close other programs, then try again.")  # fmt: skip
"""The plain failure when Windows refused memory for the video model while it was loading (the worker's ``HOST_MEMORY``
error: the memory ran short after the check passed, for example another program took it meanwhile)."""
