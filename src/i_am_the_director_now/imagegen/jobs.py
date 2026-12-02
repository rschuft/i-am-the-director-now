"""The GPU image job's mechanism: one image driver command in its windowless child, to its end.

The starting image's Fit and Generate jobs (``imagegen/start_jobs.py``) run here: one job at a time (and never beside
a LoRA training: both need the GPU), each driver command one windowless child process (``childproc.ManagedChild``,
kill-on-close job object) running ``imagegen/driver.py`` in the app's own ``.venv``; its progress events are followed
from the job's events file, and cancelling kills the child's tree. The driver's console output goes to
``<logs>\\imagegen.log`` (the app logs no names or photo paths).

Post-S13 W37 (the Owner, 2026-11-29: "Remove ingredients and the reference sheet maker"): the reference sheet job that
first used this mechanism is gone; what the starting images share with it stays here.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from i_am_the_director_now.childproc import ProcessStuckError, child_environment, crash_excerpt, describe_exit_code
from i_am_the_director_now.domain.user_error import UserError
from i_am_the_director_now.host_memory import exit_ran_out
from i_am_the_director_now.imagegen import recipe

LOG_NAME = "imagegen.log"
# User-facing: an image model process of before may still be there, so none is started beside it (ADR 0031).
NOT_LOADED_AGAIN = "the image model could not be unloaded, so it was not loaded again; restart the app"
# A LoRA of no known role that is on (an override one by default, a system one when
# switched on) is fused at full strength (its image-model.toml strength when it gives one); the FLUX.2 [klein] driver
# fuses it into its BF16 transformer.
EXTRA_LORA_STRENGTH = recipe.EXTRA_LORA_STRENGTH


class JobFailed(UserError, RuntimeError):
    """A step of an image job failed; the message is user-facing."""


class StepStopped(JobFailed):
    """A step's process ended without its result; the message is technical (its exit code and its last error)."""

    def __init__(self, detail: str) -> None:
        super().__init__(None, detail)


class JobCancelled(Exception):
    """A GPU image job was cancelled (the user, or the app stopping)."""


class ImageJobHost(Protocol):
    """What an image job needs from the running app (the scene runtime implements it)."""

    def training_busy_reason(self) -> str | None: ...  # None: rendering can be paused now
    def pause_renders(self, reason: str) -> Any: ...  # take the GPU: the hold the next two are given
    def stop_renderer(self, hold: Any) -> Any: ...  # wait until the GPU is the hold's, then unload the models
    def resume_renders(self, hold: Any) -> None: ...  # give the GPU back (only this hold's)


def default_python(settings: Any) -> Path:
    return Path(settings.venv_dir) / "Scripts" / "python.exe"


def image_picks(stored: Any) -> dict[str, str]:
    """The user's image-model and image-LoRA picks among the stored preferences (``stored``: the app's
    preferences mapping): what the starting images and the hold stills read, the actors' picture strengths (W87)
    included."""
    from i_am_the_director_now.models import layout, picks

    ltx = f"{picks.LORA_ON_PREFIX}{layout.LTX_BASE}:"  # an image LoRA's switch names its model
    ltx_strength = picks.strength_key(layout.LTX_BASE, "")  # W12: an image LoRA's strength names its model too
    return picks.subset(picks.normalized((stored or {}).get(picks.PREFERENCE_KEY)),
                        lambda k: k == picks.IMAGE_MODEL or k.startswith(picks.LORA_USE_PREFIX)
                        or (k.startswith(picks.LORA_ON_PREFIX) and not k.startswith(ltx))
                        or (k.startswith(picks.STRENGTH_PREFIX) and not k.startswith(ltx_strength))
                        or k.startswith(picks.PICTURE_STRENGTH_PREFIX))  # fmt: skip


def follow_events(events: Path, offset: int, handle: Callable[[dict[str, Any]], None]) -> int:
    """Hand the complete JSON lines written to ``events`` after ``offset`` to ``handle``; return the new offset."""
    try:
        with open(events, "rb") as fh:
            fh.seek(offset)
            data = fh.read()
    except OSError:
        return offset
    end = data.rfind(b"\n")
    if end < 0:
        return offset
    for raw in data[: end + 1].splitlines():
        try:
            event = json.loads(raw)
        except ValueError:
            continue
        handle(event)
    return offset + end + 1


def run_driver(runner: Any, live: Any, command: str, request: Path, events: Path,
               handle: Callable[[dict[str, Any]], None], what: str) -> None:  # fmt: skip
    """One image driver command in its windowless child, to its end, its events handed to ``handle``; raises
    :class:`JobFailed` (``what`` stopped) unless it exits 0, :class:`JobCancelled` when ``live.cancel`` is set.

    ``runner``: its ``settings``, ``_spawn``, ``_python`` and ``poll_s``; ``live``: the job's ``cancel`` event and its
    ``child`` slot (a starting image's job). However the command ends (an exit, a cancel, an error here), its process is
    ended and forgotten only once its exit is confirmed (``runner.end_child``, which keeps it otherwise); no child
    starts while an earlier one may still be there (``runner.end_process``; ADR 0031)."""
    python = runner._python or default_python(runner.settings)
    env = child_environment(drop_names=("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"),
                            extra={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})  # fmt: skip
    args = [str(python), "-I", "-m", "i_am_the_director_now.imagegen.driver", command, str(request), str(events)]
    Path(runner.settings.logs_dir).mkdir(parents=True, exist_ok=True)
    if live.cancel.is_set():
        raise JobCancelled()
    if not runner.end_process():
        raise ProcessStuckError(NOT_LOADED_AGAIN)
    refused: list[str] = []

    def each(event: dict[str, Any]) -> None:
        if event.get("event") == "refused":  # the step says in plain words why it does not start
            refused.append(str(event.get("reason")))
        handle(event)

    child = runner._spawn(args, env=env, cwd=request.parent, log_file=Path(runner.settings.logs_dir) / LOG_NAME)
    live.child = child
    offset = 0
    try:
        while True:
            try:
                code = child.wait(runner.poll_s)
            except subprocess.TimeoutExpired:
                code = None
            offset = follow_events(events, offset, each)
            if code is not None:
                break
            if live.cancel.is_set():
                raise JobCancelled()
        child.drain(5.0)
        follow_events(events, offset, each)
    finally:
        live.child = None
        runner.end_child(child)
    if live.cancel.is_set():
        raise JobCancelled()
    if code != 0:
        if refused:
            raise JobFailed(refused[-1])
        excerpt = crash_excerpt(child.output.lines()).strip().splitlines()
        reason = next((line.strip() for line in reversed(excerpt) if line.strip() and not line.startswith(" ")),
                      "no output")  # fmt: skip
        stopped = StepStopped(f"{what} stopped (exit {describe_exit_code(code)}): {reason[:400]}; see logs\\{LOG_NAME}")
        # An exit code that says that memory ran out counts as its cause (``host_memory.ran_out``).
        raise stopped from (MemoryError(describe_exit_code(code)) if exit_ran_out(code) else None)


def default_cutout_model(settings: Any) -> Any:
    """The verified background-removal model: ``models.birefnet.ModelState``."""
    from i_am_the_director_now.models.birefnet import find_model

    return find_model(settings)


def default_cutout_installed(settings: Any) -> bool:
    """Whether BiRefNet looks installed (its pinned size; a job verifies the hash): the Cast's note."""
    from i_am_the_director_now.models import birefnet

    pin = birefnet.pinned(settings)
    try:
        size = birefnet.model_path(settings).stat().st_size
    except OSError:
        return False
    return pin is not None and size == pin[0]
