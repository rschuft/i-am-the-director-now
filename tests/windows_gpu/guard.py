"""A fail-closed path guard for a GPU run in a clone that uses another checkout's models.

An audit hook (``sys.addaudithook``) refuses, in the process it is installed in, every open / listing / directory
walk of a protected path, decided by NAME only (nothing is resolved, opened, listed or stat-ed):

* the state folders (``.local\\{data,media,logs,cast,training,config}``) of every checkout the clone is inside and of
  the clone itself (:func:`checkouts`). Each ``.local`` in the clone's path belongs to the checkout that holds it,
  whatever the folders below it are called and however deep the clone is. The clone is always protected too, because
  a name cannot tell a checkout's ``.local`` from any other folder called that. One file stays open: a clone inside
  another checkout reads its own FFmpeg record (``.local\\config\\ffmpeg.json``);
* any ``trained`` folder of a video model under a ``.local\\models\\overrides\\video\\`` tree, in any checkout.

A refusal raises in the caller (an app path that reaches one fails), and is printed so the run's log shows it.
This file is also the one definition of where the clone is: ``CLONE``, ``CHECKOUTS`` and ``MAIN`` (the checkout whose
models a run uses).
"""

from __future__ import annotations

import os
import sys

STATE = ("data", "media", "logs", "cast", "training", "config")
_EVENTS = {"open", "os.listdir", "os.scandir", "os.walk", "glob.glob", "glob.glob/2", "os.chdir", "os.rename",
           "os.remove", "os.rmdir", "os.mkdir", "shutil.copyfile", "shutil.rmtree", "shutil.move"}  # fmt: skip


class ProtectedPath(PermissionError):
    pass


def named(path: str) -> str:
    """``path`` as it is compared here: absolute, without ``.`` and ``..``, in one case. Only the text is used."""
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def checkouts(clone: str) -> tuple[str, ...]:
    """Every checkout ``clone`` is inside, the outermost first, and then ``clone`` itself (as :func:`named`)."""
    found = [named(clone)]
    path = found[0]
    while (parent := os.path.dirname(path)) != path:
        if os.path.basename(path) == ".local":
            found.insert(0, parent)
        path = parent
    return tuple(found)


CLONE = named(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CHECKOUTS = checkouts(CLONE)
MAIN = CHECKOUTS[0]  # the outermost checkout holds the models; a clone inside no other is its own
_STATE_FOLDERS = tuple(os.path.join(checkout, ".local", name) for checkout in CHECKOUTS for name in STATE)
OWN_FFMPEG_RECORD = os.path.join(CLONE, ".local", "config", "ffmpeg.json")


def protected(path: str) -> bool:
    p = named(path)
    if len(CHECKOUTS) > 1 and p == OWN_FFMPEG_RECORD:
        return False
    if any(p == folder or p.startswith(folder + os.sep) for folder in _STATE_FOLDERS):
        return True
    marker = os.sep + os.path.join(".local", "models", "overrides", "video") + os.sep
    at = p.find(marker)
    if at >= 0:
        rest = p[at + len(marker):].split(os.sep)
        return len(rest) >= 2 and rest[1] == "trained"
    return False


def _hook(event: str, args: tuple) -> None:
    if event not in _EVENTS or not args:
        return
    for arg in args[:2]:
        if isinstance(arg, bytes):
            arg = os.fsdecode(arg)
        if isinstance(arg, os.PathLike):
            arg = os.fspath(arg)
        if isinstance(arg, str) and arg and protected(arg):
            print(f"PATH GUARD refused {event} {arg}", file=sys.stderr, flush=True)
            raise ProtectedPath(f"path guard: {event} of a protected path refused")


def _self_check() -> None:
    """Stop unless the guard protects what it must and leaves open what a run needs (names only)."""

    def need(ok: bool, what: str) -> None:
        if not ok:
            raise RuntimeError(f"the path guard's own check failed ({what}); nothing may run without it")

    app = os.path.join("X:" + os.sep, "made-up", "app")
    side = os.path.join(app, ".local", "work", "slice", "clone")
    places = {app: (app,),
              os.path.join(app, ".local", "cache", "slice", "clone"): (app,),
              side: (app,),
              os.path.join(app, ".local", "a", "b", "c", "d", "clone"): (app,),
              os.path.join(side, ".local", "work", "inner", "clone"): (app, side)}  # fmt: skip
    for clone, expected in places.items():
        wanted = tuple(named(c) for c in dict.fromkeys((*expected, clone)))
        need(checkouts(clone) == wanted, f"the checkouts around {clone}")
    need(len(CHECKOUTS) == CLONE.split(os.sep).count(".local") + 1, f"the checkouts around {CLONE}")
    for checkout in CHECKOUTS:
        local = os.path.join(checkout, ".local")
        video = os.path.join(local, "models", "overrides", "video", "ltx-2.5")
        for folder in (*(os.path.join(local, name) for name in STATE), os.path.join(video, "trained"),
                       os.path.join(local, "work", "slice", "clone", ".local", "models", "overrides", "video", "m",
                                    "trained")):  # fmt: skip
            need(protected(folder) and protected(os.path.join(folder, "x")), f"{folder} must be protected")
        scratch = os.path.join(local, "work", "slice", "tmp", "root")
        for path in (os.path.join(video, "transformer"), os.path.join(scratch, "data", "state.sqlite3"),
                     os.path.join(scratch, "models", "overrides", "video", "ltx-2.5", "trained")):  # fmt: skip
            need(not protected(path), f"{path} must stay open")
    need(protected(OWN_FFMPEG_RECORD) == (len(CHECKOUTS) == 1), f"{OWN_FFMPEG_RECORD}")


def install() -> None:
    _self_check()
    sys.addaudithook(_hook)
