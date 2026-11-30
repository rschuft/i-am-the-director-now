"""W40 (dev evidence only): a fail-closed path guard for a GPU run on a clone with junctioned ``.local`` folders.

An audit hook (``sys.addaudithook``) refuses, in the process it is installed in, every open / listing / directory
walk of a protected path, decided by NAME only (nothing is resolved): the main checkout's own state folders
(``.local\\{data,media,logs,cast,training,config}``) and any ``trained`` folder of a video model under a
``.local\\models\\overrides\\video\\`` tree (the main one, or the clone's junction to it). A refusal raises in the
caller (an app path that reaches one fails), and is printed so the run's log shows it.
"""

from __future__ import annotations

import os
import sys

_CLONE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_UP = os.path.dirname
# The checkout whose .local holds the models: a side clone at <main>\.local\cache\<slice>\clone uses <main>'s.
MAIN = os.path.normcase(_UP(_UP(_UP(_UP(_CLONE)))) if [os.path.basename(_UP(_UP(_CLONE))).lower(),
                        os.path.basename(_UP(_UP(_UP(_CLONE)))).lower()] == ["cache", ".local"] else _CLONE)
_STATE = tuple(os.path.join(MAIN, ".local", name) for name in ("data", "media", "logs", "cast", "training", "config"))
_EVENTS = {"open", "os.listdir", "os.scandir", "os.walk", "glob.glob", "glob.glob/2", "os.chdir", "os.rename",
           "os.remove", "os.rmdir", "os.mkdir", "shutil.copyfile", "shutil.rmtree", "shutil.move"}  # fmt: skip


class ProtectedPath(PermissionError):
    pass


def protected(path: str) -> bool:
    p = os.path.normcase(os.path.normpath(os.path.abspath(path)))
    if any(p == s or p.startswith(s + os.sep) for s in _STATE):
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
            print(f"W40 GUARD refused {event} {arg}", file=sys.stderr, flush=True)
            raise ProtectedPath(f"W40 guard: {event} of a protected path refused")


def install() -> None:
    for probe in (os.path.join(MAIN, ".local", "data", "x"),
                  os.path.join(MAIN, ".local", "models", "overrides", "video", "ltx-2.5", "trained"),
                  os.path.join(MAIN, ".local", "cache", "w40", "clone", ".local", "models", "overrides", "video", "m",
                               "trained", "a")):  # fmt: skip
        assert protected(probe), probe
    for probe in (os.path.join(MAIN, ".local", "cache", "w40", "tmp", "root", "models", "overrides", "video", "ltx-2.5",
                               "trained"),
                  os.path.join(MAIN, ".local", "models", "overrides", "video", "ltx-2.5", "transformer")):  # fmt: skip
        assert not protected(probe), probe
    sys.addaudithook(_hook)
