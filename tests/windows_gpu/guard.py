"""A fail-closed path guard for a GPU run in a clone that uses another checkout's models.

An audit hook (``sys.addaudithook``) refuses, in the process it is installed in, every open / listing / directory
walk of a protected path, decided by NAME only (nothing is resolved, opened, listed or stat-ed):

* the state folders (``.local\\{data,media,logs,cast,training,config}``) of every checkout the clone is inside and of
  the clone itself (:func:`checkouts`). Each ``.local`` in the clone's path belongs to the checkout that holds it,
  whatever the folders below it are called and however deep the clone is. The clone is always protected too, because
  a name cannot tell a checkout's ``.local`` from any other folder called that. One file stays open: a clone inside
  another checkout reads its own FFmpeg record (``.local\\config\\ffmpeg.json``);
* any ``trained`` folder of a video model under a ``.local\\models\\overrides\\video\\`` tree, in any checkout.

Every Windows spelling of one of these paths that its text gives away is that path (:func:`named`): ``\\\\?\\``,
``\\\\.\\`` and ``\\??\\`` in front of it, either kind of slash, either case, bytes, a file stream's name behind a folder's,
and this computer's own drive shares (``\\\\localhost\\X$``, a loopback address, and either as ``\\\\?\\UNC\\...``). A device
name whose text does not say which drive it is (``\\\\?\\Volume{...}``, ``\\\\?\\GLOBALROOT\\Device\\...``) may be any
drive. A name alone cannot show that a link, a short (8.3) name, another drive letter (``subst``, a mapped drive), a
share with a name of its own, or a drive share under the computer's own name or network address is one of these paths.

A refusal raises in the caller (an app path that reaches one fails), and is printed so the run's log shows it.
This file is also the one definition of where the clone is: ``CLONE``, ``CHECKOUTS`` and ``MAIN`` (the checkout whose
models a run uses).
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import sys

STATE = ("data", "media", "logs", "cast", "training", "config")
_EVENTS = {"open", "os.listdir", "os.scandir", "os.walk", "glob.glob", "glob.glob/2", "os.chdir", "os.rename",
           "os.remove", "os.rmdir", "os.mkdir", "shutil.copyfile", "shutil.rmtree", "shutil.move"}  # fmt: skip


_DEVICE = ("\\\\?\\", "\\\\.\\")  # the starts of a device name
_INSIDE = ("globalroot\\", "global??\\", "dosdevices\\", "global\\", "??\\")  # where Windows keeps the same names again
_NETWORK = ("unc\\", "device\\mup\\")  # and its network paths
_DRIVE_SHARE = re.compile(r"\\\\+([^\\]+)\\([a-z])\$(?=\\|$)")
_STREAM = re.compile(r":[^\\]*")  # ``data::$INDEX_ALLOCATION`` is the folder ``data``
_IPV6 = ".ipv6-literal.net"  # how Windows writes an IPv6 address as a host


class ProtectedPath(PermissionError):
    pass


def _this_computer(host: str) -> bool:
    """Whether a network path's host is this computer, as far as its text says: ``localhost`` or a loopback address."""
    host = host.rstrip(".")
    if host == "localhost":
        return True
    try:
        return socket.inet_aton(host)[0] == 127  # also written ``127.1`` or as one number; no name is looked up
    except OSError:
        pass
    if host.endswith(_IPV6):
        host = host[: -len(_IPV6)].split("s")[0].replace("-", ":")
    try:
        address = ipaddress.IPv6Address(host.strip("[]"))
    except ValueError:
        return False
    return address.is_loopback or (address.ipv4_mapped is not None and address.ipv4_mapped.is_loopback)


def named(path: str | bytes | os.PathLike) -> str:
    """``path`` as it is compared here: absolute, without ``.`` and ``..``, in one case, and the same for every Windows
    spelling of one local path (see the module). Only the text is used."""
    text = os.fsdecode(path).replace("/", "\\")
    if text.startswith("\\??\\"):  # Windows opens it as ``\\?\``, but makes it absolute as a folder called ``??``
        text = "\\" + text.replace("??", "?", 1)
    name = os.path.normcase(os.path.normpath(os.path.abspath(text)))
    if name.startswith(_DEVICE):
        rest = name[4:]
        while (start := next((s for s in _INSIDE if rest.startswith(s)), None)) is not None:
            rest = rest[len(start):]
        network = next((s for s in _NETWORK if rest.startswith(s)), None)
        if network is not None:
            name = "\\\\" + rest[len(network):]
        elif re.match(r"[a-z]:(\\|$)", rest):
            name = os.path.normpath(rest[:2] + "\\" + rest[2:])
    share = _DRIVE_SHARE.match(name)
    if share is not None and _this_computer(share[1]):
        name = os.path.normpath(f"{share[2]}:\\{name[share.end():]}")
    return name


def checkouts(clone: str) -> tuple[str, ...]:
    """Every checkout ``clone`` is inside, the outermost first, and then ``clone`` itself (as :func:`named`)."""
    found = [named(clone)]
    path = found[0]
    while (parent := os.path.dirname(path)) != path:
        if os.path.basename(path) == ".local":
            found.insert(0, parent)
        path = parent
    return tuple(found)


CLONE = named(os.path.join(os.path.dirname(__file__), "..", ".."))
CHECKOUTS = checkouts(CLONE)
MAIN = CHECKOUTS[0]  # the outermost checkout holds the models; a clone inside no other is its own
_STATE_FOLDERS = tuple(os.path.join(checkout, ".local", name) for checkout in CHECKOUTS for name in STATE)
OWN_FFMPEG_RECORD = os.path.join(CLONE, ".local", "config", "ffmpeg.json")


def protected(path: str | bytes | os.PathLike) -> bool:
    p = named(path)
    if len(CHECKOUTS) > 1 and p == OWN_FFMPEG_RECORD:
        return False
    drive, tail = os.path.splitdrive(p)
    p = drive + _STREAM.sub("", tail)
    if any(p == folder or p.startswith(folder + os.sep) for folder in _STATE_FOLDERS):
        return True
    if p.startswith(_DEVICE) and any(os.path.splitdrive(folder)[1] + os.sep in p + os.sep for folder in _STATE_FOLDERS):
        return True  # any drive may be meant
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
        if isinstance(arg, (str, bytes, os.PathLike)) and (arg := os.fsdecode(arg)) and protected(arg):
            print(f"PATH GUARD refused {event} {arg}", file=sys.stderr, flush=True)
            raise ProtectedPath(f"path guard: {event} of a protected path refused")


def _spellings(path: str) -> list[str | bytes]:
    """Windows spellings of ``path`` (only its own for a path without a drive letter)."""
    if not re.match(r"[A-Za-z]:\\", path):
        return [path]
    drive, tail = path[0], path[2:]
    starts = (rf"\\?\{drive}:", rf"\\.\{drive}:", rf"\??\{drive}:", rf"\\?\GLOBALROOT\??\{drive}:",
              rf"\\localhost\{drive}$", rf"\\127.0.0.1\{drive}$", rf"\\0--1{_IPV6}\{drive}$",
              rf"\\?\UNC\localhost\{drive}$", rf"\\.\UNC\127.0.0.1\{drive}$", r"\\?\Volume{made-up}",
              r"\\?\GLOBALROOT\Device\HarddiskVolume0")  # fmt: skip
    texts = [path, *(start + tail for start in starts)]
    texts += [text.replace("\\", "/") for text in texts]
    texts += [text.upper() for text in texts]
    return [*texts, *(os.fsencode(text) for text in texts)]


def _self_check() -> None:
    """Stop unless the guard protects what it must and leaves open what a run needs (names only)."""

    def need(ok: bool, what: str) -> None:
        if not ok:
            raise RuntimeError(f"the path guard's own check failed ({what}); nothing may run without it")

    for spelling in _spellings(r"X:\made-up"):
        unknown = any(name in os.fsdecode(spelling).lower() for name in ("volume{", "harddiskvolume"))
        need(unknown or named(spelling) == named(r"X:\made-up"), f"{spelling!r} is X:\\made-up")
    need(named(r"\\another-computer\X$\made-up") != named(r"X:\made-up"), "another computer's drive")
    need(not CLONE.startswith(_DEVICE), f"the drive of {CLONE}")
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
            for spelling in (*_spellings(folder), *_spellings(os.path.join(folder, "x")),
                             folder + "::$INDEX_ALLOCATION"):  # fmt: skip
                need(protected(spelling), f"{spelling!r} must be protected")
        scratch = os.path.join(local, "work", "slice", "tmp", "root")
        for path in (os.path.join(video, "transformer"), os.path.join(scratch, "data", "state.sqlite3"),
                     os.path.join(scratch, "models", "overrides", "video", "ltx-2.5", "trained")):  # fmt: skip
            for spelling in _spellings(path):
                need(not protected(spelling), f"{spelling!r} must stay open")
    need(protected(OWN_FFMPEG_RECORD) == (len(CHECKOUTS) == 1), f"{OWN_FFMPEG_RECORD}")


def install() -> None:
    _self_check()
    sys.addaudithook(_hook)
