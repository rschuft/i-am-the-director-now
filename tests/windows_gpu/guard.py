"""A fail-closed path guard for a GPU run in a clone that uses another checkout's models.

An audit hook (``sys.addaudithook``) refuses, in the process it is installed in, every open / listing / directory
walk of a protected path, decided by NAME only (nothing is resolved, opened, listed or stat-ed):

* the state folders (``.local\\{data,media,logs,cast,training,config}``) of every checkout the clone is inside and of
  the clone itself (:func:`checkouts`). Each ``.local`` in the clone's path belongs to the checkout that holds it,
  whatever the folders below it are called and however deep the clone is. The clone is always protected too, because
  a name cannot tell a checkout's ``.local`` from any other folder called that. One file stays open: a clone inside
  another checkout reads its own FFmpeg record (``.local\\config\\ffmpeg.json``);
* any ``trained`` folder of a video or image model under a ``.local\\models\\overrides\\video\\`` or
  ``.local\\models\\overrides\\image\\`` tree, in any checkout (the actors' video and picture LoRAs).

Every Windows spelling of one of these paths that its text gives away is that path (:func:`named`): ``\\\\?\\``,
``\\\\.\\`` and ``\\??\\`` in front of it, either kind of slash, either case, bytes, a file stream's name behind a folder's,
and this computer's own drive shares (``\\\\localhost\\X$``, a loopback address, and either as ``\\\\?\\UNC\\...``). A device
name whose text does not say which drive it is (``\\\\?\\Volume{...}``, ``\\\\?\\GLOBALROOT\\Device\\...``) may be any
drive. A name alone cannot show that a link, a short (8.3) name, another drive letter (``subst``, a mapped drive), a
share with a name of its own, or a drive share under the computer's own name or network address is one of these paths.

A refusal raises in the caller (an app path that reaches one fails), and is printed so the run's log shows it.
This file is also the one definition of where the clone is: ``CLONE``, ``CHECKOUTS`` and ``MAIN`` (the checkout whose
models a run uses).

**Children.** :func:`install` also guards every Python child the process starts, and theirs: it sets ``CHILDREN``
(``IATDN_TEST_PATH_GUARD``) to this file, and the clone's ``.venv`` made by ``tests\\checkout_venv.py`` has a ``.pth``
line that, in a process whose environment names a guard, loads it and calls :func:`install_here` before anything else
runs (a failure there stops that process). :func:`install` checks first that a child really comes up guarded, and
stops when it does not (a ``.venv`` made before the line existed, or another one). The app's own ``.venv`` has no such
line and the app never sets the variable: nothing of this runs when no guarded test or smoke runs. In a guarded
process :func:`child_refusal` refuses, before it starts, a child (``subprocess.Popen``) that would run unguarded: a
Python other than the clone's ``.venv`` (found by its file name: ``python``, ``pythonw``, ``py`` ...), one started with
``-S`` (no ``.pth`` lines), or one whose environment does not name this guard. The training environment is such
another Python: a guarded run cannot start a training.

A native child (llama-server, FFmpeg, ``cmd``) cannot take an audit hook. What protects it: its program, each of its
arguments (and the value after ``=`` in one) and its working folder are checked here by name, and a child naming a
protected path is refused before it starts; the clone's links (``smoke_links.py``) give it the main checkout's
downloaded models and tools only; and the state a run writes (database, media, logs) is on scratch roots
(``scratch_roots.py``). What a native child opens without naming it in its command line (a path inside a file it reads,
an FFmpeg list, a default place of its own) is not seen, nor is a process started without ``subprocess.Popen``
(``os.system``, ``os.startfile``, ``multiprocessing``, ``ctypes``): a Python child started that way is still guarded
when it is the clone's ``.venv`` and inherits the environment.
"""

from __future__ import annotations

import ipaddress
import os
import re
import shlex
import socket
import subprocess
import sys

STATE = ("data", "media", "logs", "cast", "training", "config")
TRAINED_KINDS = ("video", "image")  # overrides\<kind>\<model>\trained: the actors' video and picture LoRAs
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
    for kind in TRAINED_KINDS:
        marker = os.sep + os.path.join(".local", "models", "overrides", kind) + os.sep
        at = p.find(marker)
        if at >= 0:
            rest = p[at + len(marker):].split(os.sep)
            if len(rest) >= 2 and rest[1] == "trained":
                return True
    return False


CHILDREN = "IATDN_TEST_PATH_GUARD"  # the guard file a Python child loads at its start (see the module)
GUARD_FILE = os.path.abspath(__file__)
_OWN_PYTHONS = tuple(named(os.path.join(CLONE, ".venv", "Scripts", name)) for name in ("python.exe", "pythonw.exe"))
_PYTHON = re.compile(r"(pythonw?|pyw?)[\d.]*(\.exe)?", re.IGNORECASE)  # a file name that starts a Python
_VALUED = ("--check-hash-based-pycs",)  # Python's long options that take the next word
GUARDED = False  # whether this process is guarded (what a child reports to install's check)


def _words(args: object) -> list[str]:
    """The words of a child's command (a list, or one Windows command line)."""
    if isinstance(args, (str, bytes)):
        return [word.strip('"') for word in shlex.split(os.fsdecode(args), posix=False)]  # ValueError: unreadable
    if isinstance(args, os.PathLike):
        return [os.fsdecode(args)]
    return [os.fsdecode(word) for word in args if isinstance(word, (str, bytes, os.PathLike))]


def _skips_site(options: list[str]) -> bool:
    """Whether Python's own options (the words before its script, ``-c`` or ``-m``) include ``-S``."""
    value_next = False
    for word in options:
        if value_next:
            value_next = False
        elif word in _VALUED:
            value_next = True
        elif word.startswith("--"):
            continue
        elif not word.startswith("-") or word == "-":
            return False
        else:
            for at, flag in enumerate(word[1:]):
                if flag == "S":
                    return True
                if flag in "cm":
                    return False
                if flag in "XW":  # its value is the rest of the word, or the next word
                    value_next = at == len(word) - 2
                    break
    return False


def child_refusal(executable: object, args: object, cwd: object, env: object) -> str | None:
    """Why a guarded process must not start this child (``subprocess.Popen``'s audit arguments), or None."""
    try:
        words = _words(args)
    except ValueError:
        return f"a child's command line that cannot be read ({os.fsdecode(args)})"
    program = os.fsdecode(executable) if isinstance(executable, (str, bytes, os.PathLike)) else ""
    program = program or (words[0] if words else "")
    places = [program, *words]
    if isinstance(cwd, (str, bytes, os.PathLike)):
        places.append(os.fsdecode(cwd))
    for word in places:
        for text in (word, word.partition("=")[2]):
            if text and protected(text):
                return f"a child process that names the protected path {text}"
    if not _PYTHON.fullmatch(os.path.basename(program.replace("/", "\\"))):
        return None  # a native program: see the module for what protects it
    if named(program) not in _OWN_PYTHONS:
        return f"a Python child that is not this clone's .venv ({program}) would run without the path guard"
    if _skips_site(words[1:]):
        return "a Python child started with -S would run without the path guard"
    environment = os.environ if env is None else {str(k).upper(): v for k, v in dict(env).items()}
    given = environment.get(CHILDREN)
    if not given or named(given) != named(GUARD_FILE):
        return f"a Python child whose environment does not name {GUARD_FILE} would run without the path guard"
    return None


def _hook(event: str, args: tuple) -> None:
    if event == "subprocess.Popen":
        reason = child_refusal(*args[:4])
        if reason is not None:
            print(f"PATH GUARD refused {reason}", file=sys.stderr, flush=True)
            raise ProtectedPath(f"path guard: {reason}")
        return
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
        image = os.path.join(local, "models", "overrides", "image", "flux2-klein-4b")
        for folder in (*(os.path.join(local, name) for name in STATE), os.path.join(video, "trained"),
                       os.path.join(image, "trained"),
                       *(os.path.join(local, "work", "slice", "clone", ".local", "models", "overrides", kind, "m",
                                      "trained") for kind in TRAINED_KINDS)):  # fmt: skip
            for spelling in (*_spellings(folder), *_spellings(os.path.join(folder, "x")),
                             folder + "::$INDEX_ALLOCATION"):  # fmt: skip
                need(protected(spelling), f"{spelling!r} must be protected")
        scratch = os.path.join(local, "work", "slice", "tmp", "root")
        for path in (os.path.join(video, "transformer"), os.path.join(scratch, "data", "state.sqlite3"),
                     os.path.join(image, "transformer"), os.path.join(image, "lora", "x"),
                     os.path.join(local, "models", "downloaded", "image", "flux2-klein-4b", "training", "transformer"),
                     *(os.path.join(scratch, "models", "overrides", kind, "m", "trained")
                       for kind in TRAINED_KINDS)):  # fmt: skip
            for spelling in _spellings(path):
                need(not protected(spelling), f"{spelling!r} must stay open")
    need(protected(OWN_FFMPEG_RECORD) == (len(CHECKOUTS) == 1), f"{OWN_FFMPEG_RECORD}")


_PROBE = "import sys; m = sys.modules.get('iatdn_path_guard'); print(m.CLONE if m is not None and m.GUARDED else '')"


def _guard_children() -> None:
    """Name this guard in the environment every child inherits, and stop unless a Python child comes up guarded."""
    if named(sys.executable) not in _OWN_PYTHONS:
        raise RuntimeError(f"{sys.executable} is not this clone's .venv, so its Python children would run without "
                           f"the path guard: run from {_OWN_PYTHONS[0]} (made by tests\\checkout_venv.py)")  # fmt: skip
    os.environ[CHILDREN] = GUARD_FILE
    try:
        done = subprocess.run([sys.executable, "-I", "-c", _PROBE], capture_output=True, text=True, timeout=120,
                              check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # fmt: skip
        answer = done.stdout.strip()
    except BaseException:
        os.environ.pop(CHILDREN, None)
        raise
    if answer != CLONE:
        os.environ.pop(CHILDREN, None)
        raise RuntimeError(f"a Python child of this process would run without the path guard ({sys.executable} "
                           f"answered {answer or done.stderr.strip()[-300:] or 'nothing'!r}): remake the clone's .venv "
                           "with tests\\checkout_venv.py, whose .pth loads the guard in each child")  # fmt: skip


def install() -> None:
    """Guard this process and every Python child it starts (see the module), or stop: nothing may run without it."""
    global GUARDED
    _self_check()
    _guard_children()
    sys.addaudithook(_hook)
    GUARDED = True


def install_here() -> None:
    """Guard this process only: what a child of a guarded process runs at its start (the clone's ``.venv`` hook)."""
    global GUARDED
    _self_check()
    sys.addaudithook(_hook)
    GUARDED = True
    print(f"PATH GUARD on in process {os.getpid()}", file=sys.stderr, flush=True)
