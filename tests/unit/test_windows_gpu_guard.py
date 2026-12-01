"""The GPU smokes' path guard (``tests/windows_gpu/guard.py``): which checkouts it protects, wherever the clone is.

The places are made up: the guard is loaded as if it were in each one, and it decides from names only. Only the child
process test uses real files, in its own temporary folder, and only there is the audit hook really installed (a
process cannot remove one).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

GUARD = Path(__file__).resolve().parents[1] / "windows_gpu" / "guard.py"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
STATE = ("data", "media", "logs", "cast", "training", "config")
APP = r"X:\made-up\Director"
OUTER = APP + r"\.local\work\outer\clone"
MIDDLE = OUTER + r"\.local\cache\middle\clone"
# Each place of a clone, and the checkouts it is inside.
PLACES = {
    "the main checkout": (APP, ()),
    "a cache folder": (APP + r"\.local\cache\x\clone", (APP,)),
    "a work folder": (APP + r"\.local\work\x\clone", (APP,)),
    "directly in .local": (APP + r"\.local\clone", (APP,)),
    "a deeper place": (APP + r"\.local\a\b c\d\e\f\clone", (APP,)),
    "a place in capitals": (APP.upper() + r"\.LOCAL\WORK\X\CLONE", (APP,)),
    "a clone in a clone": (OUTER + r"\.local\work\inner\clone", (APP, OUTER)),
    "a clone in a clone in a clone": (MIDDLE + r"\.local\clone", (APP, OUTER, MIDDLE)),
    "a drive's root": (r"X:\.local\work\x\clone", ("X:\\",)),
}
SIDE = [name for name, (_, around) in PLACES.items() if around]
# Every way to start a path on drive X that its text gives away ("{}" is the rest, from its first backslash).
SPELLINGS = {
    "long": "\\\\?\\X:{}",
    "device": "\\\\.\\X:{}",
    "NT": "\\??\\X:{}",
    "global root": "\\\\?\\GLOBALROOT\\??\\X:{}",
    "global names": "\\\\.\\GLOBALROOT\\GLOBAL??\\X:{}",
    "share on localhost": "\\\\localhost\\X${}",
    "share on localhost with a dot": "\\\\localhost.\\X${}",
    "share on 127.0.0.1": "\\\\127.0.0.1\\X${}",
    "share on another loopback address": "\\\\127.8.9.10\\X${}",
    "share on a short loopback address": "\\\\127.1\\X${}",
    "share on a loopback address as a number": "\\\\2130706433\\X${}",
    "share on the IPv6 loopback address": "\\\\0--1.ipv6-literal.net\\X${}",
    "long share": "\\\\?\\UNC\\localhost\\X${}",
    "long share on 127.0.0.1": "\\\\?\\UNC\\127.0.0.1\\X${}",
    "device share": "\\\\.\\UNC\\localhost\\X${}",
    "share behind the global root": "\\\\?\\GLOBALROOT\\Device\\Mup\\localhost\\X${}",
}
# These do not say which drive they are on.
ANY_DRIVE = {
    "volume": "\\\\?\\Volume{{01234567-89ab-cdef-0123-456789abcdef}}{}",
    "device volume": "\\\\.\\HarddiskVolume3{}",
    "volume behind the global root": "\\\\?\\GLOBALROOT\\Device\\HarddiskVolume3{}",
}


def spelled(start: str, path: str) -> list[str | bytes | os.PathLike]:
    """``path`` (on drive X) with another start: either kind of slash, either case, a ``..`` in it, bytes."""
    text = start.format(path[2:])
    texts = [text, text.replace("\\", "/"), text.upper(), text.replace("\\", "/").lower(),
             text.replace("\\.local\\", "\\.local\\a\\..\\").replace("\\a\\..\\", "/a/../")]  # fmt: skip

    class AsBytes(os.PathLike):
        def __fspath__(self) -> bytes:
            return os.fsencode(text)

    return [*texts, *(os.fsencode(t) for t in texts), AsBytes()]


def guard_at(clone: str) -> types.ModuleType:
    """The guard as it is in a clone at ``clone`` (nothing has to be there)."""
    module = types.ModuleType("guard_under_test")
    module.__file__ = os.path.join(clone, "tests", "windows_gpu", "guard.py")
    exec(compile(GUARD.read_bytes(), str(GUARD), "exec"), module.__dict__)  # noqa: S102 - this checkout's own file
    return module


def local(checkout: str, *parts: str) -> str:
    return os.path.join(checkout, ".local", *parts)


@pytest.mark.parametrize("folder", STATE)
@pytest.mark.parametrize("place", SIDE)
def test_every_checkout_around_the_clone_is_protected(place, folder) -> None:
    clone, around = PLACES[place]
    guard = guard_at(clone)
    for checkout in around:
        for path in (local(checkout, folder), local(checkout, folder, "a", "b.txt"), local(checkout, folder).upper(),
                     local(checkout, folder).replace("\\", "/"), local(checkout, "work", "..", folder, "x")):  # fmt: skip
            assert guard.protected(path), path


@pytest.mark.parametrize("folder", STATE)
def test_a_clone_inside_no_other_checkout_protects_itself(folder) -> None:
    guard = guard_at(APP)
    assert guard.protected(local(APP, folder)) and guard.protected(local(APP, folder, "ffmpeg.json"))


@pytest.mark.parametrize("folder", STATE)
@pytest.mark.parametrize("place", SIDE)
def test_a_clone_inside_another_checkout_protects_itself_too(place, folder) -> None:
    """A folder named ``.local`` above a checkout may belong to no checkout: the clone is never left out."""
    clone, _ = PLACES[place]
    assert guard_at(clone).protected(local(clone, folder, "x"))


@pytest.mark.parametrize("place", SIDE)
def test_a_clone_inside_another_checkout_reads_its_own_ffmpeg_record_and_no_other(place) -> None:
    clone, around = PLACES[place]
    guard = guard_at(clone)
    assert not guard.protected(local(clone, "config", "ffmpeg.json"))
    assert guard.protected(local(clone, "config")) and guard.protected(local(clone, "config", "other.json"))
    assert all(guard.protected(local(checkout, "config", "ffmpeg.json")) for checkout in around)


@pytest.mark.parametrize("place", PLACES)
def test_what_a_run_needs_stays_open(place) -> None:
    clone, around = PLACES[place]
    guard = guard_at(clone)
    for checkout in (*around, clone):
        scratch = local(checkout, "work", "slice", "tmp", "root")
        for path in (*(os.path.join(scratch, folder, "x") for folder in STATE),
                     os.path.join(scratch, "models", "overrides", "video", "ltx-2.5", "trained", "a"),
                     local(checkout), local(checkout, "cache", "model-hashes.json"), local(checkout, "database"),
                     local(checkout, "tools", "llama", "llama-server.exe"),
                     local(checkout, "models", "downloaded", "video", "ltx-2.5", "transformer", "x"),
                     local(checkout, "models", "overrides", "video", "ltx-2.5", "transformer", "x"),
                     os.path.join(checkout, "src", "data", "x")):  # fmt: skip
            assert not guard.protected(path), path


@pytest.mark.parametrize("place", PLACES)
def test_the_trained_folder_of_every_video_model_is_protected_in_any_checkout(place) -> None:
    clone, around = PLACES[place]
    guard = guard_at(clone)
    for checkout in (*around, clone, r"Y:\another\checkout"):
        for model in ("ltx-2.5", "made-up"):
            trained = local(checkout, "models", "overrides", "video", model, "trained")
            assert guard.protected(trained) and guard.protected(os.path.join(trained, "actor-1", "x").upper())
    assert not guard.protected(local(r"Y:\another\checkout", "data", "x"))


@pytest.mark.parametrize("start", [*SPELLINGS, *ANY_DRIVE])
@pytest.mark.parametrize("place", PLACES)
def test_another_spelling_of_a_path_is_that_path(place, start) -> None:
    """Protected folders stay protected, and what a run needs stays open."""
    clone, around = PLACES[place]
    guard = guard_at(clone)
    start = {**SPELLINGS, **ANY_DRIVE}[start]
    for checkout in (*around, clone):
        trained = local(checkout, "models", "overrides", "video", "made-up", "trained")
        for path in (*(local(checkout, folder) for folder in STATE), local(checkout, "data", "x"), trained,
                     os.path.join(trained, "actor-1", "x")):  # fmt: skip
            for spelling in spelled(start, path):
                assert guard.protected(spelling), (spelling, path)
        scratch = local(checkout, "work", "slice", "tmp", "root")
        for path in (os.path.join(scratch, "data", "x"), local(checkout), local(checkout, "database"),
                     local(checkout, "models", "downloaded", "video", "x"), os.path.join(checkout, "src", "data", "x"),
                     local(checkout, "models", "overrides", "video", "made-up", "transformer", "x")):  # fmt: skip
            for spelling in spelled(start, path):
                assert not guard.protected(spelling), (spelling, path)


@pytest.mark.parametrize("start", SPELLINGS)
def test_another_spelling_of_the_clones_own_ffmpeg_record_stays_open(start) -> None:
    clone, _ = PLACES["a work folder"]
    guard = guard_at(clone)
    for spelling in spelled(SPELLINGS[start], local(clone, "config", "ffmpeg.json")):
        assert not guard.protected(spelling), spelling
    for spelling in spelled(SPELLINGS[start], local(APP, "config", "ffmpeg.json")):
        assert guard.protected(spelling), spelling


@pytest.mark.parametrize("start", SPELLINGS)
def test_a_guard_loaded_by_another_spelling_protects_the_same_checkouts(start) -> None:
    for clone, around in PLACES.values():
        guard, plain = guard_at(SPELLINGS[start].format(clone[2:])), guard_at(clone)
        assert guard.CHECKOUTS == plain.CHECKOUTS and len(guard.CHECKOUTS) == len(around) + 1
        assert guard.protected(local(clone, "data", "x"))


def test_a_stream_of_a_protected_folder_or_file_is_protected() -> None:
    """``data::$INDEX_ALLOCATION`` is the folder ``data``."""
    clone, _ = PLACES["a work folder"]
    guard = guard_at(clone)
    for path in (local(APP, "data") + "::$INDEX_ALLOCATION", local(APP, "data") + r":$I30:$INDEX_ALLOCATION\x",
                 APP + r"\.local::$INDEX_ALLOCATION\data\x", r"\\?\X:" + local(APP, "data")[2:] + "::$INDEX_ALLOCATION",
                 local(clone, "config", "ffmpeg.json") + ":more", local(clone, "config") + "::$INDEX_ALLOCATION"):  # fmt: skip
        assert guard.protected(path), path
    assert not guard.protected(local(APP, "work", "x.txt") + ":data")


def test_the_same_names_on_another_drive_or_computer_stay_open() -> None:
    clone, _ = PLACES["a work folder"]
    guard = guard_at(clone)
    tail = local(APP, "data", "x")[2:]
    for path in (r"Y:" + tail, r"\\?\Y:" + tail, r"\\.\Y:" + tail, r"\??\Y:" + tail, r"\\localhost\Y$" + tail,
                 r"\\other\X$" + tail, r"\\?\UNC\other\X$" + tail, r"\\128.0.0.1\X$" + tail,
                 r"\\localhost\X" + tail, r"\\localhost\XX$" + tail, r"\\.\pipe\data", "nul"):  # fmt: skip
        assert not guard.protected(path) and not guard.protected(os.fsencode(path)), path


def test_a_clone_whose_path_hides_its_drive_stops_the_run(monkeypatch) -> None:
    hooks: list = []
    monkeypatch.setattr(sys, "addaudithook", hooks.append)
    guard = guard_at(r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\made-up\clone")
    with pytest.raises(RuntimeError, match="own check failed"):
        guard.install()
    assert hooks == []


@pytest.mark.parametrize("place", PLACES)
def test_main_is_the_outermost_checkout_and_every_place_passes_the_guards_own_check(place, monkeypatch) -> None:
    clone, around = PLACES[place]
    hooks: list = []
    monkeypatch.setattr(sys, "addaudithook", hooks.append)
    guard = guard_at(clone)
    guard.install()
    assert len(hooks) == 1
    assert guard.MAIN == os.path.normcase((*around, clone)[0])


BREAKS = {
    "only the clone is found": ("checkouts", lambda guard: lambda clone: (guard.named(clone),)),
    "an outer checkout is missed": ("checkouts", lambda guard: lambda clone, real=guard.checkouts: real(clone)[-2:]),
    "the clone is missed": ("checkouts", lambda guard: lambda clone, real=guard.checkouts: real(clone)[:1]),
    "this clone's own place was missed": ("CHECKOUTS", lambda guard: guard.CHECKOUTS[1:]),
    "nothing is protected": ("protected", lambda guard: lambda path: False),
    "everything is protected": ("protected", lambda guard: lambda path: True),
    "a state folder is forgotten": ("protected", lambda guard: lambda path, real=guard.protected:
                                    real(path) and "\\cast" not in guard.named(path)),
    "the trained folders are forgotten": ("protected", lambda guard: lambda path, real=guard.protected:
                                          real(path) and "trained" not in guard.named(path)),
    "a scratch root is refused": ("protected", lambda guard: lambda path, real=guard.protected:
                                  real(path) or os.path.join("tmp", "root") in guard.named(path)),
    "the clone's FFmpeg record is refused": ("protected", lambda guard: lambda path, real=guard.protected:
                                             real(path) or guard.named(path).endswith("ffmpeg.json")),
    "only plain paths are recognised": ("named", lambda guard: lambda path: os.path.normcase(os.path.normpath(
        os.path.abspath(os.fsdecode(path))))),
    "this computer's drive shares are forgotten": ("_this_computer", lambda guard: lambda host: False),
    "every computer is this one": ("_this_computer", lambda guard: lambda host: True),
    "bytes are forgotten": ("protected", lambda guard: lambda path, real=guard.protected:
                            isinstance(path, str) and real(path)),
    "a volume without a letter is forgotten": ("protected", lambda guard: lambda path, real=guard.protected:
                                               real(path) and "volume" not in os.fsdecode(path).lower()),
    "a folder's streams are forgotten": ("protected", lambda guard: lambda path, real=guard.protected:
                                         real(path) and "::" not in os.fsdecode(path)),
    "the outer checkouts are forgotten": ("protected", lambda guard: lambda path, real=guard.protected:
                                          real(path) and not guard.named(path).startswith(
                                              guard.named(local(APP, "data")))),
}  # fmt: skip


@pytest.mark.parametrize("broken", BREAKS)
def test_the_guards_own_check_stops_the_run_when_the_guard_is_broken(broken, monkeypatch) -> None:
    hooks: list = []
    monkeypatch.setattr(sys, "addaudithook", hooks.append)
    guard = guard_at(PLACES["a clone in a clone"][0])
    name, replacement = BREAKS[broken]
    setattr(guard, name, replacement(guard))
    with pytest.raises(RuntimeError, match="own check failed"):
        guard.install()
    assert hooks == []


CHILD = r"""
import glob, os, shutil, sys
sys.path.insert(0, sys.argv[1])
import guard
guard.install()
app, clone = sys.argv[2], sys.argv[3]
secret = os.path.join(app, ".local", "cast", "photo.txt")
folder = os.path.dirname(secret)
elsewhere = os.path.join(app, "elsewhere")
tries = {
    "open": lambda: open(secret), "open bytes": lambda: open(os.fsencode(secret)), "listdir": lambda: os.listdir(folder),
    "scandir": lambda: os.scandir(folder), "glob": lambda: glob.glob(os.path.join(folder, "*")),
    "chdir": lambda: os.chdir(folder), "rename": lambda: os.rename(secret, elsewhere),
    "rename into": lambda: os.rename(os.path.join(app, "plain.txt"), os.path.join(folder, "new.txt")),
    "remove": lambda: os.remove(secret), "mkdir": lambda: os.mkdir(os.path.join(folder, "new")),
    "copy": lambda: shutil.copyfile(secret, elsewhere), "rmtree": lambda: shutil.rmtree(folder),
    "open long": lambda: open("\\\\?\\" + secret), "open long slashes": lambda: open("//?/" + secret.replace("\\", "/")),
    "open device": lambda: open("\\\\.\\" + secret.upper()), "open NT": lambda: open("\\??\\" + secret),
    "open long bytes": lambda: open(os.fsencode("\\\\?\\" + secret)),
    "listdir long bytes": lambda: os.listdir(os.fsencode("\\\\?\\" + folder)),
    "scandir stream": lambda: os.scandir(folder + "::$INDEX_ALLOCATION"),
    "the clone's own state": lambda: open(os.path.join(clone, ".local", "data", "own.txt")),
    "a trained folder": lambda: os.listdir(os.path.join(app, ".local", "models", "overrides", "video", "m", "trained")),
}
for name, attempt in tries.items():
    try:
        attempt()
    except guard.ProtectedPath:
        continue
    print("NOT REFUSED:", name)
scratch = os.path.join(app, ".local", "work", "slice", "tmp", "root", "data")
os.makedirs(scratch)
with open(os.path.join(scratch, "state.txt"), "w") as fh:
    fh.write("scratch")
print("OPEN:", open(os.path.join(scratch, "state.txt")).read(), os.listdir(scratch),
      open(os.path.join(clone, ".local", "config", "ffmpeg.json")).read())
"""


def test_the_installed_guard_refuses_real_calls_in_a_clone_in_a_work_folder(tmp_path) -> None:
    app = tmp_path / "app"
    clone = app / ".local" / "work" / "slice" / "clone"
    (clone / "tests" / "windows_gpu").mkdir(parents=True)
    shutil.copyfile(GUARD, clone / "tests" / "windows_gpu" / "guard.py")
    for path in (app / ".local" / "cast" / "photo.txt", clone / ".local" / "data" / "own.txt", app / "plain.txt",
                 clone / ".local" / "config" / "ffmpeg.json",
                 app / ".local" / "models" / "overrides" / "video" / "m" / "trained" / "a.txt"):  # fmt: skip
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("made up", encoding="utf-8")
    done = subprocess.run([sys.executable, "-I", "-c", CHILD, str(clone / "tests" / "windows_gpu"), str(app), str(clone)],
                          capture_output=True, text=True, timeout=60, check=False, creationflags=NO_WINDOW)  # fmt: skip
    assert done.stdout.splitlines() == ["OPEN: scratch ['state.txt'] made up"], (done.stdout, done.stderr)
    assert done.returncode == 0, done.stderr
    assert (app / ".local" / "cast" / "photo.txt").read_text(encoding="utf-8") == "made up"
    refusals = [line for line in done.stderr.splitlines() if "refused" in line]
    assert any(str(app / ".local" / "cast" / "photo.txt") in line for line in refusals)
    said = re.sub(re.escape(str(tmp_path)), "", done.stderr, flags=re.IGNORECASE)
    assert not re.search(r"\b[A-Z]\d{1,3}[a-z]?\b", said), said  # no task code
