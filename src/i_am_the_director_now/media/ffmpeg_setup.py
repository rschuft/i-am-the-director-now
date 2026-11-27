"""Setup's FFmpeg (W17): an FFmpeg already on this PC when it is the pinned build, else the pinned build downloaded.

The Owner (2026-11-27): the app handles its own preconditions instead of relying on setup instructions, and FFmpeg
"could be referenced from somewhere in .local if it isn't on the machine already". ``bootstrap.ps1`` runs this
(``python -I -m i_am_the_director_now.media.ffmpeg_setup``):

* **Found.** An existing FFmpeg is used when it is the pinned version (``components.lock.toml`` ``[ffmpeg]`` ``version``)
  with the required encoders: in the ``-FFmpegDir`` folder when one is given (then only there: an explicit folder that
  is not usable is an error), else in the folder recorded before, the downloaded one (``.local\\tools\\ffmpeg``), the
  pinned ``default_dir``, or on PATH. Its SHA-256 is recorded; one that differs from the pins is accepted with a warning,
  as before W17.
* **Downloaded.** Otherwise the pinned archive (``archive_url``: gyan.dev's 8.0.1 full_build is no longer published
  there, so its GitHub mirror GyanD/codexffmpeg's 8.0.1 release) is downloaded into a new, empty staging folder and its
  size and SHA-256 checked against ``archive_bytes`` / ``archive_sha256`` before it is opened. The archive is untrusted
  data: only ``ffmpeg.exe`` and ``ffprobe.exe`` (and the license) are taken out of it, by name, into a new, empty
  folder, and both are checked against the pinned ``ffmpeg_sha256`` / ``ffprobe_sha256`` before anything runs them. A
  mismatch stops the setup (nothing is installed; the binaries are never re-pinned). Then the folder becomes
  ``.local\\tools\\ffmpeg`` (``bin\\ffmpeg.exe``, ``bin\\ffprobe.exe``) and the version and encoders are checked there.
* **Recorded.** The result goes into ``.local\\config\\ffmpeg.json`` as before (``dir``, ``ffmpeg``, ``ffprobe``,
  ``version_line``, both SHA-256, ``encoders``, ``matches_pinned``, and ``source``: found / downloaded).

The app and the doctor read that record; without one they use ``.local\\tools\\ffmpeg`` when it holds the build
(:func:`installed_tools`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

INSTALL_DIR = ".local/tools/ffmpeg"  # components.lock.toml [ffmpeg] install_dir
BIN = "bin"
EXES = ("ffmpeg.exe", "ffprobe.exe")
KEPT = ("LICENSE",)  # also taken out of the archive (the build's license), never run
DOWNLOAD_TIMEOUT_S = 120.0  # a ceiling on one stalled read, not an estimate
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class FFmpegSetupError(RuntimeError):
    """No usable FFmpeg, and the pinned one could not be installed; the message says why."""


class PinMismatch(FFmpegSetupError):
    """The archive or a binary in it does not match its pin: nothing was installed (never re-pinned)."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


Runner = Callable[[Sequence[str]], tuple[int, str]]


def run_tool(args: Sequence[str]) -> tuple[int, str]:
    """Run an FFmpeg binary windowless (``-version`` / ``-encoders``); ``(exit code, output)``."""
    try:
        done = subprocess.run(list(args), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              creationflags=_NO_WINDOW, timeout=60.0, check=False)  # fmt: skip
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, f"{type(exc).__name__}: {exc}"
    return done.returncode, done.stdout.decode("utf-8", "replace")


def install_dir(repo_root: Path, pin: dict[str, Any]) -> Path:
    return Path(repo_root).joinpath(*str(pin.get("install_dir") or INSTALL_DIR).split("/"))


def installed_tools(repo_root: Path, pin: dict[str, Any] | None = None) -> tuple[Path, Path] | None:
    """The downloaded build's ``(ffmpeg.exe, ffprobe.exe)`` in ``.local\\tools\\ffmpeg``, or None when it is not there."""
    folder = install_dir(repo_root, pin or {}) / BIN
    found = tuple(folder / exe for exe in EXES)
    return (found[0], found[1]) if all(p.is_file() for p in found) else None


def check_build(folder: Path, pin: dict[str, Any], run: Runner = run_tool) -> tuple[str | None, str]:
    """``(problem, version line)`` of the FFmpeg in ``folder``: None when it is the pinned version with the required
    encoders."""
    ffmpeg, ffprobe = (Path(folder) / exe for exe in EXES)
    if not ffmpeg.is_file() or not ffprobe.is_file():
        return f"no ffmpeg.exe and ffprobe.exe in {folder}", ""
    code, output = run([str(ffmpeg), "-hide_banner", "-version"])
    line = (output.splitlines() or [""])[0].strip()
    if code != 0 or not re.match(rf"^ffmpeg version {re.escape(pin['version'])}\b", line):
        return f"{ffmpeg} reports {line or output[:200]!r}; version {pin['version']} is required", line
    code, encoders = run([str(ffmpeg), "-hide_banner", "-encoders"])
    missing = [e for e in pin["required_encoders"]
               if not re.search(rf"^\s*[VAS][.A-Z]{{5}}\s+{re.escape(e)}\s", encoders, re.MULTILINE)]  # fmt: skip
    if code != 0 or missing:
        return f"{ffmpeg} lacks the required encoder(s) {', '.join(missing) or '(none listed)'}", line
    return None, line


def candidates(repo_root: Path, pin: dict[str, Any], state: dict[str, Any] | None,
               which: Callable[[str], str | None] = shutil.which) -> list[tuple[str, Path]]:  # fmt: skip
    """Where an existing FFmpeg is looked for, in order (each folder once)."""
    found: list[tuple[str, Path]] = []
    if state and state.get("dir"):
        found.append(("recorded", Path(state["dir"])))
    found.append(("downloaded", install_dir(repo_root, pin) / BIN))
    if pin.get("default_dir"):
        found.append(("default", Path(pin["default_dir"])))
    on_path = which("ffmpeg")
    if on_path:
        found.append(("path", Path(on_path).parent))
    seen, out = set(), []
    for source, folder in found:
        key = os.path.normcase(os.path.abspath(folder))
        if key not in seen:
            seen.add(key)
            out.append((source, folder))
    return out


def download(url: str, dest: Path, *, opener: Callable[..., Any] = urllib.request.urlopen,
             log: Callable[[str], None] = lambda _l: None) -> None:  # fmt: skip
    """Fetch ``url`` into ``dest`` (a new file)."""
    with opener(url, timeout=DOWNLOAD_TIMEOUT_S) as response, open(dest, "xb") as out:
        while block := response.read(1 << 20):
            out.write(block)


def _member(name: str, root: str, wanted: str) -> bool:
    pure = PurePosixPath(name)
    return not pure.is_absolute() and ".." not in pure.parts and name == f"{root}/{wanted}"


def install(repo_root: Path, pin: dict[str, Any], *, fetch: Callable[[str, Path], None] | None = None,
            log: Callable[[str], None] = lambda _l: None) -> Path:  # fmt: skip
    """Download the pinned archive, verify it, take the two binaries (and the license) out of it, verify them and move
    them into ``.local\\tools\\ffmpeg``; returns its ``bin`` folder. Raises :class:`PinMismatch` (nothing installed) or
    :class:`FFmpegSetupError`."""
    fetch = fetch or (lambda url, dest: download(url, dest, log=log))
    target = install_dir(repo_root, pin)
    staging = target.parent / f".ffmpeg-staging-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        archive = staging / "archive.zip"
        log(f"Downloading FFmpeg {pin['version']} ({int(pin['archive_bytes']) / 1e6:.0f} MB) from {pin['archive_url']}")
        try:
            fetch(pin["archive_url"], archive)
        except OSError as exc:
            raise FFmpegSetupError(f"the FFmpeg download from {pin['archive_url']} failed: {type(exc).__name__}: "
                                   f"{exc}") from None  # fmt: skip
        size = archive.stat().st_size
        if size != int(pin["archive_bytes"]):
            raise PinMismatch(f"the FFmpeg archive is {size} bytes, the pinned archive {pin['archive_bytes']}")
        actual = sha256_file(archive)
        if actual != pin["archive_sha256"]:
            raise PinMismatch(f"the FFmpeg archive's SHA-256 is {actual}, the pin {pin['archive_sha256']}")
        extracted = staging / "x"  # a new, empty folder
        (extracted / BIN).mkdir(parents=True)
        root = str(pin["archive_root"])
        wanted = {f"{BIN}/{exe}": extracted / BIN / exe for exe in EXES}
        wanted.update({name: extracted / name for name in KEPT})
        with zipfile.ZipFile(archive) as zf:
            for rel, dest in wanted.items():
                member = next((m for m in zf.infolist() if _member(m.filename, root, rel) and not m.is_dir()), None)
                if member is None:
                    if rel in KEPT:
                        continue
                    raise FFmpegSetupError(f"the FFmpeg archive has no {root}/{rel}")
                with zf.open(member) as src, open(dest, "xb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
        for exe, key in zip(EXES, ("ffmpeg_sha256", "ffprobe_sha256"), strict=True):
            got = sha256_file(extracted / BIN / exe)
            if got != pin[key]:
                raise PinMismatch(f"{exe} in the verified archive has SHA-256 {got}, not the pinned {pin[key]}: "
                                  "nothing was installed")  # fmt: skip
        if target.exists():
            shutil.rmtree(target)
        extracted.rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    log(f"FFmpeg {pin['version']} installed in {target} (archive and binaries match the pins)")
    return target / BIN


def record(folder: Path, line: str, pin: dict[str, Any], source: str) -> dict[str, Any]:
    ffmpeg, ffprobe = (Path(folder) / exe for exe in EXES)
    out = {"dir": str(folder), "ffmpeg": str(ffmpeg), "ffprobe": str(ffprobe), "version_line": line,
           "ffmpeg_sha256": sha256_file(ffmpeg), "ffprobe_sha256": sha256_file(ffprobe),
           "encoders": list(pin["required_encoders"]), "matches_pinned": False, "source": source}  # fmt: skip
    out["matches_pinned"] = out["ffmpeg_sha256"] == pin["ffmpeg_sha256"] and out["ffprobe_sha256"] == pin["ffprobe_sha256"]
    return out


def resolve(repo_root: Path, pin: dict[str, Any], *, override: Path | None = None, state: dict[str, Any] | None = None,
            run: Runner = run_tool, which: Callable[[str], str | None] = shutil.which,
            fetch: Callable[[str, Path], None] | None = None,
            log: Callable[[str], None] = lambda _l: None) -> dict[str, Any]:  # fmt: skip
    """The FFmpeg this clone uses (see the module): its record. Raises :class:`FFmpegSetupError`."""
    if override is not None:
        problem, line = check_build(override, pin, run)
        if problem is not None:
            raise FFmpegSetupError(f"-FFmpegDir {override}: {problem}")
        return record(override, line, pin, "given")
    for source, folder in candidates(repo_root, pin, state, which):
        problem, line = check_build(folder, pin, run)
        if problem is None:  # the recorded folder keeps how it was found first
            return record(folder, line, pin, str((state or {}).get("source") or source) if source == "recorded" else source)
        if (folder / EXES[0]).is_file():
            log(f"FFmpeg in {folder} is not used: {problem}")
    folder = install(repo_root, pin, fetch=fetch, log=log)
    problem, line = check_build(folder, pin, run)
    if problem is not None:
        raise FFmpegSetupError(f"the downloaded FFmpeg does not work: {problem}")
    return record(folder, line, pin, "downloaded")


def load_pin(repo_root: Path) -> dict[str, Any]:
    with open(Path(repo_root) / "components.lock.toml", "rb") as fh:
        return dict(tomllib.load(fh)["ffmpeg"])


def write_record(path: Path, data: dict[str, Any]) -> bool:
    """Write the record when it changed; returns whether it did."""
    text = json.dumps(data, indent=2) + "\n"
    try:
        if json.loads(path.read_text(encoding="utf-8-sig")) == data:
            return False
    except (OSError, ValueError):
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -I -m i_am_the_director_now.media.ffmpeg_setup")
    parser.add_argument("--repo", type=Path, required=True, help="the clone's root")
    parser.add_argument("--dir", type=Path, default=None, help="a folder with ffmpeg.exe and ffprobe.exe (-FFmpegDir)")
    parser.add_argument("--record", type=Path, default=None, help="the record file (default: the pin's state_file)")
    args = parser.parse_args(argv)

    def say(line: str) -> None:
        print(f"[bootstrap] {line}", flush=True)

    pin = load_pin(args.repo)
    record_file = args.record or Path(args.repo).joinpath(*str(pin["state_file"]).split("/"))
    try:
        state = json.loads(record_file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        state = None
    try:
        found = resolve(args.repo, pin, override=args.dir, state=state if isinstance(state, dict) else None, log=say)
    except FFmpegSetupError as exc:
        print(f"[bootstrap] FFmpeg: {exc}", file=sys.stderr, flush=True)
        return 1
    if not found["matches_pinned"]:
        say(f"WARNING: FFmpeg at '{found['dir']}' is version {pin['version']} but its SHA-256 differs from "
            "components.lock.toml; recording the observed binary.")
    changed = write_record(record_file, found)
    say(f"FFmpeg resolved and recorded: {found['ffmpeg']}" if changed
        else f"FFmpeg {pin['version']} at '{found['dir']}' verified ({', '.join(pin['required_encoders'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
