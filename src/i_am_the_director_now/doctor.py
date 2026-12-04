"""Read-only installation diagnosis: ``python -I -m i_am_the_director_now.doctor``.

``scripts\\doctor.ps1`` checks what needs no ``.venv`` (Windows, PowerShell, Git, the base
CPython 3.12, the ``.venv`` interpreter) and then runs this module for everything else. Each
check prints one line, ``OK``/``WARN``/``FAIL``, with the fix for anything that is not OK; the
exit code is 1 when any check FAILs. Nothing is installed, downloaded, repaired or rewritten
(``uv sync --check`` may only touch uv's cache under ``.local\\cache\\uv``).

Options: ``--deep`` re-hashes every model file (about 75 GB; the default compares sizes with
the verified manifest), ``--port N`` (default 8765), ``--preflight`` (start.ps1: only the checks
a launch cannot survive - model bundles, the port and the scene database - printed only when they fail; and the app
already running on the port, printed too, with exit code :data:`EXIT_ALREADY_RUNNING` so that start.ps1 starts no
second copy), ``--install-check`` (start.ps1's first step: the app already running on the port, exit
:data:`EXIT_ALREADY_RUNNING`; else whether the installation is missing or out of date, exit :data:`EXIT_SETUP_NEEDED`
with what is, so that start.ps1 runs setup first; local and offline, see :func:`install_checks`).
``IATDN_STATE_ROOT`` (a test seam, see :mod:`.settings`) moves the database and media checks to
that root with the app; set but unusable, it is a FAIL in both modes.

The Hugging Face check runs ``hf auth whoami`` with its output discarded and reports only
whether it succeeded; the token is never read or printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from i_am_the_director_now import __version__, device_memory, host_memory
from i_am_the_director_now.settings import (
    DEFAULT_PORT,
    LOOPBACK_HOST,
    STATE_ROOT_ENV,
    Settings,
    StateRootError,
    find_repo_root,
    load_settings,
)

OK, WARN, FAIL = "OK", "WARN", "FAIL"
GIB = 1 << 30
CREATE_NO_WINDOW = 0x08000000

BOOTSTRAP = r"pwsh -NoProfile -File scripts\bootstrap.ps1"
LTX_LICENSE_URL = "https://huggingface.co/Lightricks/LTX-2.5"
HF_LOGIN = r".venv\Scripts\hf.exe auth login"
DISK_HEADROOM_BYTES = 5 * GIB  # at least the room new segments need (free_space.MARGIN_BYTES), logs and the database
DISK_WARN_BYTES = 20 * GIB


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str
    fix: str = ""

    def line(self) -> str:
        text = f"{self.status:<4}  {self.name}: {self.detail}"
        if self.fix and self.status != OK:
            text += f"  -> fix: {self.fix}"
        return text


@dataclass(frozen=True)
class CommandResult:
    code: int | None  # None: could not run (not found / timed out)
    output: str


Runner = Callable[[Sequence[str], float, Mapping[str, str] | None, bool], CommandResult]


def run_command(
    args: Sequence[str], timeout_s: float, env: Mapping[str, str] | None = None, quiet: bool = False
) -> CommandResult:
    """Run a windowless command; ``quiet`` discards its output entirely (never captured)."""
    out = subprocess.DEVNULL if quiet else subprocess.PIPE
    try:
        done = subprocess.run(
            list(args), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT if not quiet else out,
            env=None if env is None else dict(env), timeout=timeout_s,
            creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )  # fmt: skip
    except FileNotFoundError:
        return CommandResult(None, "not found")
    except subprocess.TimeoutExpired:
        return CommandResult(None, f"timed out after {timeout_s:g} s")
    except OSError as exc:
        return CommandResult(None, str(exc))
    text = "" if quiet or done.stdout is None else done.stdout.decode("utf-8", errors="replace")
    return CommandResult(done.returncode, text)


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1][:300] if lines else ""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _gib(n: float) -> str:
    return f"{n / GIB:.1f} GiB"


_one_decimal = "{:.1f}".format


def _shown(have: float, *needs: tuple[float, Callable[[float], str]]) -> tuple[str, list[str]]:
    """``have`` and what is needed (each need with its usual form) as one text shows them, all in one unit:
    ``host_memory.short_figures`` for each need, so ``have`` never reads as a need that it is short of."""
    pairs = [host_memory.short_figures(have, need, _one_decimal, need_as) for need, need_as in needs]
    short = [shown for (shown, _), (need, _) in zip(pairs, needs, strict=True) if have < need]
    return min(short, key=float, default=_one_decimal(have)), [need for _, need in pairs]


@dataclass
class Context:
    settings: Settings
    run: Runner = run_command
    deep: bool = False
    port: int = DEFAULT_PORT
    python_exe: Path = field(default_factory=lambda: Path(sys.executable))
    base_env: Mapping[str, str] = field(default_factory=lambda: dict(os.environ))
    _components: dict[str, Any] | None = None
    _hf_logged_in: bool | None = None

    @property
    def root(self) -> Path:
        return self.settings.repo_root

    def components(self) -> dict[str, Any]:
        if self._components is None:
            self._components = tomllib.loads(self.settings.components_lock_file.read_text(encoding="utf-8"))
        return self._components

    def uv_exe(self) -> Path:
        return self.root / Path(self.components()["uv"]["install_dir"]) / "uv.exe"

    def hf_logged_in(self) -> bool:
        if self._hf_logged_in is None:
            hf = self.settings.venv_dir / "Scripts" / "hf.exe"
            env = {k: v for k, v in self.base_env.items() if k.upper() not in ("PYTHONHOME", "PYTHONPATH")}
            env["HF_HUB_DISABLE_TELEMETRY"] = "1"
            result = self.run([str(hf), "auth", "whoami"], 60.0, env, True)
            self._hf_logged_in = result.code == 0
        return self._hf_logged_in


# --- environment ------------------------------------------------------------------------------


def check_python(ctx: Context) -> Check:
    v = sys.version_info
    version = f"{v.major}.{v.minor}.{v.micro}"
    in_venv = Path(sys.prefix).resolve() == ctx.settings.venv_dir.resolve()
    if (v.major, v.minor) != (3, 12) or platform.machine() != "AMD64":
        return Check("python", FAIL, f"CPython {version} {platform.machine()}; 64-bit CPython 3.12 is required",
                     f"install CPython 3.12 x64 (py install 3.12) and rerun {BOOTSTRAP}")  # fmt: skip
    if not in_venv:
        return Check("python", WARN, f"CPython {version} is not the clone's .venv ({sys.prefix})",
                     r"run the doctor through scripts\doctor.ps1")  # fmt: skip
    return Check("python", OK, f"CPython {version} in .venv")


def _uv_env(ctx: Context) -> dict[str, str]:
    drop = {"VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONHOME", "PYTHONPATH"}
    env = {k: v for k, v in ctx.base_env.items() if k.upper() not in drop}
    env.update(UV_PROJECT_ENVIRONMENT=str(ctx.settings.venv_dir), UV_CACHE_DIR=str(ctx.settings.cache_dir / "uv"),
               UV_PYTHON_DOWNLOADS="never", UV_NO_PROGRESS="1")  # fmt: skip
    return env


def check_venv_sync(ctx: Context) -> Check:
    uv = ctx.uv_exe()
    if not uv.is_file():
        return Check("venv-sync", FAIL, "cannot compare .venv with uv.lock: uv is not installed", f"run {BOOTSTRAP}")
    base = [str(uv), "sync", "--locked", "--check", "--offline", "--no-managed-python",
            "--python", str(ctx.settings.venv_dir / "Scripts" / "python.exe"), "--project", str(ctx.root)]  # fmt: skip
    env = _uv_env(ctx)
    first = ctx.run(base, 120.0, env, False)
    if first.code == 0:
        return Check("venv-sync", OK, ".venv matches uv.lock (with the dev group)")
    runtime = ctx.run([*base, "--no-dev"], 120.0, env, False)
    if runtime.code == 0:
        return Check("venv-sync", OK, ".venv matches uv.lock (runtime packages, no dev group)")
    why = _last_line(runtime.output) or _last_line(first.output) or "uv sync --check failed"
    return Check("venv-sync", FAIL, f".venv differs from uv.lock ({why})", f"run {BOOTSTRAP} (add -Dev for tests)")


def check_pip(ctx: Context) -> Check:
    result = ctx.run([str(ctx.python_exe), "-I", "-m", "pip", "check"], 120.0, None, False)
    if result.code == 0:
        return Check("pip-check", OK, _last_line(result.output) or "no broken requirements")
    return Check("pip-check", FAIL, _last_line(result.output) or "pip check failed", f"run {BOOTSTRAP}")


def check_uv(ctx: Context) -> Check:
    pin = ctx.components()["uv"]
    uv = ctx.uv_exe()
    if not uv.is_file():
        return Check("uv", FAIL, f"uv {pin['version']} is not installed ({uv})", f"run {BOOTSTRAP}")
    actual = sha256_file(uv)
    if actual != pin["exe_sha256"]:
        return Check("uv", FAIL, f"uv.exe SHA-256 {actual[:12]}... differs from the pin {pin['exe_sha256'][:12]}...",
                     rf"delete {uv.parent} and run {BOOTSTRAP}")  # fmt: skip
    return Check("uv", OK, f"uv {pin['version']}, SHA-256 verified")


def check_llama(ctx: Context) -> Check:
    pin = ctx.components()["llama_cpp"]
    directory = ctx.root / Path(pin["install_dir"])
    label = f"llama.cpp {pin['release_tag']} ({pin['binary_build_tag']})"
    sums = directory / "SHA256SUMS"
    fix = rf"delete {directory} and run {BOOTSTRAP}"
    if not sums.is_file():
        return Check("llama.cpp", FAIL, f"{label} is not installed", f"run {BOOTSTRAP}")
    lines = sums.read_text(encoding="utf-8-sig").splitlines()
    if not lines or lines[0].strip() != f"# archive {pin['archive_sha256']}":
        return Check("llama.cpp", FAIL, f"{directory} is not the pinned {pin['asset']}", fix)
    bad: list[str] = []
    count = 0
    for line in lines[1:]:
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        count += 1
        path = directory / name
        if not path.is_file() or sha256_file(path) != digest.strip().lower():
            bad.append(name)
    if bad or not (directory / pin["server"]).is_file():
        return Check("llama.cpp", FAIL, f"{label}: {len(bad)} file(s) missing or changed ({', '.join(bad[:3])})", fix)
    return Check("llama.cpp", OK, f"{label}, {count} files SHA-256 verified")


def check_ffmpeg(ctx: Context) -> Check:
    pin = ctx.components()["ffmpeg"]
    state_file = ctx.root / Path(pin["state_file"])
    fix = (f"run {BOOTSTRAP} (it downloads the pinned FFmpeg {pin['version']} into .local\\tools\\ffmpeg), or "
           f"-FFmpegDir <folder with ffmpeg.exe and ffprobe.exe>")  # fmt: skip
    if not state_file.is_file():
        from i_am_the_director_now.media.ffmpeg_setup import installed_tools

        found = installed_tools(ctx.root, pin)  # W17: the downloaded build, also without a record
        if found is None:
            return Check("ffmpeg", FAIL, "FFmpeg is not recorded (bootstrap has not resolved it)", fix)
        ffmpeg, ffprobe = found
    else:
        try:
            state = json.loads(state_file.read_text(encoding="utf-8-sig"))
            ffmpeg, ffprobe = Path(state["ffmpeg"]), Path(state["ffprobe"])
        except (OSError, ValueError, KeyError) as exc:
            return Check("ffmpeg", FAIL, f"unreadable {state_file.name}: {exc}", fix)
    if not ffmpeg.is_file() or not ffprobe.is_file():
        return Check("ffmpeg", FAIL, f"ffmpeg.exe/ffprobe.exe not found in {ffmpeg.parent}", fix)
    version = ctx.run([str(ffmpeg), "-hide_banner", "-version"], 30.0, None, False)
    first = (version.output.splitlines() or [""])[0].strip()
    if version.code != 0 or not re.match(rf"^ffmpeg version {re.escape(pin['version'])}\b", first):
        return Check("ffmpeg", FAIL, f"{ffmpeg} reports {first or version.output!r}; {pin['version']} is required", fix)
    encoders = ctx.run([str(ffmpeg), "-hide_banner", "-encoders"], 30.0, None, False).output
    missing = [e for e in pin["required_encoders"]
               if not re.search(rf"^\s*[VAS][.A-Z]{{5}}\s+{re.escape(e)}\s", encoders, re.MULTILINE)]  # fmt: skip
    if missing:
        return Check("ffmpeg", FAIL, f"{ffmpeg} lacks encoder(s) {', '.join(missing)}", fix)
    pinned = sha256_file(ffmpeg) == pin["ffmpeg_sha256"] and sha256_file(ffprobe) == pin["ffprobe_sha256"]
    detail = f"{pin['version']} at {ffmpeg.parent} ({', '.join(pin['required_encoders'])})"
    if not pinned:
        return Check("ffmpeg", WARN, f"{detail}; its SHA-256 differs from components.lock.toml",
                     "accepted; use the pinned build for reproducible media")  # fmt: skip
    return Check("ffmpeg", OK, f"{detail}, SHA-256 matches the pin")


def check_ffmpeg_recorded(ctx: Context) -> Check:
    """Setup's FFmpeg as its record says (the install check): the record names the pinned version with the required
    encoders, and both programs are there. No program runs and nothing is hashed (``check_ffmpeg`` does that)."""
    pin = ctx.components()["ffmpeg"]
    state_file = ctx.root / Path(pin["state_file"])
    fix = f"run {BOOTSTRAP}"
    if not state_file.is_file():
        return Check("ffmpeg", FAIL, "FFmpeg is not recorded (setup has not resolved it)", fix)
    try:
        state = json.loads(state_file.read_text(encoding="utf-8-sig"))
        ffmpeg, ffprobe = Path(state["ffmpeg"]), Path(state["ffprobe"])
        line, encoders = str(state["version_line"]), list(state["encoders"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return Check("ffmpeg", FAIL, f"unreadable {state_file.name}: {exc}", fix)
    if not re.match(rf"^ffmpeg version {re.escape(pin['version'])}\b", line):
        return Check("ffmpeg", FAIL, f"the recorded FFmpeg is not version {pin['version']} ({line[:80]!r})", fix)
    missing = [e for e in pin["required_encoders"] if e not in encoders]
    if missing:
        return Check("ffmpeg", FAIL, f"the recorded FFmpeg lacks encoder(s) {', '.join(missing)}", fix)
    if not ffmpeg.is_file() or not ffprobe.is_file():
        return Check("ffmpeg", FAIL, f"ffmpeg.exe/ffprobe.exe not found in {ffmpeg.parent}", fix)
    return Check("ffmpeg", OK, f"{pin['version']} recorded at {ffmpeg.parent}")


def check_web(ctx: Context, ask_node: bool = True) -> Check:
    """``web\\dist`` against its sources; when it must be built, whether Node.js is there (``ask_node``)."""
    from i_am_the_director_now.ops import web_build_state

    state = web_build_state(ctx.root)
    if state.built and state.sources_current:
        return Check("web", OK, f"web\\dist is current (built with Node {state.built_with_node})")
    if not ask_node:
        return Check("web", FAIL, "web\\dist is missing" if not state.built else "web\\dist is older than the web "
                                                                                 "sources", f"run {BOOTSTRAP}")  # fmt: skip
    node = ctx.run(["node", "--version"], 30.0, None, False)
    have_node = node.code == 0
    why = "web\\dist is missing" if not state.built else "web\\dist is older than the web sources"
    fix = f"run {BOOTSTRAP}" if have_node else f"install Node.js 24 (build time only), then run {BOOTSTRAP}"
    node_note = f"; Node {_last_line(node.output)} found" if have_node else "; Node.js not found"
    return Check("web", FAIL, why + node_note, fix)


# --- machine ----------------------------------------------------------------------------------


def gpu_memory_notes(total_gib: float) -> list[str]:
    """What a card with ``total_gib`` of memory means for the app, decided by the rules the app enforces: the image
    model's (``imagegen/still.py``: whole on a large card, in parts on a smaller one, refused below that, and never
    together with the video model on a small card, ADR 0031) and training's (``training/handoff.py``, which Train
    refuses by). Empty: nothing the app does is limited by the card's memory. No rule refuses videos on a small card, so
    the check stays a warning."""
    from i_am_the_director_now.imagegen import still
    from i_am_the_director_now.training import handoff

    notes = []
    if still.card_too_small(total_gib):
        notes.append(f"changing a picture with the image model needs about {math.ceil(still.offload_need_gib())} "
                     "GB, so it is refused on this card: upload a picture instead")  # fmt: skip
    else:
        if still.loads_in_parts(total_gib):
            notes.append("the image model loads in parts on this card, so its pictures take longer")
        if still.small_card(total_gib):
            notes.append("the video model and the image model take turns on this card: the video model is unloaded for "
                         "a new picture and loads again for the next segment")  # fmt: skip
    training = handoff.card_too_small(total_gib)
    if training:
        notes.append(training)
    return notes


def check_gpu(ctx: Context) -> Check:
    """The card the app uses (with several NVIDIA cards, matched as the app matches it: ``device_memory.device_0``)."""
    from i_am_the_director_now.training import recipe

    query = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,uuid", "--format=csv,noheader,nounits"]
    result = ctx.run(query, 30.0, None, False)
    if result.code is None:
        return Check("gpu", FAIL, "nvidia-smi not found: no NVIDIA driver", "install the current NVIDIA driver")
    if result.code != 0 or not result.output.strip():
        return Check("gpu", FAIL, f"nvidia-smi failed: {_last_line(result.output)}",
                     "reinstall the NVIDIA driver and reboot")  # fmt: skip
    cards = [[x.strip() for x in line.split(",")] for line in result.output.splitlines() if line.strip()]
    mine = device_memory.device_0([card[-1] for card in cards])
    if mine is None:
        return Check("gpu", WARN, f"this PC has {len(cards)} NVIDIA graphics cards, and the doctor could not tell which "
                     "one the app uses, so it describes none; the app cannot read its card's memory either, so it counts "
                     "it as a small card and refuses training",
                     "update the NVIDIA driver and restart the computer, then run the doctor again")  # fmt: skip
    name, driver, memory = (*cards[mine], "", "")[:3]
    try:
        mib = int(float(memory))
    except ValueError:
        mib = 0
    detail = f"{name}, driver {driver}, {mib} MiB"
    expected = ctx.components().get("gpu", {}).get("name")
    notes = gpu_memory_notes(mib / 1024)
    if notes:  # they say what is needed, in GB
        total, _ = _shown(mib / 1024, (recipe.HANDOFF_VRAM_FREE_GIB, host_memory.gb))
        return Check("gpu", WARN, f"{name}, driver {driver}, {total} GB: {'; '.join(notes)}",
                     "read README 'Smaller cards' for what was measured with less video memory")  # fmt: skip
    if expected and name != expected:
        return Check("gpu", WARN, f"{detail}; verified on {expected}", "expect different speed or memory behavior")
    return Check("gpu", OK, detail)


def check_ram(ctx: Context, memory: Callable[[], host_memory.Memory | None] = host_memory.read) -> Check:
    """W56: the computer's RAM against what the app reaches at its peak beside Windows, with the floor kept free
    (``host_memory.RAM_RECOMMENDED_GIB``, from the measured table). W57: between that and ``RAM_LEAN_GIB`` the app runs
    the video model in its slower lean way (said as a warning with what it costs); below, even that may not fit. W59:
    there the 4-bit model file is recommended with what it costs (the doctor does not read the picks, so it says
    "unless"), and below ``RAM_DIRECTOR_GIB`` it says that the director starts off, why and what that changes."""
    now = memory()
    if now is None:
        return Check("ram", WARN, "the computer's memory could not be read", "run the doctor on Windows")
    gb, fp8 = host_memory.gb, host_memory.FP8
    if now.total_gib >= host_memory.RAM_RECOMMENDED_GIB:
        return Check("ram", OK, f"{now.total_gib:.1f} GiB total, {now.avail_gib:.1f} GiB available")
    total, [full] = _shown(now.total_gib, (host_memory.RAM_RECOMMENDED_GIB, gb))
    detail = f"{total} GB total, {now.avail_gib:.1f} GB available"
    parts = host_memory.VIDEO_PARTS_GIB[fp8]
    if now.total_gib >= host_memory.RAM_LEAN_GIB:
        return Check("ram", WARN, f"{detail}; below the {full} GB the app needs to keep the whole video model in "
                     f"memory, so it runs the video model the slower lean way: about {gb(parts)} GB of its weights are "
                     f"read again from disk when they are used (about {host_memory.LEAN_RENDER_S} s more per "
                     f"segment, about {host_memory.LEAN_PROMPT_S} s when its words are new)",
                     f"add memory (at least {full} GB in all) for the full speed")  # fmt: skip
    lean = host_memory.VIDEO_WORKER_LEAN[fp8].ram_gib
    retained = host_memory.VIDEO_RETAINED_LEAN_GIB[fp8]
    without_director = round(host_memory.RAM_DIRECTOR_GIB - host_memory.DIRECTOR.ram_gib, 1)
    total, [app, with_director, without] = _shown(
        now.total_gib, (host_memory.RAM_LEAN_GIB, gb), (host_memory.RAM_DIRECTOR_GIB, "{:g}".format),
        (without_director, "{:g}".format))  # fmt: skip
    avail, [four, now_need] = _shown(
        now.avail_gib, (host_memory.video_need(host_memory.NVFP4, retention=host_memory.LEAN).ram_gib, gb),
        (host_memory.video_need(fp8, retention=host_memory.LEAN).ram_gib, gb))  # fmt: skip
    detail = f"{total} GB total, {avail} GB available"
    director = ""
    if host_memory.director_starts_off(now):
        closed = (f"; below {without} GB even the 4-bit model without the director needs other programs closed"
                  if now.total_gib < without_director else "")  # fmt: skip
        director = (f". Below the {with_director} GB that Windows, the 4-bit video model and the "
                    "director need together (derived from measurements, not tested on a PC this small), the director "
                    "is off unless you turn it on in the page, and it is loaded only when something needs it (up to "
                    f"{gb(host_memory.DIRECTOR.ram_gib)} GB, until the app closes): off, your words go to the video "
                    f"model as typed{closed}")  # fmt: skip
    return Check("ram", WARN, f"{detail}; the app needs about {app} GB even with the video model "
                 f"run the slower lean way: it keeps {gb(retained)} GB of weights in memory once loaded and reaches about "
                 f"{gb(lean)} GB, beside the director, Windows and the {host_memory.HOST_FLOOR_GIB:g} GB "
                 f"kept free{director}",
                 "add memory, close other large programs or, unless you use it already, pick the 4-bit video model in "
                 f"the app ({host_memory.FOUR_BIT_PLACE}, which downloads it first): it needs {four} GB available to "
                 f"load instead of {now_need} GB (more with LoRAs on), but its videos look different and take longer "
                 "to make; with too little available the app does not load the video model and says so")  # fmt: skip


PAGING_FILES_KEY = r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management"


def page_file_managed() -> bool | None:
    """Whether Windows manages the page file's size (``PagingFiles``: ``?:\\pagefile.sys`` for all drives, or a file with
    the sizes ``0 0``, system managed), False for custom sizes or no page file, None when it cannot be read."""
    if sys.platform != "win32":
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, PAGING_FILES_KEY) as key:
            entries, _ = winreg.QueryValueEx(key, "PagingFiles")
    except OSError:
        return None
    entries = [e.strip() for e in (entries if isinstance(entries, list) else [entries]) if e and e.strip()]
    return any(e.startswith("?:") or e.split()[1:] == ["0", "0"] for e in entries)


def check_commit(ctx: Context, memory: Callable[[], host_memory.Memory | None] = host_memory.read,
                 managed: Callable[[], bool | None] = page_file_managed) -> Check:  # fmt: skip
    """W56: the commit limit (RAM plus the page file) against what the app commits at its peak beside Windows: on
    Windows the card memory the models use counts too (``host_memory.COMMIT_RECOMMENDED_GIB``). Short: a warning with
    the page file's fix (let Windows manage it, or a size), unless Windows already manages it (it grows it)."""
    now = memory()
    if now is None:
        return Check("commit", WARN, "the computer's memory could not be read", "run the doctor on Windows")
    gb, need = host_memory.gb, host_memory.COMMIT_RECOMMENDED_GIB
    page_file = max(0.0, now.commit_limit_gib - now.total_gib)
    if now.commit_limit_gib >= need:
        return Check("commit", OK, f"{now.commit_limit_gib:.1f} GiB can be committed (RAM plus a {page_file:.1f} GiB page "
                                   f"file), {now.commit_gib:.1f} GiB in use")  # fmt: skip
    # In decimals: 82.9 - 61.9 subtracts in floats to 21.000000000000007, which would round up to 22.
    size = math.ceil(Decimal(str(need)) - Decimal(str(now.total_gib)))
    limit, [needed] = _shown(now.commit_limit_gib, (need, gb))
    paged, [sized] = _shown(page_file, (size, "{:.0f}".format))
    short = (f"{limit} GB can be committed (RAM plus a {paged} GB page file), {now.commit_gib:.1f} GB in use: below the "
             f"{needed} GB the app can need (it commits up to "
             f"{gb(host_memory.APP_PEAK.commit_gib)} GB at its peak, the models' card memory included, beside Windows)")
    if managed():
        return Check("commit", OK, f"{short}; Windows manages the page file size and grows it when needed")
    return Check("commit", WARN, short,
                 f"let Windows manage the page file size ({host_memory.PAGE_FILE_PLACE}), or set its size to at least "
                 f"{sized} GB (about {size * 1024} MB)")  # fmt: skip


# --- models -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class BundleState:
    name: str
    installed: bool
    detail: str
    missing_bytes: int  # bytes still to download for this bundle


def bundle_states(ctx: Context) -> list[BundleState]:
    """Compare models.lock.json with the verified manifest and the files on disk (sizes; --deep: SHA-256)."""
    from i_am_the_director_now.models.manifest import (
        BUNDLE_SPECS, ModelLock, entry_is_pinned, local_file, read_bundle_manifest,
    )  # fmt: skip

    lock = ModelLock.load(ctx.settings.models_lock_file)
    try:
        manifest = read_bundle_manifest(ctx.settings.bundle_manifest_file)
    except (OSError, ValueError):
        manifest = {}
    states = []
    for name in BUNDLE_SPECS:
        locked = lock.bundles.get(name)
        if locked is None:
            states.append(BundleState(name, False, "not pinned in models.lock.json", 0))
            continue
        entry = manifest.get(name)
        local = {f.get("path"): f for f in entry.get("files", [])} if entry else {}
        missing_bytes = 0
        problems: list[str] = []
        for f in locked.files:
            record = local.get(f.path)
            # Where the layout puts it, else where the manifest recorded it, else U5's folder.
            path = local_file(ctx.settings.models_downloaded_dir, BUNDLE_SPECS[name], f.path, record)
            size = path.stat().st_size if path.is_file() else -1
            if size != f.bytes:
                missing_bytes += f.bytes
                problems.append(f"{f.path} {'missing' if size < 0 else f'is {size} bytes, not {f.bytes}'}")
            elif ctx.deep and sha256_file(path) != f.sha256:
                missing_bytes += f.bytes
                problems.append(f"{f.path} SHA-256 differs from models.lock.json")
        total = sum(f.bytes for f in locked.files)
        if BUNDLE_SPECS[name].on_request and problems and missing_bytes == total:
            # A system image-edit model or LoRA, fetched only when named: not installed is no problem.
            states.append(BundleState(name, False, f"not installed (fetched only on request: python -m "
                                                   f"i_am_the_director_now.models fetch --bundle {name})", 0))  # fmt: skip
            continue
        if BUNDLE_SPECS[name].optional:
            # An optional bundle is used when its files match the lock (the app verifies them itself).
            how = "SHA-256 re-verified" if ctx.deep else "sizes match models.lock.json"
            states.append(BundleState(name, not problems, "; ".join(problems[:2]) if problems else
                                      f"{locked.bundle_id}, {len(locked.files)} file(s), {how}", missing_bytes))
            continue
        if entry is None:
            detail = "not installed" if missing_bytes else "files present but not verified (no bundles.json entry)"
            states.append(BundleState(name, False, detail, missing_bytes))
        elif not entry_is_pinned(entry, locked):
            states.append(BundleState(name, False, f"installed {entry.get('bundle_id')} is not the pinned "
                                                   f"{locked.bundle_id}", missing_bytes or total))  # fmt: skip
        elif problems:
            states.append(BundleState(name, False, "; ".join(problems[:2]), missing_bytes))
        else:
            how = "SHA-256 re-verified" if ctx.deep else "sizes match the verified manifest"
            states.append(BundleState(name, True, f"{locked.bundle_id}, {len(locked.files)} files, {_gib(total)}, {how}",
                                      0))  # fmt: skip
    return states


def check_models(ctx: Context, states: Sequence[BundleState] | None = None) -> list[Check]:
    checks = []
    from i_am_the_director_now.models.manifest import BUNDLE_SPECS, TRAINING_SPECS

    for state in states if states is not None else bundle_states(ctx):
        name = f"models.{state.name}"
        spec = BUNDLE_SPECS.get(state.name)
        if spec in TRAINING_SPECS:  # the training bases: models.training and models.picture-training report them
            continue
        if spec is not None and spec.on_request:  # a system image-edit model or LoRA, a video LoRA
            what = "video LoRA (system)" if spec.directory.startswith("video/") else "image-edit (system)"
            checks.append(Check(name, OK if state.installed or not state.missing_bytes and "not installed" in
                                state.detail else WARN, f"{what}: {state.detail}",
                                "" if state.installed else f"re-fetch it: python -m i_am_the_director_now.models "
                                f"fetch --bundle {state.name}"))  # fmt: skip
            continue
        if state.name == "duration-head" and not state.installed:  # optional: the longest segment without it
            checks.append(Check(name, WARN, f"LTX-2.5 duration head: {state.detail}; the app downloads it, after "
                                            "asking, when a scene first needs a length (no: every segment renders "
                                            "at the longest segment length)",
                                f"or fetch it now: run {BOOTSTRAP} -Models"))  # fmt: skip
            continue
        if state.name == "birefnet" and not state.installed:  # optional: the Cast downloads it when a training needs it
            checks.append(Check(name, WARN, f"BiRefNet background removal: {state.detail}; the app downloads it, after "
                                            "asking, when a training first needs it (every Photo backgrounds setting "
                                            "but Keep, Face and hair only too)",
                                f"or fetch it now: run {BOOTSTRAP} -Models"))  # fmt: skip
            continue
        absent = state.missing_bytes and "SHA-256" not in state.detail and "not the pinned" not in state.detail
        # An update changed the pin: the verified copy is another version, which the app treats as not downloaded
        # (models.downloads.bundle_changed): the operation that needs it asks for the new files.
        changed = not state.installed and "not the pinned" in state.detail
        why = "this version of the app pins a new version" if changed else "not downloaded yet"
        if state.name == "director" and not state.installed and (changed or (absent and " bytes, not " not in
                                                                             state.detail)):  # fmt: skip
            # W17: not downloaded is no failure (the app asks); a director that is there but wrong still FAILs.
            checks.append(Check(name, WARN, f"director model: {state.detail}; {why}: the app asks to download it when "
                                            "a direction, a scene start or a caption first needs it",
                                f"or fetch it now: run {BOOTSTRAP} -Models"))  # fmt: skip
            continue
        if state.name == "ltx" and not state.installed and (absent or changed):  # W16c: the app asks for it
            checks.append(Check(name, WARN, f"LTX-2.5 video model: {state.detail}; {why}: the app asks to download it "
                                            "when a scene starts (with the Hugging Face sign-in and its license, in "
                                            "the app)", f"or fetch it now: run {BOOTSTRAP} -Models"))  # fmt: skip
            continue
        if state.installed:
            checks.append(Check(name, OK, state.detail))
            continue
        fix = f"run {BOOTSTRAP} -Models"
        if state.name == "ltx" and not ctx.hf_logged_in():
            fix = (f"accept the license at {LTX_LICENSE_URL}, run {HF_LOGIN}, then {BOOTSTRAP} -Models "
                   "(about 71 GB)")  # fmt: skip
        what = "LTX-2.5 bundle" if state.name == "ltx" else "director bundle"
        checks.append(Check(name, FAIL, f"{what}: {state.detail}", fix))
    return checks


def check_face_detector(ctx: Context) -> Check:
    """The Cast screen's face detector: WARN when missing (the Cast works; boxes are drawn by hand)."""
    from i_am_the_director_now.models.face_detector import YUNET, model_path, sha256_file

    path = model_path(ctx.settings.face_detector_dir)
    name = "models.face-detector"
    fix = f"or fetch it now: run {BOOTSTRAP} -Models"
    if not path.is_file():
        return Check(name, WARN, f"{YUNET.name} is not installed: the app downloads it, after asking, when a Cast "
                                 "photo or a reference picture is added (no: the Cast screen proposes no face boxes; "
                                 "draw them by hand)", fix)  # fmt: skip
    size = path.stat().st_size
    if size != YUNET.size or (ctx.deep and sha256_file(path) != YUNET.sha256):
        return Check(name, WARN, f"{YUNET.name} does not match its pin (the app will not use it)", fix)
    how = "SHA-256 re-verified" if ctx.deep else "size matches its pin"
    return Check(name, OK, f"{YUNET.name} ({YUNET.license}), {how}")


def check_training(ctx: Context) -> Check:
    """Actor LoRA training: the dev transformer and the training environment. WARN when the transformer
    is missing (only training needs it, and the Cast downloads it after asking); never hashes the 42 GB file (the app
    verifies it once at first training)."""
    from i_am_the_director_now.models.manifest import GATED_NOTE, LTX_DEV_TRANSFORMER, fetch_command
    from i_am_the_director_now.models.training_assets import DEV_TRANSFORMER, status
    from i_am_the_director_now.training.environment import is_current

    name = "models.training"
    state = status(ctx.settings)
    file_name = DEV_TRANSFORMER.path.split("/")[-1]
    env = "the training environment is built" if is_current(ctx.settings) else (
        "the training environment is not built yet: Train asks to build it (about 80 MB from PyPI and GitHub)")  # fmt: skip
    fallback = (f"or fetch it now with {fetch_command(LTX_DEV_TRANSFORMER)} ({GATED_NOTE}), or put {file_name} "
                f"({DEV_TRANSFORMER.size:,} bytes, Lightricks/LTX-2.5 at {DEV_TRANSFORMER.revision[:12]}) in "
                f"{ctx.settings.training_models_dir / 'diffusion_models'}")  # fmt: skip
    if state["state"] == "missing":
        return Check(name, WARN, f"{file_name} is not downloaded yet: the app downloads it (about 42 GB) when an actor "
                                 f"LoRA is first trained, after asking; {env}", fallback)  # fmt: skip
    if state["state"] in ("wrong-size", "mismatch"):
        return Check(name, WARN, f"{file_name} does not match its pin: the app downloads it again (about 42 GB) when "
                                 f"an actor LoRA is next trained, after asking; {env}", fallback)  # fmt: skip
    how = "SHA-256 verified" if state["state"] == "verified" else "size matches (SHA-256 checked at the first training)"
    return Check(name, OK, f"{file_name}: {how}; {env}")


def check_picture_training(ctx: Context) -> Check:
    """#71: an actor's picture LoRA training: the FLUX.2 [klein] base 4B transformer and the pinned trainer script, as
    :func:`check_training` reports the video LoRA's files. WARN when either is not there (only the picture LoRA needs
    them, and the Cast downloads them after asking); never hashes the 7.75 GB file (each training does)."""
    from i_am_the_director_now.models.manifest import FLUX2_KLEIN_BASE_TRANSFORMER, fetch_command
    from i_am_the_director_now.training import picture_assets

    name = "models.picture-training"
    state = picture_assets.base_status(ctx.settings)
    script = picture_assets.script_status(ctx.settings)
    file_name = "diffusion_pytorch_model.safetensors"
    what = f"the FLUX.2 [klein] base 4B transformer ({file_name})"
    trainer = ("the trainer script is downloaded" if script == "verified" else
               "the trainer script is not downloaded yet: the same question asks for it (87 KB from GitHub)")  # fmt: skip
    fallback = f"or fetch the transformer now with {fetch_command(FLUX2_KLEIN_BASE_TRANSFORMER)}"
    if state["state"] == "missing":
        return Check(name, WARN, f"{what} is not downloaded yet: the app downloads it (about 7.8 GB) when an actor's "
                                 f"picture LoRA is first trained, after asking; {trainer}", fallback)  # fmt: skip
    if state["state"] in ("wrong-size", "mismatch"):
        return Check(name, WARN, f"{what} does not match its pin: the app downloads it again (about 7.8 GB) when an "
                                 f"actor's picture LoRA is next trained, after asking; {trainer}", fallback)  # fmt: skip
    how = "SHA-256 verified at the last training" if state["state"] == "verified" else (
        "size matches (SHA-256 checked before each training)")  # fmt: skip
    if script != "verified":
        return Check(name, WARN, f"{what}: {how}; {trainer}", "")
    return Check(name, OK, f"{what}: {how}; {trainer}")


def check_image_models(ctx: Context) -> Check:
    """The image-edit models for the starting images and the end-frame hold, as LoRAs are reported: what the image
    slot holds, what Fit would use and what is refused. WARN when none is usable (the app downloads FLUX.2 [klein] when
    something first needs it); reads folder layouts and headers only."""
    from i_am_the_director_now.imagegen import detect

    from i_am_the_director_now.models import layout

    found = detect.installed(ctx.settings)  # overrides\image\ over downloaded\image\, the old places
    name = "models.image"
    models = layout.models_root(ctx.settings)
    where = layout.image_root(layout.overrides_root(models))
    chosen = found.choose()
    refused = [r for r in found.rejected if r.state != detect.REPLACED]
    if chosen is None:
        detail = ("no usable image-edit model: the app downloads FLUX.2 [klein] 4B, after asking, when Generate, Fit's "
                  "outpaint or a keyframe edit first needs it")  # fmt: skip
        if refused:
            detail += "; " + "; ".join(f"{r.id}: {r.reason}" for r in refused[:3])
        return Check(name, WARN, detail, f"put a supported image-edit model (diffusers folder) in {where}\\<name>")
    model = chosen.model
    used = f"image jobs use {model.id}"
    used += " (the first found; a pick in Settings → Models replaces it)"
    moves = sorted({(x.where, x.move_to) for x in (*found.models, *found.loras) if x.move_to})
    if moves:
        return Check(name, WARN, f"{detect.summary(found)}; {used}; in the old layout (used as before): "
                                 + "; ".join(f"{a} -> {b}" for a, b in moves),
                     "move each folder to its new place (" + "; ".join(f"move {a} to {b}" for a, b in moves) + ")")
    status = WARN if refused else OK
    return Check(name, status, f"{detect.summary(found)}; {used}",
                 "fix or remove the refused folder(s): " + "; ".join(r.where or r.id for r in refused[:3])
                 if refused else "")  # fmt: skip


def check_huggingface(ctx: Context, ltx_installed: bool) -> Check:
    if ctx.hf_logged_in():
        return Check("huggingface", OK, "logged in")
    if ltx_installed:
        return Check("huggingface", OK, "not logged in (not needed: the LTX bundle is installed)")
    return Check("huggingface", WARN, "not logged in, or the Hub is unreachable (needed to download the gated LTX bundle)",
                 f"accept the license at {LTX_LICENSE_URL}, then run {HF_LOGIN}")  # fmt: skip


def check_disk(ctx: Context, missing_model_bytes: int, usage: Callable[[Path], Any] = shutil.disk_usage) -> Check:
    free = usage(ctx.root).free
    drive = ctx.root.anchor or str(ctx.root)
    need = missing_model_bytes + DISK_HEADROOM_BYTES
    has, [needed] = _shown(free / GIB, (need / GIB, _one_decimal))
    detail = f"{has} GiB free on {drive}"
    if missing_model_bytes:
        detail += f" ({_gib(missing_model_bytes)} of models still to download)"
    if free < need:
        return Check("disk", FAIL, f"{detail}; {needed} GiB needed", f"free space on {drive}")
    if free < need + DISK_WARN_BYTES:
        return Check("disk", WARN, f"{detail}; little room to spare", f"free space on {drive}")
    return Check("disk", OK, detail)


def check_overrides_setting(ctx: Context) -> Check | None:
    """FAIL for an unknown ``IATDN_DISABLE_OVERRIDES`` value (the app would refuse to start)."""
    from i_am_the_director_now.models.overrides import DISABLE_ENV, OverrideSettingError, disabled_slots

    try:
        disabled_slots(ctx.base_env)
    except OverrideSettingError as exc:
        return Check("overrides", FAIL, str(exc), f"fix or remove the {DISABLE_ENV} environment variable")
    return None


def check_overrides(ctx: Context) -> Check:
    """The override slots (L6: image-edit models in ``overrides\\image\\<model>\\``, their LoRAs inside
    them; the LTX LoRAs found in the old ``overrides\\lora\\`` and image models or LoRAs in U5's top-level ``image\\``
    or ``lora\\<image base>\\`` are flagged with where they belong)."""
    from i_am_the_director_now.models import layout
    from i_am_the_director_now.models.overrides import (
        DISABLED, DISABLED_REASON, KNOWN_FOLDERS, SLOTS, disabled_slots, unknown_entries,
    )  # fmt: skip

    invalid = check_overrides_setting(ctx)
    if invalid is not None:
        return invalid
    disabled = disabled_slots(ctx.base_env)
    root = ctx.settings.models_overrides_dir
    used = sorted(s for s in SLOTS if (root / s).is_dir() and any((root / s).iterdir()))
    # The contained video and language models in overrides\ (the model folders' names only).
    used += [f"{kind}\\{p.name}" for kind in (layout.VIDEO, layout.LANGUAGE) if (root / kind).is_dir()
             for p in sorted((root / kind).iterdir(), key=lambda p: p.name.lower()) if p.is_dir()]  # fmt: skip
    ignored = [s for s in used if s in disabled]
    used = [s for s in used if s not in disabled]
    unknown = unknown_entries(root)
    if unknown:
        return Check("overrides", WARN, "; ".join(r.reason for r in unknown[:3]),
                     rf"move or delete it; known folders: {', '.join(KNOWN_FOLDERS)}")  # fmt: skip
    models = layout.models_root(ctx.settings)
    lora_slot = root / layout.LORA
    old = [(lora_slot, "overrides\\video\\ltx-2.5\\lora\\")] if lora_slot.is_dir() and any(
        p.name not in layout.IMAGE_BASES for p in lora_slot.iterdir()) else []  # fmt: skip
    # The S11-U5 slot folders, U5's lora\ltx-2.5\ and the lock's old folders are old layouts.
    old += [(root / s, f"overrides\\video\\ltx-2.5\\{s}\\") for s in layout.VIDEO_PARTS
            if s not in disabled and (root / s).is_dir() and any((root / s).iterdir())]  # fmt: skip
    if layout.LEGACY_DIRECTOR not in disabled and (root / layout.LEGACY_DIRECTOR).is_dir() and any((root / layout.LEGACY_DIRECTOR).iterdir()):
        old.append((root / layout.LEGACY_DIRECTOR, "overrides\\language\\<model>\\"))
    ltx_loras = layout.lora_base_dir(models, layout.LTX_BASE)
    if ltx_loras.is_dir() and any(ltx_loras.iterdir()):
        old.append((ltx_loras, "downloaded\\video\\ltx-2.5\\lora\\ (the app's) or overrides\\video\\ltx-2.5\\lora\\ (yours)"))
    for legacy, dest in (("ltx", "downloaded\\video\\ltx-2.5\\<slot>\\"),
                         (layout.LEGACY_DIRECTOR, "downloaded\\language\\gemma-4-E2B\\")):  # fmt: skip
        folder = layout.system_root(models) / legacy
        if folder.is_dir() and any(p.name != ".cache" for p in folder.iterdir()):
            old.append((folder, dest))
    image_bases = [p for top in (lora_slot, layout.lora_root(models)) for p in (top / b for b in layout.IMAGE_BASES)
                   if p.is_dir() and any(p.iterdir())]  # fmt: skip
    old += [(p, f"overrides\\image\\{p.name}\\lora\\") for p in image_bases]
    legacy_image = layout.legacy_image_root(models)
    if legacy_image.is_dir() and any(legacy_image.iterdir()):
        old.append((legacy_image, "overrides\\image\\ (by hand) or downloaded\\image\\ (by the app)"))
    if old:
        return Check("overrides", WARN, "; ".join(f"{layout.shown(p, models)} is an old layout (used as before; "
                                                  f"its contents belong in .local\\models\\{d})" for p, d in old),
                     "move the folders as Settings → Models and models.image list them")  # fmt: skip
    off = f"; {DISABLED}: {', '.join(ignored)} ({DISABLED_REASON})" if ignored else ""
    if not used:
        return Check("overrides", OK, f"none (the downloaded models are used){off}")
    return Check("overrides", OK, f"files in {', '.join(used)}; validated at the next start "
                                  f"(see GET /api/state diagnostics.models){off}")  # fmt: skip


# --- state ------------------------------------------------------------------------------------


# Post-S13 W28b: the app deletes a migration's backup once the migrated database started and passed its checks, so a
# backup is there only when a start did not get that far: the fixes name one only when it exists.
NO_BACKUP = "no backup is kept once an update has started cleanly"


def check_database(ctx: Context) -> Check:
    from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION, SchemaTooNew, backup_files, refusal

    db = ctx.settings.state_db_file
    if not db.is_file():
        return Check("database", OK, "no scene database yet (the first start creates it)")
    backups = backup_files(db)
    try:
        # Post-S13 W48a: an earlier build's database (or one of no schema this build knows) is refused, read-only.
        refused = refusal(db)
        version = SCHEMA_VERSION if refused is None else refused.level
        if refused is None:
            conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
            try:
                version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            finally:
                conn.close()
    except sqlite3.Error as exc:
        away = f"move {db.name} away (the next start begins with no history)"
        fix = (f"stop the app; copy the backup {backups[-1].name} over {db.name}, or {away}" if backups
               else f"stop the app and {away}")  # fmt: skip
        return Check("database", FAIL, f"cannot read {db.name}: {exc}", fix)
    if refused is not None and not isinstance(refused, SchemaTooNew):
        return Check("database", FAIL, refused.fact, refused.fix)
    if version == 0:
        return Check("database", OK, "an empty scene database (the next start creates its tables)")
    if version == SCHEMA_VERSION:
        return Check("database", OK, f"schema version {version} (current)")
    if version < SCHEMA_VERSION:
        return Check("database", OK, f"schema version {version}; the next start migrates it to {SCHEMA_VERSION} "
                                     "after saving a backup, and deletes the backup once the migrated database "
                                     "passed its checks")  # fmt: skip
    mine = [b for b in backups if b.name.startswith(f"{db.name}.v{SCHEMA_VERSION}-")]
    fix = (f"update the app again, or copy the backup {mine[-1].name} over {db.name} (kept because the newer "
           "version's start did not pass its checks)" if mine
           else f"update the app again (git pull, then scripts\\start.ps1): an older version cannot open a database a newer "
                f"version changed, and {NO_BACKUP}")  # fmt: skip
    return Check("database", FAIL, f"schema version {version} is newer than this version supports ({SCHEMA_VERSION})",
                 fix)


def tree_bytes(root: Path) -> int:
    total = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if not os.path.islink(os.path.join(dirpath, d))]
        for name in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
            except OSError:
                pass
    return total


def check_media(ctx: Context) -> Check:
    """The scenes' size, for the record: the app keeps them until the user deletes them (W85, ADR 0011), so there is
    no ceiling to check; the drive's free space is :func:`check_disk`'s."""
    media = ctx.settings.media_dir
    used = tree_bytes(media) if media.is_dir() else 0
    return Check("media", OK, f"{used / (1 << 20):.0f} MiB of scenes, kept until you delete them")


def probe_app(port: int) -> str | None:
    """Our app's version when it answers on the port, else None."""
    try:
        with urllib.request.urlopen(f"http://{LOOPBACK_HOST}:{port}/api/health", timeout=3) as response:
            data = json.loads(response.read(4096).decode("utf-8"))
    except (OSError, ValueError, urllib.error.URLError):
        return None
    if isinstance(data, dict) and data.get("status") == "ok" and "version" in data:
        return str(data["version"])
    return None


def check_port(ctx: Context, probe: Callable[[int], str | None] = probe_app) -> Check:
    port = ctx.port
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((LOOPBACK_HOST, port))
        free = True
    except OSError:
        free = False
    finally:
        sock.close()
    if free:
        return Check("port", OK, f"{LOOPBACK_HOST}:{port} is free")
    version = probe(port)
    if version is not None:
        return Check("port", WARN, f"the app (version {version}) is already running at http://{LOOPBACK_HOST}:{port}/",
                     "use it, or stop it with Ctrl+C in its console")  # fmt: skip
    return Check("port", FAIL, f"{LOOPBACK_HOST}:{port} is in use by another program",
                 rf"start on another port: pwsh -NoProfile -File scripts\start.ps1 -Port <port>")  # fmt: skip


# --- driver -------------------------------------------------------------------------------------


def run_checks(ctx: Context, emit: Callable[[Check], None]) -> list[Check]:
    """All checks, in order; each is emitted as soon as it is known."""
    results: list[Check] = []

    def add(check: Check) -> None:
        results.append(check)
        emit(check)

    def guarded(name: str, fn: Callable[[], Check | list[Check]]) -> None:
        try:
            out = fn()
        except Exception as exc:  # noqa: BLE001 - one broken check must not hide the others
            add(Check(name, FAIL, f"check failed: {type(exc).__name__}: {exc}"[:400], f"run {BOOTSTRAP}"))
            return
        for check in out if isinstance(out, list) else [out]:
            add(check)

    guarded("python", lambda: check_python(ctx))
    guarded("venv-sync", lambda: check_venv_sync(ctx))
    guarded("pip-check", lambda: check_pip(ctx))
    guarded("uv", lambda: check_uv(ctx))
    guarded("llama.cpp", lambda: check_llama(ctx))
    guarded("ffmpeg", lambda: check_ffmpeg(ctx))
    guarded("web", lambda: check_web(ctx))
    guarded("gpu", lambda: check_gpu(ctx))
    guarded("ram", lambda: check_ram(ctx))
    guarded("commit", lambda: check_commit(ctx))
    states: list[BundleState] = []
    try:
        states = bundle_states(ctx)
    except Exception as exc:  # noqa: BLE001
        add(Check("models", FAIL, f"cannot read the model pins: {type(exc).__name__}: {exc}"[:400],
                  "restore models.lock.json from Git"))  # fmt: skip
    guarded("disk", lambda: check_disk(ctx, sum(s.missing_bytes for s in states)))
    if states:
        guarded("models", lambda: check_models(ctx, states))
    guarded("models.face-detector", lambda: check_face_detector(ctx))
    guarded("models.training", lambda: check_training(ctx))
    guarded("models.picture-training", lambda: check_picture_training(ctx))
    guarded("models.image", lambda: check_image_models(ctx))
    ltx = next((s for s in states if s.name == "ltx"), None)
    guarded("huggingface", lambda: check_huggingface(ctx, bool(ltx and ltx.installed)))
    guarded("overrides", lambda: check_overrides(ctx))
    guarded("database", lambda: check_database(ctx))
    guarded("media", lambda: check_media(ctx))
    guarded("port", lambda: check_port(ctx))
    return results


EXIT_ALREADY_RUNNING = 3  # ``--preflight`` found the app answering on the port


def already_running(checks: list[Check]) -> bool:
    """Whether the port check found this app answering there."""
    return any(c.name == "port" and c.status == WARN for c in checks)


def run_preflight(ctx: Context, emit: Callable[[Check], None]) -> list[Check]:
    """What start.ps1 needs before launching: the model bundles, the port and the scene database (post-S13 W48a: one
    from an earlier build stops the start, read-only). Prints only failures and
     the app already running on the port, which start.ps1 then does not start again."""
    setting = check_overrides_setting(ctx)
    checks = check_models(ctx) + [check_port(ctx), check_database(ctx)] + ([setting] if setting is not None else [])
    for check in checks:
        if check.status == FAIL or already_running([check]):
            emit(check)
    return checks


EXIT_SETUP_NEEDED = 1  # ``--install-check``: the installation is missing or out of date (start.ps1 runs setup)


def install_checks(ctx: Context) -> list[Check]:
    """What setup installs, compared with the pins: the ``.venv`` interpreter, the pinned uv, ``.venv`` against
    ``uv.lock`` and ``pyproject.toml`` (``uv sync --check --offline``), the pinned llama.cpp, the recorded FFmpeg and
    ``web\\dist`` against its sources. Local and offline: files are read and hashed, uv runs offline, nothing else runs
    and nothing is written (``uv sync --check`` may only touch uv's cache under ``.local\\cache\\uv``)."""
    checks: list[Check] = []
    for name, check in (("python", check_python), ("uv", check_uv), ("venv-sync", check_venv_sync),
                        ("llama.cpp", check_llama), ("ffmpeg", check_ffmpeg_recorded),
                        ("web", lambda c: check_web(c, ask_node=False))):  # fmt: skip
        try:
            checks.append(check(ctx))
        except Exception as exc:  # noqa: BLE001 - a check that cannot tell counts as out of date
            checks.append(Check(name, FAIL, f"check failed: {type(exc).__name__}: {exc}"[:400], f"run {BOOTSTRAP}"))
    return checks


def run_install_check(ctx: Context, say: Callable[[str], None]) -> int:
    """start.ps1's first step: whether this app already answers on the port (:data:`EXIT_ALREADY_RUNNING`: start
    changes nothing), else whether setup must run (:data:`EXIT_SETUP_NEEDED`, with one line per thing out of date) or
    not (0). Read-only and offline (:func:`install_checks`; the port is only bound, and probed on the loopback when
    taken)."""
    port = check_port(ctx)
    stale = [c for c in install_checks(ctx) if c.status == FAIL]
    if already_running([port]):
        say(port.line())
        if stale:
            say(f"The installation is out of date ({', '.join(c.name for c in stale)}): close the app, then start it "
                "again, and the start brings it up to date first.")  # fmt: skip
        return EXIT_ALREADY_RUNNING
    for check in stale:
        say(f"  out of date: {check.name}: {check.detail}")
    return EXIT_SETUP_NEEDED if stale else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m i_am_the_director_now.doctor")
    parser.add_argument("--deep", action="store_true", help="re-hash every model file (about 75 GB)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--preflight", action="store_true", help="start.ps1: models, port and database only")
    parser.add_argument("--install-check", action="store_true",
                        help="start.ps1: whether setup must run first (the app running on the port: exit 3)")
    args = parser.parse_args(argv)

    def emit(check: Check) -> None:
        print(check.line(), flush=True)

    if args.install_check:  # the installation only: no state root, no database, no models
        ctx = Context(Settings(repo_root=find_repo_root(), port=args.port), run=run_command, port=args.port)
        return run_install_check(ctx, lambda line: print(line, flush=True))

    try:  # the app's own resolution, IATDN_STATE_ROOT included: an unusable value stops start.ps1 here
        settings = load_settings(args.port, repo_root=find_repo_root())
    except StateRootError as exc:
        emit(Check("state-root", FAIL, str(exc), f"fix or remove the {STATE_ROOT_ENV} environment variable"))
        return 1
    ctx = Context(settings, deep=args.deep, port=args.port)
    if args.preflight:
        checks = run_preflight(ctx, emit)
        if already_running(checks):  # start.ps1 starts no second copy (whatever else failed)
            return EXIT_ALREADY_RUNNING
    else:
        print(f"I Am the Director Now {__version__} - {ctx.root}", flush=True)
        if settings.state_root is not None:
            emit(Check("state-root", OK, f"database, media, logs and prompt edits under {settings.state_root} "
                                         f"({STATE_ROOT_ENV})"))  # fmt: skip
        checks = run_checks(ctx, emit)
    return 1 if any(c.status == FAIL for c in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
