"""Scratch clones for the setup scripts' contracts (``test_start_script.py``, ``test_bootstrap_script.py``; loaded by
path there).

A scratch clone holds the real script under test, copied byte for byte, beside stand-ins for everything it runs: fake
console programs (``uv.exe``, ``git.exe``, ``ffmpeg.exe``, a ``.venv`` python, ...) that record each call and answer
from a plan file, and fake sibling scripts. No real setup and no download can happen, by construction:

* the scratch clone has its own ``components.lock.toml`` (:func:`write_components_lock`) whose every download address is
  :data:`DEAD`, a closed loopback port, and every pinned hash belongs to a fake;
* the scripts run with ``PATH`` holding only the fakes' folder and the Windows system folder, and with every proxy
  variable set to :data:`DEAD`;
* a test that would need anything else is skipped (no PowerShell 7, or no launcher to make a fake program with).

A fake program is a real ``.exe``: pip's script launcher (``pip/_vendor/distlib/t64.exe``, what pip puts in a venv's
``Scripts`` folder) followed by a ``#!`` line naming this PC's base Python and a zip holding the fake's
``__main__.py``, so a script that runs a program by its path (``.local\\tools\\uv\\uv.exe``, ``.venv\\Scripts\\python.exe``)
runs the fake. Every call is a line ``[name, [args...]]`` in :attr:`Rig.log`.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PWSH = shutil.which("pwsh")
NO_WINDOW = 0x08000000
DEAD = "http://127.0.0.1:9/"  # the discard port: nothing listens there, so every download fails at once
TIMEOUT_S = 120.0  # a hang bound, not an expected duration
BASE_PYTHON = Path(getattr(sys, "_base_executable", sys.executable))
SYSTEM32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
LTX_COMMIT = "0123456789abcdef0123456789abcdef01234567"
FFMPEG_VERSION = "0.0-test"
NODE_VERSION = "v24.0.0"
CHECKOUT_VENV_MARKER = "iatdn-checkout-venv.json"  # tests/checkout_venv.py MARKER (checked by the tests)


def launcher_stub() -> Path | None:
    """pip's console-script launcher, or None (then the script contracts are skipped)."""
    try:
        import pip._vendor.distlib as distlib
    except ImportError:
        return None
    stub = Path(distlib.__file__).parent / "t64.exe"
    return stub if stub.is_file() else None


def skip_reason() -> str | None:
    if sys.platform != "win32":
        return "the setup scripts are Windows scripts"
    if PWSH is None:
        return "PowerShell 7 (pwsh) is not on PATH"
    if launcher_stub() is None:
        return "pip's script launcher (pip/_vendor/distlib/t64.exe) is not installed: no fake programs can be made"
    return None


HEADER = '''\
import json, os, sys
LOG, PLAN, NAME = {log!r}, {plan!r}, {name!r}
def plan(key, default=None):
    try:
        with open(PLAN, encoding="utf-8") as f:
            return json.load(f).get(key, default)
    except OSError:
        return default
args = sys.argv[1:]
with open(LOG, "a", encoding="utf-8") as f:
    f.write(json.dumps([NAME, args]) + "\\n")
'''


def snapshot(root: Path) -> dict[str, tuple[bool, int, int]]:
    """Every path below ``root`` with whether it is a folder, its size and its modification time."""
    out = {}
    for path in sorted(root.rglob("*")):
        st = path.lstat()
        out[path.relative_to(root).as_posix()] = (path.is_dir(), 0 if path.is_dir() else st.st_size, st.st_mtime_ns)
    return out


class Rig:
    """A scratch clone ``root/repo`` with the fakes' folder ``root/bin``, the call log and the plan."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.repo = root / "repo"
        self.bin = root / "bin"
        self.log = root / "calls.jsonl"
        self.plan_file = root / "plan.json"
        for folder in (self.repo / "scripts", self.bin):
            folder.mkdir(parents=True, exist_ok=True)
        self.log.write_text("", encoding="utf-8")
        self.plan()

    # -- fakes ---------------------------------------------------------------------------------------------------------

    def plan(self, **answers) -> None:
        self.plan_file.write_text(json.dumps(answers), encoding="utf-8")

    def fake_exe(self, path: Path, name: str, body: str) -> Path:
        """A console program at ``path`` that records its call as ``name`` and then runs ``body`` (Python)."""
        script = HEADER.format(log=str(self.log), plan=str(self.plan_file), name=name) + body
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("__main__.py", script)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(launcher_stub().read_bytes() + f'#!"{BASE_PYTHON}" -I\n'.encode() + archive.getvalue())
        return path

    def fake_script(self, name: str, body: str = "") -> Path:
        """A sibling PowerShell script ``scripts/<name>`` that records its call (with its arguments) and runs ``body``."""
        log = str(self.log).replace("'", "''")
        text = (f"$line = ConvertTo-Json -Compress -InputObject @('{name}', @($args))\n"
                f"Add-Content -LiteralPath '{log}' -Value $line -Encoding utf8NoBOM\n{body}\nexit 0\n")  # fmt: skip
        path = self.repo / "scripts" / name
        path.write_text(text, encoding="utf-8")
        return path

    def copy_script(self, name: str) -> Path:
        """The real ``scripts/<name>``, byte for byte."""
        target = self.repo / "scripts" / name
        shutil.copyfile(REPO / "scripts" / name, target)
        return target

    def calls(self, name: str | None = None) -> list[list[str]]:
        """Each recorded call: its arguments (of program ``name``), or ``[name, *arguments]`` of every program."""
        lines = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines() if line.strip()]
        if name is not None:
            return [args for who, args in lines if who == name]
        return [[who, *args] for who, args in lines]

    # -- running a script -------------------------------------------------------------------------------------------------

    def env(self, path: list[Path] | None = None) -> dict[str, str]:
        drop = ("PYTHON", "IATDN_", "VIRTUAL_ENV", "CONDA_", "UV_", "GIT_", "NPM_CONFIG_", "HTTP_PROXY", "HTTPS_PROXY",
                "ALL_PROXY", "NO_PROXY")  # fmt: skip
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(drop)}
        folders = path if path is not None else [self.bin, SYSTEM32]
        env["PATH"] = os.pathsep.join(str(p) for p in folders)
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            env[key] = DEAD
        tmp = self.root / "tmp"
        tmp.mkdir(exist_ok=True)
        env["TEMP"] = env["TMP"] = str(tmp)
        return env

    def run(self, script: str, *args: str, path: list[Path] | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [PWSH, "-NoProfile", "-NonInteractive", "-File", str(self.repo / "scripts" / script), *args],
            cwd=self.repo, env=self.env(path), capture_output=True, text=True, timeout=TIMEOUT_S,
            creationflags=NO_WINDOW,
        )  # fmt: skip


# -- bootstrap's world ----------------------------------------------------------------------------------------------


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_components_lock(rig: Rig, uv_sha256: str) -> dict:
    """The scratch clone's pins: every download address is DEAD, every hash a fake's."""
    pins = {
        "uv": {"version": "0.0.0-test", "url": f"{DEAD}uv.zip", "archive_sha256": "0" * 64, "exe_sha256": uv_sha256,
               "install_dir": ".local/tools/uv"},
        "ltx": {"repository": f"{DEAD}LTX-2.git", "tag": "v0-test", "commit": LTX_COMMIT,
                "source_checkout": ".local/upstream/LTX-2"},
        "llama_cpp": {"release_tag": "v0-test", "binary_build_tag": "b0", "asset": "llama-test.zip",
                      "url": f"{DEAD}llama-test.zip", "archive_sha256": "1" * 64, "install_dir": ".local/tools/llama",
                      "server": "llama-server.exe"},
        "ffmpeg": {"version": FFMPEG_VERSION, "default_dir": str(rig.root / "no-ffmpeg"), "ffmpeg_sha256": "2" * 64,
                   "ffprobe_sha256": "3" * 64, "required_encoders": ["libx264", "aac"],
                   "state_file": ".local/config/ffmpeg.json", "install_dir": ".local/tools/ffmpeg",
                   "archive_url": f"{DEAD}ffmpeg.zip", "archive_bytes": 1, "archive_sha256": "4" * 64,
                   "archive_root": "ffmpeg-test"},
    }  # fmt: skip
    lines = ['schema = "i-am-the-director-now.components.v1"']
    for section, values in pins.items():
        lines.append(f"\n[{section}]")
        lines += [f"{key} = {json.dumps(value)}" for key, value in values.items()]
    (rig.repo / "components.lock.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pins


def make_venv(rig: Rig, *, test_tools: bool) -> Path:
    """A real ``.venv`` (no pip) that imports this checkout's ``src`` and a fake ``pip`` (and, ``test_tools``, a fake
    ``pytest``: the dev group's mark) from a folder of the rig: nothing of an installed environment."""
    venv = rig.repo / ".venv"
    subprocess.run([str(BASE_PYTHON), "-I", "-m", "venv", "--without-pip", str(venv)], check=True,
                   creationflags=NO_WINDOW, timeout=TIMEOUT_S)  # fmt: skip
    site = rig.root / "fake-site"
    (site / "pip").mkdir(parents=True, exist_ok=True)
    (site / "pip" / "__init__.py").write_text("", encoding="utf-8")
    (site / "pip" / "__main__.py").write_text("print('No broken requirements found.')\n", encoding="utf-8")
    if test_tools:
        (site / "pytest").mkdir(exist_ok=True)
        (site / "pytest" / "__init__.py").write_text("", encoding="utf-8")
    (venv / "Lib" / "site-packages" / "scratch.pth").write_text(f"{REPO / 'src'}\n{site}\n", encoding="utf-8")
    return venv / "Scripts" / "python.exe"


UV_BODY = '''\
if "sync" in args and "--check" in args:
    sys.exit(plan("uv_check", 0))
sys.exit(0)
'''
GIT_BODY = '''\
if "rev-parse" in args:
    print(plan("ltx_commit", ""))
elif "--version" in args:
    print("git version 0 (fake)")
sys.exit(0)
'''
FFMPEG_BODY = '''\
if "-version" in args:
    print("ffmpeg version {version} Copyright (c) fake")
elif "-encoders" in args:
    print(" V....D libx264              fake\\n A....D aac                  fake")
sys.exit(0)
'''.replace("{version}", FFMPEG_VERSION)
NODE_BODY = f'print("{NODE_VERSION}")\nsys.exit(0)\n'


def installed_world(rig: Rig, *, test_tools: bool = True) -> Path:
    """A scratch clone that bootstrap finds fully installed and current: a usable ``.venv``, the pinned (fake) uv,
    LTX source, llama.cpp and FFmpeg, and ``web\\dist`` built from the current sources. Returns the venv's python."""
    from i_am_the_director_now import ops
    from i_am_the_director_now.media import ffmpeg_setup

    rig.copy_script("bootstrap.ps1")
    rig.fake_script("doctor.ps1")
    rig.plan(uv_check=0, ltx_commit=LTX_COMMIT)
    python = make_venv(rig, test_tools=test_tools)
    uv = rig.fake_exe(rig.repo / ".local" / "tools" / "uv" / "uv.exe", "uv", UV_BODY)
    pins = write_components_lock(rig, sha256(uv))
    rig.fake_exe(rig.bin / "git.exe", "git", GIT_BODY)
    (rig.repo / ".local" / "upstream" / "LTX-2" / ".git").mkdir(parents=True)
    llama = rig.repo / ".local" / "tools" / "llama"
    llama.mkdir(parents=True)
    (llama / "llama-server.exe").write_bytes(b"server")
    (llama / "SHA256SUMS").write_text(f"# archive {'1' * 64}\n{sha256(llama / 'llama-server.exe')}  llama-server.exe\n",
                                      encoding="utf-8")  # fmt: skip
    tools = rig.repo / ".local" / "tools" / "ffmpeg" / "bin"
    for exe in ("ffmpeg.exe", "ffprobe.exe"):
        rig.fake_exe(tools / exe, exe, FFMPEG_BODY)
    record = ffmpeg_setup.record(tools, f"ffmpeg version {FFMPEG_VERSION} Copyright (c) fake", pins["ffmpeg"],
                                 "downloaded")  # fmt: skip
    ffmpeg_setup.write_record(rig.repo / ".local" / "config" / "ffmpeg.json", record)
    for rel, text in (("package.json", "{}"), ("src/main.tsx", "one"), ("dist/index.html", "<p>")):
        (rig.repo / "web" / rel).parent.mkdir(parents=True, exist_ok=True)
        (rig.repo / "web" / rel).write_text(text, encoding="utf-8")
    ops.write_web_stamp(rig.repo, NODE_VERSION)
    return python
