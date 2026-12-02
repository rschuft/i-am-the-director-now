"""doctor: one line per check, OK/WARN/FAIL with a fix, exit 1 on any FAIL; read-only, token never read."""

import hashlib
import json
import math
import shutil
import socket
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from i_am_the_director_now import device_memory, doctor, ops
from i_am_the_director_now.doctor import FAIL, OK, WARN, Check, CommandResult, Context
from i_am_the_director_now.models.manifest import (
    BUNDLE_SPECS,
    IMAGE_SPECS,
    TRAINING_SPECS,
    VIDEO_OPTION_SPECS,
    VERIFIED,
    LockedBundle,
    LockedFile,
    ModelLock,
    resolved_entry,
    write_bundle_manifest,
)
from i_am_the_director_now.persistence.migrations import SCHEMA_VERSION
from i_am_the_director_now.settings import Settings

REPO = Path(__file__).resolve().parents[2]
REVISION = {"director": "0314792d7f1f7e229411f620751375812bb9faf2", "ltx": "49b093a39c19169a8a81721dcc541e07e945232f",
            "duration-head": "49b093a39c19169a8a81721dcc541e07e945232f",  # post-S13 D6: optional
            "birefnet": "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",  # post-S13 C2c: optional
            # post-S13 L6: the system image-edit models and LoRAs (optional, fetched only on request)
            **{s.name: s.revision for s in IMAGE_SPECS},
            **{s.name: s.revision for s in TRAINING_SPECS},  # W10: the dev transformer (models.training reports it)
            **{s.name: s.revision for s in VIDEO_OPTION_SPECS}}  # S14: the official NVFP4 transformer (optional)


class Runner:
    """Records commands; answers from a {program-name: CommandResult | callable} table."""

    def __init__(self, answers: dict | None = None) -> None:
        self.answers = answers or {}
        self.calls: list[tuple[list[str], bool]] = []

    def __call__(self, args, timeout_s, env=None, quiet=False) -> CommandResult:
        args = list(args)
        self.calls.append((args, quiet))
        key = Path(args[0]).name.lower()
        answer = self.answers.get(key) or self.answers.get(" ".join([key, *args[1:3]]))
        if callable(answer):
            return answer(args)
        return answer or CommandResult(None, "not found")


def _clone(tmp_path: Path) -> Path:
    root = tmp_path / "clone"
    root.mkdir(parents=True)
    shutil.copy(REPO / "components.lock.toml", root / "components.lock.toml")
    return root


def _ctx(root: Path, runner: Runner | None = None, **kw) -> Context:
    kw.setdefault("base_env", {"PATH": ""})
    return Context(Settings(root), run=runner or Runner(), **kw)


def _install_models(root: Path, installed=("director", "ltx", "duration-head", "birefnet"),
                    lock_only=()) -> dict[str, list[Path]]:  # fmt: skip
    """Small stand-in files with a models.lock.json and a verified bundles.json."""
    lock = ModelLock({})
    entries, paths = {}, {}
    for name, spec in BUNDLE_SPECS.items():
        files, local = [], []
        bundle_root = root.joinpath(".local", "models", "downloaded", *spec.directory.split("/"))
        for i, rel in enumerate(spec.files):
            data = f"{name}-{i}".encode() * (i + 1)
            files.append(LockedFile(rel, len(data), hashlib.sha256(data).hexdigest(), VERIFIED))
            path = bundle_root.joinpath(*spec.local(rel).split("/"))  # post-S13 L7: its place in the layout
            if name in installed or name in lock_only:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            local.append(path)
        bundle = LockedBundle(spec.label, spec.repo_id, REVISION[name], spec.gated, tuple(files))
        lock.bundles[name] = bundle
        if name in installed:
            entries[name] = resolved_entry(name, bundle, bundle_root, "2026-11-18T00:00:00Z")
        paths[name] = local
    lock.save(root / "models.lock.json")
    if entries:
        write_bundle_manifest(root / ".local" / "models" / "bundles.json", entries)
    return paths


def test_lines_are_one_per_check_with_the_fix_only_when_not_ok() -> None:
    assert Check("gpu", OK, "RTX", "ignored").line() == "OK    gpu: RTX"
    assert Check("web", FAIL, "missing", "run bootstrap").line() == "FAIL  web: missing  -> fix: run bootstrap"
    assert "\n" not in Check("x", WARN, "a", "b").line()


def test_doctor_and_ops_never_import_torch_or_the_app() -> None:
    code = ("import sys, i_am_the_director_now.doctor, i_am_the_director_now.ops; "
            "print(any(m in sys.modules for m in ('torch', 'fastapi', 'uvicorn')))")  # fmt: skip
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True,
                         creationflags=0x08000000)  # fmt: skip
    assert out.stdout.strip() == "False"


# --- models ---------------------------------------------------------------------------------


def test_models_ok_by_size_and_deep_rehash_finds_a_changed_file(tmp_path) -> None:
    root = _clone(tmp_path)
    paths = _install_models(root)
    ctx = _ctx(root)
    checks = doctor.check_models(ctx)
    assert [(c.name, c.status) for c in checks] == [("models.director", OK), ("models.ltx", OK),
                                                    ("models.duration-head", OK), ("models.birefnet", OK),
                                                    *((f"models.{s.name}", OK)
                                                      for s in (*IMAGE_SPECS, *VIDEO_OPTION_SPECS))]  # fmt: skip
    assert "sizes match" in checks[1].detail
    # Post-S13 L6: the system image-edit models are fetched only on request: not installed is no problem.
    assert all("not installed (fetched only on request" in c.detail for c in checks[4:])
    data = paths["ltx"][2].read_bytes()
    paths["ltx"][2].write_bytes(bytes([data[0] ^ 1]) + data[1:])  # same size, different bytes
    assert doctor.check_models(ctx)[1].status == OK  # not re-hashed by default
    deep = doctor.check_models(_ctx(root, deep=True))
    assert deep[1].status == FAIL and "SHA-256 differs" in deep[1].detail and "-Models" in deep[1].fix


def test_a_missing_ltx_bundle_is_a_warning_the_app_asks_for_not_a_failure(tmp_path) -> None:
    """W16c (the Owner: "We don't need it in the setup instructions ... if the app just supports the condition"): the
    gated video model not downloaded yet does not block the start; the app asks for it (sign-in and license in the app)."""
    root = _clone(tmp_path)
    _install_models(root, installed=("director",))
    runner = Runner({"hf.exe": CommandResult(1, "")})
    ctx = _ctx(root, runner)
    states = doctor.bundle_states(ctx)
    ltx = next(s for s in states if s.name == "ltx")
    assert not ltx.installed and ltx.missing_bytes == sum(f.bytes for f in ModelLock.load(root / "models.lock.json")
                                                            .bundles["ltx"].files)  # fmt: skip
    (director, ltx_check, _head, _birefnet, *_image) = doctor.check_models(ctx, states)
    assert director.status == OK
    assert ltx_check.status == WARN and "not installed" in ltx_check.detail
    assert "not downloaded yet: the app asks to download it when a scene starts" in ltx_check.detail
    assert "auth login" not in ltx_check.line() and "bootstrap.ps1 -Models" in ltx_check.fix  # only the fallback
    hf = doctor.check_huggingface(ctx, ltx_installed=False)
    assert hf.status == WARN and "not logged in" in hf.detail


def test_hub_login_is_only_an_exit_code_with_output_discarded(tmp_path) -> None:
    root = _clone(tmp_path)
    runner = Runner({"hf.exe": CommandResult(0, "")})
    ctx = _ctx(root, runner)
    assert doctor.check_huggingface(ctx, ltx_installed=False).status == OK
    assert doctor.check_huggingface(ctx, ltx_installed=True).detail == "logged in"
    hf_calls = [(args, quiet) for args, quiet in runner.calls if Path(args[0]).name == "hf.exe"]
    assert hf_calls == [([str(root / ".venv" / "Scripts" / "hf.exe"), "auth", "whoami"], True)]  # once, quiet
    # The real runner never captures quiet output.
    assert doctor.run_command([sys.executable, "-I", "-c", "print('secret')"], 30, None, True) == CommandResult(0, "")


def test_files_present_but_unverified_fail_and_another_verified_version_is_left_to_the_app(tmp_path) -> None:
    root = _clone(tmp_path)
    _install_models(root, installed=("director",), lock_only=("ltx",))
    ctx = _ctx(root, Runner({"hf.exe": CommandResult(0, "")}))
    ltx = doctor.check_models(ctx)[1]
    assert ltx.status == FAIL and "not verified" in ltx.detail and ltx.fix.endswith("-Models")
    manifest = root / ".local" / "models" / "bundles.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["bundles"]["director"]["bundle_id"] = "director@ffffffffffff"
    manifest.chmod(0o666)
    manifest.write_text(json.dumps(data), encoding="utf-8")
    director = doctor.check_models(ctx)[0]
    # Another version than the pin (what an update leaves): the app asks for the pinned one (test_model_pin_change.py).
    assert director.status == WARN and "not the pinned" in director.detail and "the app asks" in director.detail


def test_preflight_prints_only_failures(tmp_path, capsys) -> None:
    root = _clone(tmp_path)
    _install_models(root)
    lines: list[str] = []
    checks = doctor.run_preflight(_ctx(root, port=_free_port()), lambda c: lines.append(c.line()))
    assert all(c.status == OK for c in checks) and lines == []
    root = _clone(tmp_path / "b")
    _install_models(root, installed=())
    checks = doctor.run_preflight(_ctx(root, Runner({"hf.exe": CommandResult(0, "")}), port=_free_port()),
                                  lambda c: lines.append(c.line()))  # fmt: skip
    # Post-S13 D6 / C2c: the duration head and BiRefNet are optional (WARN); L6: the image models on request (OK).
    # W16c: the gated video model not downloaded yet is a WARN (the app asks at the first scene): start.ps1 starts.
    # W17: so is the director's model (the first direction, scene start or caption asks): nothing is printed.
    assert [c.status for c in checks] == [WARN, WARN, WARN, WARN,
                                          *(OK for _ in (*IMAGE_SPECS, *VIDEO_OPTION_SPECS)), OK, OK]
    assert lines == []
    assert "the app asks to download it" in checks[0].detail and "-Models" in checks[0].fix


# --- environment ------------------------------------------------------------------------------


def test_venv_sync_accepts_either_dev_or_runtime_sync_and_fails_otherwise(tmp_path) -> None:
    root = _clone(tmp_path)
    uv = root / ".local" / "tools" / "uv" / "uv.exe"
    ctx = _ctx(root)
    assert doctor.check_venv_sync(ctx).status == FAIL  # uv not installed
    uv.parent.mkdir(parents=True)
    uv.write_bytes(b"uv")

    def answer(code_dev, code_runtime, last="error: The environment is outdated"):
        return Runner({"uv.exe": lambda args: CommandResult(code_runtime if "--no-dev" in args else code_dev, last)})

    runner = answer(0, 1)
    check = doctor.check_venv_sync(_ctx(root, runner))
    assert check.status == OK and "dev group" in check.detail
    args = runner.calls[0][0]
    assert args[1:5] == ["sync", "--locked", "--check", "--offline"] and "--no-managed-python" in args
    assert doctor.check_venv_sync(_ctx(root, answer(1, 0))).detail.startswith(".venv matches uv.lock (runtime")
    failed = doctor.check_venv_sync(_ctx(root, answer(1, 1)))
    assert failed.status == FAIL and "outdated" in failed.detail and "bootstrap.ps1" in failed.fix


def test_uv_and_llama_hashes_are_verified_against_the_pins(tmp_path, monkeypatch) -> None:
    root = _clone(tmp_path)
    ctx = _ctx(root)
    pins = ctx.components()
    uv = root / ".local" / "tools" / "uv" / "uv.exe"
    uv.parent.mkdir(parents=True)
    uv.write_bytes(b"not uv")
    assert doctor.check_uv(ctx).status == FAIL
    monkeypatch.setitem(pins["uv"], "exe_sha256", hashlib.sha256(b"not uv").hexdigest())
    assert doctor.check_uv(ctx).status == OK

    llama = root / ".local" / "tools" / "llama"
    assert doctor.check_llama(ctx).status == FAIL
    llama.mkdir(parents=True)
    files = {pins["llama_cpp"]["server"]: b"server", "ggml.dll": b"ggml"}
    for name, data in files.items():
        (llama / name).write_bytes(data)
    sums = [f"# archive {pins['llama_cpp']['archive_sha256']}"] + [
        f"{hashlib.sha256(d).hexdigest()}  {n}" for n, d in files.items()
    ]
    (llama / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    ok = doctor.check_llama(ctx)
    assert ok.status == OK and "2 files" in ok.detail
    (llama / "ggml.dll").write_bytes(b"changed")
    bad = doctor.check_llama(ctx)
    assert bad.status == FAIL and "ggml.dll" in bad.detail


def test_ffmpeg_identity_encoders_and_hash(tmp_path, monkeypatch) -> None:
    root = _clone(tmp_path)
    bindir = tmp_path / "ffmpeg"
    bindir.mkdir()
    (bindir / "ffmpeg.exe").write_bytes(b"ffmpeg")
    (bindir / "ffprobe.exe").write_bytes(b"ffprobe")
    state = root / ".local" / "config" / "ffmpeg.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"ffmpeg": str(bindir / "ffmpeg.exe"), "ffprobe": str(bindir / "ffprobe.exe")}),
                     encoding="utf-8")  # fmt: skip
    encoders = " V....D libx264              libx264 H.264\n A....D aac                  AAC\n"

    def answer(args):
        if "-version" in args:
            return CommandResult(0, "ffmpeg version 8.0.1-full_build-www.gyan.dev Copyright\n")
        return CommandResult(0, encoders)

    ctx = _ctx(root, Runner({"ffmpeg.exe": answer}))
    warn = doctor.check_ffmpeg(ctx)
    assert warn.status == WARN and "differs" in warn.detail  # right version, other binary
    pins = ctx.components()["ffmpeg"]
    monkeypatch.setitem(pins, "ffmpeg_sha256", hashlib.sha256(b"ffmpeg").hexdigest())
    monkeypatch.setitem(pins, "ffprobe_sha256", hashlib.sha256(b"ffprobe").hexdigest())
    assert doctor.check_ffmpeg(ctx).status == OK
    encoders = " V....D libx264              libx264 H.264\n"
    missing = doctor.check_ffmpeg(ctx)
    assert missing.status == FAIL and "aac" in missing.detail and "-FFmpegDir" in missing.fix
    state.unlink()
    assert doctor.check_ffmpeg(ctx).status == FAIL


def test_web_needs_node_only_when_dist_is_missing_or_stale(tmp_path) -> None:
    root = _clone(tmp_path)
    web = root / "web"
    (web / "src").mkdir(parents=True)
    (web / "src" / "main.tsx").write_text("one", encoding="utf-8")
    runner = Runner({"node": CommandResult(None, "not found")})
    missing = doctor.check_web(_ctx(root, runner))
    assert missing.status == FAIL and "missing" in missing.detail and "install Node.js 24" in missing.fix
    (web / "dist").mkdir()
    (web / "dist" / "index.html").write_text("x", encoding="utf-8")
    ops.write_web_stamp(root, "v24.19.0")
    runner.calls.clear()
    current = doctor.check_web(_ctx(root, runner))
    assert current.status == OK and "Node 24.19.0" in current.detail and runner.calls == []  # Node not asked
    (web / "src" / "main.tsx").write_text("two", encoding="utf-8")
    stale = doctor.check_web(_ctx(root, Runner({"node": CommandResult(0, "v24.19.0\n")})))
    assert stale.status == FAIL and "older than the web sources" in stale.detail and "Node v24.19.0 found" in stale.detail


# --- start.ps1's install check ----------------------------------------------------------------


def _current_installation(root: Path) -> Runner:
    """Everything setup installs, current against the clone's pins (stand-in files whose hashes the pins name); the
    runner's uv finds .venv synchronized with uv.lock."""
    lock = root / "components.lock.toml"
    pins = Context(Settings(root)).components()
    uv = root / ".local" / "tools" / "uv" / "uv.exe"
    uv.parent.mkdir(parents=True)
    uv.write_bytes(b"uv")
    lock.write_text(lock.read_text(encoding="utf-8").replace(pins["uv"]["exe_sha256"], hashlib.sha256(b"uv").hexdigest()),
                    encoding="utf-8")  # fmt: skip
    llama = root / ".local" / "tools" / "llama"
    llama.mkdir(parents=True)
    (llama / pins["llama_cpp"]["server"]).write_bytes(b"server")
    (llama / "SHA256SUMS").write_text(f"# archive {pins['llama_cpp']['archive_sha256']}\n"
                                      f"{hashlib.sha256(b'server').hexdigest()}  {pins['llama_cpp']['server']}\n",
                                      encoding="utf-8")  # fmt: skip
    bindir = root / ".local" / "tools" / "ffmpeg" / "bin"
    bindir.mkdir(parents=True)
    for exe in ("ffmpeg.exe", "ffprobe.exe"):
        (bindir / exe).write_bytes(exe.encode())
    record = root.joinpath(*pins["ffmpeg"]["state_file"].split("/"))
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"dir": str(bindir), "ffmpeg": str(bindir / "ffmpeg.exe"),
                                  "ffprobe": str(bindir / "ffprobe.exe"),
                                  "version_line": f"ffmpeg version {pins['ffmpeg']['version']} Copyright (c) 2000-2025",
                                  "encoders": pins["ffmpeg"]["required_encoders"]}), encoding="utf-8")  # fmt: skip
    for rel, text in (("package.json", "{}"), ("src/main.tsx", "one"), ("dist/index.html", "<p>")):
        (root / "web" / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / "web" / rel).write_text(text, encoding="utf-8")
    ops.write_web_stamp(root, "v24.19.0")
    return Runner({"uv.exe": CommandResult(0, "")})


def _tree(root: Path) -> dict[str, tuple[int, int]]:
    return {p.relative_to(root).as_posix(): (p.stat().st_size if p.is_file() else -1, p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*"))}  # fmt: skip


def test_install_check_of_a_current_installation_is_quiet_offline_and_read_only(tmp_path, monkeypatch) -> None:
    """When everything is current, start.ps1 changes nothing and contacts no network: the check writes no file, opens no
    connection and runs nothing but ``uv sync --check --offline`` (``test_start_script.py``: then no setup runs)."""
    root = _clone(tmp_path)
    runner = _current_installation(root)
    connections: list[object] = []

    def no_network(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        connections.append(args)
        raise AssertionError(f"the install check opened a connection: {args!r}")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    before = _tree(root)
    said: list[str] = []
    assert doctor.run_install_check(_ctx(root, runner, port=_free_port()), said.append) == 0
    assert said == [] and connections == []
    assert runner.calls and all(Path(args[0]).name == "uv.exe" and args[1:5] == ["sync", "--locked", "--check",
                                                                                   "--offline"]
                                for args, _quiet in runner.calls)  # fmt: skip
    assert _tree(root) == before


def test_install_check_names_what_is_out_of_date_and_asks_no_node(tmp_path) -> None:
    root = _clone(tmp_path)
    runner = _current_installation(root)
    (root / "web" / "src" / "main.tsx").write_text("two", encoding="utf-8")  # a git pull changed the page
    root.joinpath(".local", "config", "ffmpeg.json").unlink()
    runner.answers["uv.exe"] = CommandResult(1, "error: The environment is outdated")  # and uv.lock
    said: list[str] = []
    assert doctor.run_install_check(_ctx(root, runner, port=_free_port()), said.append) == doctor.EXIT_SETUP_NEEDED
    assert said == ["  out of date: venv-sync: .venv differs from uv.lock (error: The environment is outdated)",
                    "  out of date: ffmpeg: FFmpeg is not recorded (setup has not resolved it)",
                    "  out of date: web: web\\dist is older than the web sources"]  # fmt: skip
    assert all(Path(args[0]).name == "uv.exe" for args, _ in runner.calls)  # Node.js is setup's business


def test_install_check_finds_the_app_running_on_the_port_first(tmp_path) -> None:
    from .running_app import RunningApp

    root = _clone(tmp_path)
    runner = _current_installation(root)
    with RunningApp() as app:
        said: list[str] = []
        assert doctor.run_install_check(_ctx(root, runner, port=app.port), said.append) == doctor.EXIT_ALREADY_RUNNING
        assert len(said) == 1 and said[0].startswith("WARN  port: the app (version") and app.url in said[0]
        (root / "web" / "dist" / "index.html").unlink()
        said.clear()
        assert doctor.run_install_check(_ctx(root, runner, port=app.port), said.append) == doctor.EXIT_ALREADY_RUNNING
    assert said[1] == ("The installation is out of date (web): close the app, then start it again, and the start brings "
                       "it up to date first.")  # fmt: skip


def test_install_check_cli_exit_codes(tmp_path, monkeypatch, capsys) -> None:
    root = _clone(tmp_path)
    runner = _current_installation(root)
    monkeypatch.setattr(doctor, "find_repo_root", lambda: root)
    monkeypatch.setattr(doctor, "run_command", runner)
    monkeypatch.setenv("IATDN_STATE_ROOT", "relative")  # the installation only: a bad state root is the preflight's
    port = str(_free_port())
    assert doctor.main(["--install-check", "--port", port]) == 0 and capsys.readouterr().out == ""
    (root / "web" / "dist" / "index.html").unlink()
    assert doctor.main(["--install-check", "--port", port]) == 1
    assert "out of date: web: web\\dist is missing" in capsys.readouterr().out


# --- machine ----------------------------------------------------------------------------------


def test_gpu_from_nvidia_smi(tmp_path) -> None:
    root = _clone(tmp_path)
    ok = doctor.check_gpu(_ctx(root, Runner({"nvidia-smi": CommandResult(0, "NVIDIA GeForce RTX 5090, 616.64, 32607\n")})))
    assert ok == Check("gpu", OK, "NVIDIA GeForce RTX 5090, driver 616.64, 32607 MiB")
    small = doctor.check_gpu(_ctx(root, Runner({"nvidia-smi": CommandResult(0, "NVIDIA GeForce RTX 4070, 600.1, 12282\n")})))
    assert small.status == WARN
    absent = doctor.check_gpu(_ctx(root))
    assert absent.status == FAIL and "NVIDIA driver" in absent.fix


def test_with_several_gpus_the_doctor_describes_the_one_the_app_uses(tmp_path, monkeypatch) -> None:
    """The app uses CUDA's device 0, which need not be nvidia-smi's first row: it is found by its UUID, as the app finds
    it. Not matched: that is said, and no other card is described. With one card nothing is asked of the driver."""
    root, asked = _clone(tmp_path), []

    def gpu(uuid: str | None, *rows: str) -> Check:
        monkeypatch.setattr(device_memory, "cuda_uuid", lambda: (asked.append(1), uuid)[1])
        return doctor.check_gpu(_ctx(root, Runner({"nvidia-smi": CommandResult(0, "".join(f"{r}\n" for r in rows))})))

    small = "NVIDIA GeForce RTX 4060, 616.64, 8188, GPU-aaaaaaaa-0000-0000-0000-000000000000"
    large = "NVIDIA GeForce RTX 5090, 616.64, 32607, GPU-bbbbbbbb-0000-0000-0000-000000000000"
    ours = Check("gpu", OK, "NVIDIA GeForce RTX 5090, driver 616.64, 32607 MiB")
    assert gpu("gpu-BBBBBBBB-0000-0000-0000-000000000000", small, large) == ours
    assert gpu("GPU-aaaaaaaa-0000-0000-0000-000000000000", large, small).detail.startswith(
        "NVIDIA GeForce RTX 4060, driver 616.64, 8.0 GB: the image model loads in parts")  # fmt: skip
    for unmatched in (None, "GPU-cccccccc-0000-0000-0000-000000000000"):
        said = gpu(unmatched, small, large)
        assert said == Check("gpu", WARN, "this PC has 2 NVIDIA graphics cards, and the doctor could not tell which one "
                             "the app uses, so it describes none; the app cannot read its card's memory either, so it "
                             "counts it as a small card and refuses training",
                             "update the NVIDIA driver and restart the computer, then run the doctor again")  # fmt: skip
    asked.clear()
    assert gpu(None, large) == ours and asked == []


def _card(root: Path, gib: float) -> Check:
    mib = math.ceil(gib * 1024)  # the card's MiB, at least ``gib``
    return doctor.check_gpu(_ctx(root, Runner({"nvidia-smi": CommandResult(0, f"NVIDIA GeForce RTX 5090, 600.1, {mib}\n")})))


def test_gpu_memory_says_what_the_app_does_on_the_card(tmp_path) -> None:
    """W53: each tier comes from the rule the app enforces (the image model's fit, training's hand-off check), never
    from a figure of its own; none of them fails the check: no rule refuses videos on a small card."""
    from i_am_the_director_now.imagegen import still
    from i_am_the_director_now.training import recipe

    root = _clone(tmp_path)
    whole, parts, training = still.whole_need_gib(), still.offload_need_gib(), recipe.HANDOFF_VRAM_FREE_GIB
    one = still.SMALL_CARD_GIB  # below it one model at a time (ADR 0031)
    assert parts < whole < one < training  # the tiers below assume this order
    turns = ("the video model and the image model take turns on this card: the video model is unloaded for a new picture "
             "and loads again for the next segment")  # fmt: skip
    large = _card(root, training)
    assert large == Check("gpu", OK, f"NVIDIA GeForce RTX 5090, driver 600.1, {math.ceil(training * 1024)} MiB")
    no_training = _card(root, training - 0.01)
    assert no_training.status == WARN
    assert no_training.detail.endswith(": training an actor needs 28 GB of free video memory, so it cannot run on "
                                       "this card")  # fmt: skip
    assert "README 'Smaller cards'" in no_training.fix
    in_parts = _card(root, whole - 0.01)
    assert in_parts.status == WARN
    assert (f": the image model loads in parts on this card, so its pictures take longer; {turns}; training an actor"
            in in_parts.detail)  # fmt: skip
    # Whole at its need, but still one model at a time up to the small card's limit (a 24 GB card); then neither.
    for size in (whole, 24.0, one - 0.01):
        assert _card(root, size).detail.split(": ", 1)[1] == f"{turns}; {no_training.detail.split(': ', 1)[1]}"
    assert _card(root, one).detail.split(": ", 1)[1] == no_training.detail.split(": ", 1)[1]
    refused = _card(root, parts - 0.01)
    assert refused.status == WARN
    assert (": changing a picture with the image model needs about 6 GB, so it is refused on this card: upload a "
            "picture instead; training an actor") in refused.detail  # fmt: skip
    assert "in parts" not in refused.detail
    assert "in parts" in _card(root, parts).detail  # at the offload need: in parts, not refused
    # A 12 GB card as nvidia-smi counts it (12282 MiB) is above the refusal: the image model loads in parts.
    assert doctor.gpu_memory_notes(12282 / 1024)[0].startswith("the image model loads in parts")


def test_disk_counts_the_models_still_to_download(tmp_path) -> None:
    root = _clone(tmp_path)
    ctx = _ctx(root)
    gib = doctor.GIB

    def usage(free):
        return lambda _path: SimpleNamespace(free=free)

    assert doctor.check_disk(ctx, 0, usage(200 * gib)).status == OK
    short = doctor.check_disk(ctx, 71 * gib, usage(60 * gib))
    assert short.status == FAIL and "models still to download" in short.detail
    assert doctor.check_disk(ctx, 71 * gib, usage(90 * gib)).status == WARN


def test_ram_warns_below_what_the_app_reaches_at_its_peak(tmp_path) -> None:
    """W56: the threshold is the measured table's (the app's peak beside Windows, the floor kept free), and the
    warning says what the video model holds and what the app does with too little. W57: between the lean threshold and
    that, the warning says the video model runs the slower lean way and what it costs (the table's figures)."""
    from i_am_the_director_now import host_memory

    ctx = _ctx(_clone(tmp_path))
    assert host_memory.RAM_RECOMMENDED_GIB == 52.1 and host_memory.RAM_LEAN_GIB == 46.0
    owner = doctor.check_ram(ctx, lambda: host_memory.Memory(61.6, 40.0, 20.0, 100.6))
    assert owner.status == OK and owner.detail == "61.6 GiB total, 40.0 GiB available"
    mid = doctor.check_ram(ctx, lambda: host_memory.Memory(47.6, 36.0, 15.0, 80.0))
    assert mid.status == WARN and mid.detail == (
        "47.6 GB total, 36.0 GB available; below the 52 GB the app needs to keep the whole video model in memory, so "
        "it runs the video model the slower lean way: about 8.5 GB of its weights are read again from disk when they "
        "are used (about 1 s more per segment, about 6 s when its words are new)")  # fmt: skip
    assert mid.fix == "add memory (at least 52 GB in all) for the full speed"
    small = doctor.check_ram(ctx, lambda: host_memory.Memory(31.7, 20.0, 12.0, 47.7))
    assert small.status == WARN
    assert ("the app needs about 46 GB even with the video model run the slower lean way: it keeps 18 GB of weights in "
            "memory once loaded and reaches about 24 GB") in small.detail  # fmt: skip
    assert "does not load the video model and says so" in small.fix
    # That threshold counts Windows, the director, the worker and the floor: the image model is not in it (W59).
    assert "beside the director, Windows and the 6 GB kept free" in small.detail and "image model" not in small.detail
    for total in (46.0, 46.1, 47.6):  # at and above it (47.6: a 48 GB PC): the slower lean way, no 4-bit model
        fits = doctor.check_ram(ctx, lambda: host_memory.Memory(total, 30.0, 12.0, 70.0))
        assert "so it runs the video model the slower lean way" in fits.detail and "4-bit" not in fits.fix
    for total in (45.9, 43.6):  # just below it, and where the earlier threshold was
        short = doctor.check_ram(ctx, lambda: host_memory.Memory(total, 30.0, 12.0, 70.0))
        assert "even with" in short.detail and "pick the 4-bit video model" in short.fix
    assert doctor.check_ram(ctx, lambda: host_memory.Memory(52.0, 30.0, 12.0, 70.0)).status == WARN
    assert doctor.check_ram(ctx, lambda: host_memory.Memory(52.2, 30.0, 12.0, 70.0)).status == OK
    assert doctor.check_ram(ctx, lambda: None).status == WARN


def test_commit_warns_below_what_the_app_commits_at_its_peak_unless_windows_sizes_the_page_file(tmp_path) -> None:
    """W56: RAM plus the page file against the app's measured peak commit (its models' card memory counts on Windows)
    beside Windows'; short with a fixed page file: a warning naming the fix and a size; short with a page file Windows
    manages: OK (it grows it); never a failure."""
    from i_am_the_director_now import host_memory

    ctx = _ctx(_clone(tmp_path))
    need = host_memory.COMMIT_RECOMMENDED_GIB
    assert need == 82.9
    owner = doctor.check_commit(ctx, lambda: host_memory.Memory(61.6, 40.0, 20.0, 100.6), lambda: False)
    assert owner.status == OK and owner.detail == "100.6 GiB can be committed (RAM plus a 39.0 GiB page file), 20.0 GiB in use"
    fixed = doctor.check_commit(ctx, lambda: host_memory.Memory(61.6, 40.0, 20.0, 77.6), lambda: False)
    assert fixed.status == WARN
    assert "below the 83 GB the app can need (it commits up to 60 GB at its peak" in fixed.detail
    assert fixed.fix.startswith("let Windows manage the page file size (System Properties > Advanced >")
    assert fixed.fix.endswith("or set its size to at least 22 GB (about 22528 MB)")  # 82.9 - 61.6, rounded up
    managed = doctor.check_commit(ctx, lambda: host_memory.Memory(61.6, 40.0, 20.0, 77.6), lambda: True)
    assert managed.status == OK and "Windows manages the page file size and grows it when needed" in managed.detail
    unknown = doctor.check_commit(ctx, lambda: host_memory.Memory(31.7, 20.0, 12.0, 31.7), lambda: None)
    assert unknown.status == WARN and "at least 52 GB" in unknown.fix  # no page file, and whether one is managed unknown
    assert doctor.check_commit(ctx, lambda: None).status == WARN


@pytest.mark.parametrize(("entries", "managed"), [
    (["?:\\pagefile.sys"], True), (["C:\\pagefile.sys 0 0"], True), (["C:\\pagefile.sys 16384 32768"], False),
    ([], False), ([""], False), ("C:\\pagefile.sys 0 0", True),
])  # fmt: skip
def test_page_file_management_is_read_from_the_registry(monkeypatch, entries, managed) -> None:
    if sys.platform != "win32":
        pytest.skip("the page file setting is Windows'")
    import winreg

    class Key:
        def __enter__(self):  # noqa: ANN204
            return self

        def __exit__(self, *exc):  # noqa: ANN002, ANN204
            return False

    monkeypatch.setattr(winreg, "OpenKey", lambda root, path: Key())
    monkeypatch.setattr(winreg, "QueryValueEx", lambda key, name: (entries, winreg.REG_MULTI_SZ))
    assert doctor.page_file_managed() is managed


# --- state ------------------------------------------------------------------------------------


def test_database_schema_version(tmp_path) -> None:
    root = _clone(tmp_path)
    ctx = _ctx(root)
    assert doctor.check_database(ctx).status == OK  # no database yet
    db = ctx.settings.state_db_file
    db.parent.mkdir(parents=True)

    def at(version: int) -> Check:
        conn = sqlite3.connect(db, isolation_level=None)
        conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY, description TEXT, "
                     "applied_at TEXT)")  # fmt: skip
        conn.execute("INSERT OR REPLACE INTO schema_version VALUES (?, 'x', 'x')", (version,))
        conn.execute(f"PRAGMA user_version = {version}")
        conn.close()
        return doctor.check_database(ctx)

    assert at(SCHEMA_VERSION).detail.endswith("(current)")
    newer = at(SCHEMA_VERSION + 1)
    assert newer.status == FAIL and "newer" in newer.detail
    # Post-S13 W48a: a database of an earlier build (schema 1 to 26) is refused with what to do; never migrated.
    db.unlink()
    before = at(26)
    data = db.read_bytes()
    assert before.status == FAIL and "is from an earlier build of the app (schema 26)" in before.detail
    assert before.fix.startswith("Remove it first: stop the app, then move state.sqlite3 out of")
    assert db.read_bytes() == data and sorted(p.name for p in db.parent.iterdir()) == ["state.sqlite3"]
    db.unlink()
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE something (x INTEGER)")
    conn.commit()
    conn.close()
    unknown = doctor.check_database(ctx)
    assert unknown.status == FAIL and "no schema version this build of the app knows" in unknown.detail
    db.write_bytes(b"")
    assert doctor.check_database(ctx).status == OK  # an empty file: the next start creates the tables


def test_preflight_stops_start_on_an_earlier_builds_database(tmp_path) -> None:
    """Post-S13 W48a: start.ps1's preflight prints the refusal (read-only), so the start stops with what to do."""
    root = _clone(tmp_path)
    _install_models(root)
    ctx = _ctx(root, port=_free_port())
    db = ctx.settings.state_db_file
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(db, isolation_level=None)
    conn.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY, description TEXT, applied_at TEXT)")
    conn.execute("INSERT INTO schema_version VALUES (13, 'x', 'x')")
    conn.execute("PRAGMA user_version = 13")
    conn.close()
    data = db.read_bytes()
    lines: list[str] = []
    checks = doctor.run_preflight(ctx, lambda c: lines.append(c.line()))
    assert [c.name for c in checks if c.status == FAIL] == ["database"]
    assert len(lines) == 1 and "earlier build of the app (schema 13)" in lines[0] and "-> fix: Remove it first" in lines[0]
    assert db.read_bytes() == data


def test_the_media_tree_is_reported_whatever_it_weighs(tmp_path, monkeypatch) -> None:
    """W85 (ADR 0011): the scenes are kept until the user deletes them; the doctor reports their size, never a ceiling
    (the free space is the disk check's)."""
    root = _clone(tmp_path)
    ctx = _ctx(root)
    published = ctx.settings.media_published_dir / "b1"
    published.mkdir(parents=True)
    (published / "a.mp4").write_bytes(b"x" * 3000)
    assert doctor.check_media(ctx).status == OK
    monkeypatch.setattr(doctor, "tree_bytes", lambda path: 300 << 30)  # far above the 2 GiB of before
    big = doctor.check_media(ctx)
    assert big.status == OK and big.detail == "307200 MiB of scenes, kept until you delete them" and not big.fix


def test_overrides_summary(tmp_path) -> None:
    root = _clone(tmp_path)
    ctx = _ctx(root)
    assert doctor.check_overrides(ctx).detail.startswith("none")
    slot = ctx.settings.models_overrides_dir / "director"
    slot.mkdir(parents=True)
    (slot / "model.gguf").write_bytes(b"x")
    assert "director" in doctor.check_overrides(ctx).detail
    (ctx.settings.models_overrides_dir / "stray.txt").write_text("x", encoding="utf-8")
    assert doctor.check_overrides(ctx).status == WARN


def test_overrides_disabled_by_the_environment(tmp_path) -> None:
    root = _clone(tmp_path)
    slot = Settings(root).models_overrides_dir / "director"
    slot.mkdir(parents=True)
    (slot / "model.gguf").write_bytes(b"x")
    off = doctor.check_overrides(_ctx(root, base_env={"IATDN_DISABLE_OVERRIDES": "director"}))
    assert off.status == OK and off.detail == (
        "none (the downloaded models are used); disabled: director (disabled by IATDN_DISABLE_OVERRIDES)")
    bad = _ctx(root, base_env={"IATDN_DISABLE_OVERRIDES": "directr"}, port=_free_port())
    check = doctor.check_overrides(bad)
    assert check.status == FAIL and "'directr'" in check.detail and "transformer" in check.detail
    lines: list[str] = []
    doctor.run_preflight(bad, lambda c: lines.append(c.line()))
    assert any("IATDN_DISABLE_OVERRIDES" in line for line in lines)  # start.ps1 stops before launching


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_port_free_ours_or_foreign(tmp_path) -> None:
    root = _clone(tmp_path)
    port = _free_port()
    assert doctor.check_port(_ctx(root, port=port)).status == OK
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        busy = s.getsockname()[1]
        ours = doctor.check_port(_ctx(root, port=busy), probe=lambda p: "0.1.0")
        assert ours.status == WARN and "already running" in ours.detail
        foreign = doctor.check_port(_ctx(root, port=busy), probe=lambda p: None)
        assert foreign.status == FAIL and "-Port" in foreign.fix


# --- driver -------------------------------------------------------------------------------------


def test_run_checks_emits_every_check_and_isolates_a_broken_one(tmp_path, monkeypatch) -> None:
    root = _clone(tmp_path)
    _install_models(root)
    monkeypatch.setattr(doctor, "check_gpu", lambda ctx: 1 / 0)
    lines: list[str] = []
    checks = doctor.run_checks(_ctx(root, Runner({"hf.exe": CommandResult(0, "")}), port=_free_port()),
                               lambda c: lines.append(c.line()))  # fmt: skip
    names = [c.name for c in checks]
    for name in ("python", "venv-sync", "pip-check", "uv", "llama.cpp", "ffmpeg", "web", "gpu", "ram", "commit", "disk",
                 "models.director", "models.ltx", "models.training", "huggingface", "overrides", "database", "media",
                 "port"):
        assert name in names, name
    assert len(lines) == len(checks)
    gpu = next(c for c in checks if c.name == "gpu")
    assert gpu.status == FAIL and "ZeroDivisionError" in gpu.detail


def test_main_exit_code_is_one_on_any_fail(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(doctor, "find_repo_root", lambda: tmp_path)
    monkeypatch.setattr(doctor, "run_checks", lambda ctx, emit: [emit(c) or c for c in (Check("a", OK, "x"),
                                                                                       Check("b", WARN, "y", "z"))])  # fmt: skip
    assert doctor.main([]) == 0
    monkeypatch.setattr(doctor, "run_checks", lambda ctx, emit: [Check("a", FAIL, "x")])
    assert doctor.main(["--deep", "--port", "9000"]) == 1
    assert "WARN  b: y  -> fix: z" in capsys.readouterr().out


@pytest.mark.parametrize("flag", ["--preflight"])
def test_main_preflight_uses_only_models_and_port(tmp_path, monkeypatch, flag) -> None:
    seen = []
    monkeypatch.setattr(doctor, "find_repo_root", lambda: tmp_path)
    monkeypatch.setattr(doctor, "run_preflight", lambda ctx, emit: seen.append(ctx.port) or [])
    monkeypatch.setattr(doctor, "run_checks", lambda ctx, emit: pytest.fail("full checks ran"))
    assert doctor.main([flag, "--port", "9001"]) == 0 and seen == [9001]


@pytest.mark.parametrize("flag", [[], ["--preflight"]])
def test_main_honours_the_state_root_and_refuses_an_unusable_one(tmp_path, monkeypatch, capsys, flag) -> None:
    seen = []
    monkeypatch.setattr(doctor, "find_repo_root", lambda: tmp_path / "clone")
    monkeypatch.setattr(doctor, "run_preflight", lambda ctx, emit: seen.append(ctx.settings) or [])
    monkeypatch.setattr(doctor, "run_checks", lambda ctx, emit: seen.append(ctx.settings) or [])
    monkeypatch.setenv("IATDN_STATE_ROOT", str(tmp_path / "roots"))
    assert doctor.main(flag) == 0
    assert seen[0].state_db_file == (tmp_path / "roots" / "data" / "state.sqlite3").resolve()
    assert seen[0].media_dir == (tmp_path / "roots" / "media").resolve()  # what check_database / check_media read
    monkeypatch.setenv("IATDN_STATE_ROOT", str(tmp_path / "clone" / ".local"))
    assert doctor.main(flag) == 1 and len(seen) == 1  # no check ran: start.ps1 stops before the app
    assert "FAIL  state-root:" in capsys.readouterr().out


def test_the_duration_head_is_optional_a_warn_naming_the_fallback_length(tmp_path) -> None:
    """Post-S13 D6: without the duration head (or with one that does not match the lock) the app renders the fallback
    length (W38: the longest segment): the doctor warns, it never fails, and it needs no bundles.json entry."""
    root = _clone(tmp_path)
    paths = _install_models(root, installed=("director", "ltx"), lock_only=())
    ctx = _ctx(root)
    head = doctor.check_models(ctx)[2]
    assert head.name == "models.duration-head" and head.status == WARN
    assert "the longest segment length" in head.detail and "missing" in head.detail and head.fix.endswith("-Models")
    assert "the app downloads it, after asking" in head.detail  # W16: the doctor's command is only the fallback
    paths["duration-head"][0].parent.mkdir(parents=True, exist_ok=True)
    paths["duration-head"][0].write_bytes(b"duration-head-0")  # the lock's bytes, but no bundles.json entry
    assert doctor.check_models(ctx)[2].status == OK
    paths["duration-head"][0].write_bytes(b"duration-head-X")  # same size, other bytes: only --deep sees it
    assert doctor.check_models(ctx)[2].status == OK
    deep = doctor.check_models(_ctx(root, deep=True))[2]
    assert deep.status == WARN and "SHA-256 differs" in deep.detail


def test_birefnet_is_optional_a_warn_naming_the_download_when_training(tmp_path) -> None:
    """Post-S13 C2c: BiRefNet is optional: the doctor warns, never fails; since W11 the Cast downloads it when a
    training needs it, after asking (the fetch stays the fix's fallback)."""
    root = _clone(tmp_path)
    paths = _install_models(root, installed=("director", "ltx", "duration-head"))
    check = doctor.check_models(_ctx(root))[3]
    assert check.name == "models.birefnet" and check.status == WARN and check.fix.endswith("-Models")
    assert ("downloads it, after asking, when a training first needs it (every Photo backgrounds setting but Keep, "
            "Face and hair only too)") in check.detail  # post-S13 W14: also for Face and hair only
    assert "missing" in check.detail
    paths["birefnet"][0].parent.mkdir(parents=True, exist_ok=True)
    paths["birefnet"][0].write_bytes(b"birefnet-0")  # the lock's bytes (no bundles.json entry needed)
    assert doctor.check_models(_ctx(root))[3].status == OK


# --- W17 ------------------------------------------------------------------------------------------------------------


def test_a_missing_director_is_a_warning_and_a_broken_one_still_fails(tmp_path) -> None:
    root = _clone(tmp_path)
    paths = _install_models(root, installed=("ltx", "duration-head", "birefnet"))
    check = next(c for c in doctor.check_models(_ctx(root)) if c.name == "models.director")
    assert check.status == WARN and "the app asks to download it" in check.detail and "-Models" in check.fix
    root = _clone(tmp_path / "b")
    paths = _install_models(root)
    paths["director"][0].write_bytes(b"truncated")  # there, but not the verified file
    check = next(c for c in doctor.check_models(_ctx(root)) if c.name == "models.director")
    assert check.status == FAIL and "bytes, not" in check.detail
    lines: list[str] = []
    doctor.run_preflight(_ctx(root, port=_free_port()), lambda c: lines.append(c.line()))
    assert any(line.startswith("FAIL  models.director") for line in lines)  # start.ps1 does not start


def test_ffmpeg_is_found_in_the_downloaded_folder_without_a_record(tmp_path, monkeypatch) -> None:
    root = _clone(tmp_path)
    bindir = root / ".local" / "tools" / "ffmpeg" / "bin"
    bindir.mkdir(parents=True)
    (bindir / "ffmpeg.exe").write_bytes(b"ffmpeg")
    (bindir / "ffprobe.exe").write_bytes(b"ffprobe")
    encoders = " V....D libx264              libx264 H.264\n A....D aac                  AAC\n"

    def answer(args):
        if "-version" in args:
            return CommandResult(0, "ffmpeg version 8.0.1-full_build-www.gyan.dev Copyright\n")
        return CommandResult(0, encoders)

    ctx = _ctx(root, Runner({"ffmpeg.exe": answer}))
    pins = ctx.components()["ffmpeg"]
    monkeypatch.setitem(pins, "ffmpeg_sha256", hashlib.sha256(b"ffmpeg").hexdigest())
    monkeypatch.setitem(pins, "ffprobe_sha256", hashlib.sha256(b"ffprobe").hexdigest())
    check = doctor.check_ffmpeg(ctx)
    assert check.status == OK and str(bindir) in check.detail
    (bindir / "ffprobe.exe").unlink()
    check = doctor.check_ffmpeg(ctx)
    assert check.status == FAIL and "downloads the pinned FFmpeg" in check.fix
