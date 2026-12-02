"""Contract: ``scripts\\bootstrap.ps1``, the setup step (``start.ps1`` runs it when the installation is out of date).

The real script runs (PowerShell 7, windowless) in a scratch clone of fakes (``script_rig.py``): it can neither change a
real installation nor download anything, by construction. Checked:

* every prerequisite (CPython 3.12 through ``py`` when ``.venv`` must be made, Git, Node.js when the page must be built)
  is named before anything is changed or downloaded (before, a missing Node.js was found last, after the downloads);
* a setup that changes nothing runs no sync and no doctor; one that changes something runs the read-only doctor;
* the test tools (the dev group) stay when they are installed (before, a setup without ``-Dev`` removed them);
* a ``.venv`` made by ``tests/checkout_venv.py`` (a test clone) is never set up.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("iatdn_script_rig", Path(__file__).with_name("script_rig.py"))
rig_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rig_module)
Rig = rig_module.Rig

pytestmark = pytest.mark.skipif(rig_module.skip_reason() is not None, reason=str(rig_module.skip_reason()))


def _out(done) -> str:  # noqa: ANN001
    return done.stdout + done.stderr


def test_every_missing_prerequisite_is_named_before_anything_changes(tmp_path) -> None:
    rig = Rig(tmp_path)
    rig.copy_script("bootstrap.ps1")
    rig.fake_script("doctor.ps1")
    rig_module.write_components_lock(rig, "5" * 64)
    (rig.repo / "web" / "src").mkdir(parents=True)  # the page was never built
    before = rig_module.snapshot(rig.repo)
    done = rig.run("bootstrap.ps1", path=[rig.bin, rig_module.SYSTEM32])  # no py, no Git, no Node.js
    out = _out(done)
    assert done.returncode == 1, out
    assert "nothing was changed or downloaded" in out, out
    for what in ("CPython 3.12 through the Python launcher 'py'", "Git (for the pinned LTX-2 source)",
                 "Node.js 24 with npm (to build the page"):  # fmt: skip
        assert what in out, out
    assert "Acquiring" not in out and rig_module.snapshot(rig.repo) == before and rig.calls() == []


def test_a_missing_nodejs_stops_the_setup_before_any_download(tmp_path) -> None:
    rig = Rig(tmp_path)
    rig.copy_script("bootstrap.ps1")
    rig.fake_script("doctor.ps1")
    rig_module.make_venv(rig, test_tools=False)
    rig_module.write_components_lock(rig, "5" * 64)  # uv is not installed: it would be downloaded (from DEAD)
    rig.fake_exe(rig.bin / "git.exe", "git", rig_module.GIT_BODY)
    (rig.repo / "web" / "src").mkdir(parents=True)
    before = rig_module.snapshot(rig.repo)
    done = rig.run("bootstrap.ps1")
    out = _out(done)
    assert done.returncode == 1, out
    assert "Node.js 24 with npm (to build the page, web\\dist, which is missing or older than its sources)" in out, out
    assert "Git" not in out.split("nothing was changed or downloaded:")[-1], out  # only what is missing is named
    assert "Acquiring" not in out and rig_module.snapshot(rig.repo) == before, out


def test_a_current_installation_changes_nothing_keeps_the_test_tools_and_runs_no_doctor(tmp_path) -> None:
    rig = Rig(tmp_path)
    rig_module.installed_world(rig, test_tools=True)
    before = rig_module.snapshot(rig.repo)
    done = rig.run("bootstrap.ps1")
    out = _out(done)
    assert done.returncode == 0, out
    assert rig.calls("uv") == [["sync", "--locked", "--check", "--offline", "--no-managed-python", "--python",
                                str(rig.repo / ".venv" / "Scripts" / "python.exe"), "--project", str(rig.repo)]]  # fmt: skip
    assert rig.calls("doctor.ps1") == [] and "Nothing needed changing." in out, out
    assert ".venv matches uv.lock (with dev group)" in out, out
    assert rig_module.snapshot(rig.repo) == before, out


def test_a_setup_that_syncs_keeps_the_test_tools_and_runs_the_doctor(tmp_path) -> None:
    rig = Rig(tmp_path)
    rig_module.installed_world(rig, test_tools=True)
    rig.plan(uv_check=1, ltx_commit=rig_module.LTX_COMMIT)  # .venv differs from uv.lock (after a git pull)
    done = rig.run("bootstrap.ps1")
    out = _out(done)
    assert done.returncode == 0, out
    syncs = [args for args in rig.calls("uv") if "--check" not in args]
    assert len(syncs) == 1 and syncs[0][:2] == ["sync", "--locked"] and "--no-dev" not in syncs[0], syncs
    assert rig.calls("doctor.ps1") == [[]], out  # read-only, after the change
    assert out.index("Bootstrap complete.") < out.index("the doctor checks it"), out


def test_without_test_tools_the_runtime_group_is_synced(tmp_path) -> None:
    rig = Rig(tmp_path)
    rig_module.installed_world(rig, test_tools=False)
    rig.plan(uv_check=1, ltx_commit=rig_module.LTX_COMMIT)
    done = rig.run("bootstrap.ps1")
    assert done.returncode == 0, _out(done)
    assert all("--no-dev" in args for args in rig.calls("uv")), rig.calls("uv")
    dev = rig.run("bootstrap.ps1", "-Dev")  # -Dev installs them
    assert dev.returncode == 0, _out(dev)
    assert "--no-dev" not in rig.calls("uv")[-1], rig.calls("uv")


def test_a_test_clones_venv_is_never_set_up(tmp_path) -> None:
    rig = Rig(tmp_path)
    rig_module.installed_world(rig)
    (rig.repo / ".venv" / rig_module.CHECKOUT_VENV_MARKER).write_text("{}", encoding="utf-8")
    rig.plan(uv_check=1, ltx_commit=rig_module.LTX_COMMIT)
    before = rig_module.snapshot(rig.repo)
    done = rig.run("bootstrap.ps1", "-Dev")
    out = _out(done)
    assert done.returncode == 1 and "tests\\checkout_venv.py made it for tests" in out, out
    assert rig.calls() == [] and rig_module.snapshot(rig.repo) == before, out


def test_the_marker_is_the_one_checkout_venv_writes() -> None:
    spec = importlib.util.spec_from_file_location("iatdn_checkout_venv", rig_module.REPO / "tests" / "checkout_venv.py")
    checkout_venv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checkout_venv)
    assert checkout_venv.MARKER == rig_module.CHECKOUT_VENV_MARKER
    for script in ("bootstrap.ps1", "start.ps1"):
        assert checkout_venv.MARKER in (rig_module.REPO / "scripts" / script).read_text(encoding="utf-8"), script
