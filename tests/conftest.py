"""Every test run exercises the checkout it runs in, and parallel runs leave the serial tests to a serial run.

A run stops before collecting when the test process, or the isolated ``python -I`` children its interpreter starts
(the GPU worker, the image and training drivers), would import another checkout's ``src``: a second clone that
shares an installed ``.venv`` imports that ``.venv``'s editable install unless it has its own ``.venv``, made in one
command by ``tests/checkout_venv.py`` (see ``tests/checkout.py``).

``pytest -n auto`` (pytest-xdist, dev group) runs the suite on several processes. Tests marked ``serial`` (timing
measured in a headless browser, or a whole-machine check such as the FFmpeg process census) are left out of a
parallel run and named in its summary; ``pytest -m serial`` runs them alone afterwards.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("iatdn_tests_checkout", Path(__file__).with_name("checkout.py"))
checkout = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checkout)

SERIAL_LEFT_OUT = pytest.StashKey[int]()


def _parallel(config: pytest.Config) -> bool:
    """True in the controller and the workers of a ``-n`` run (``-n 0`` runs serially in one process)."""
    return bool(getattr(config.option, "numprocesses", None)) or hasattr(config, "workerinput")


def pytest_configure(config: pytest.Config) -> None:
    _check_checkout(config)
    # W45 (F6): every coordinator read and change in a test asserts that the runtime lock is held (after the check
    # above: the import is this checkout's).
    import i_am_the_director_now.application.runtime_core as runtime_core

    runtime_core.CHECK_COORDINATOR_LOCK = True


def _check_checkout(config: pytest.Config) -> None:
    if hasattr(config, "workerinput"):
        return  # the controller checked this interpreter before starting the workers
    problems = checkout.code_problems()
    if problems:
        raise pytest.UsageError(
            f"this run would not test {checkout.SRC}: " + "; ".join(problems) + ". Give this clone its own .venv "
            f"with: {checkout.SETUP_COMMAND} (or scripts\\bootstrap.ps1 -Dev), then run .venv\\Scripts\\python.exe "
            "-I -m pytest from it"
        )  # fmt: skip


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if not _parallel(config):
        return
    serial = [item for item in items if item.get_closest_marker("serial") is not None]
    if serial:
        config.hook.pytest_deselected(items=serial)
        items[:] = [item for item in items if item.get_closest_marker("serial") is None]
    config.stash[SERIAL_LEFT_OUT] = len(serial)
    if hasattr(config, "workeroutput"):
        config.workeroutput["serial_left_out"] = len(serial)  # every worker collects the same items


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error) -> None:
    """pytest-xdist: the controller learns from the workers how many serial tests they left out."""
    left_out = getattr(node, "workeroutput", {}).get("serial_left_out", 0)
    node.config.stash[SERIAL_LEFT_OUT] = max(node.config.stash.get(SERIAL_LEFT_OUT, 0), left_out)


def pytest_terminal_summary(terminalreporter, exitstatus: int, config: pytest.Config) -> None:
    left_out = config.stash.get(SERIAL_LEFT_OUT, 0)
    if left_out:
        terminalreporter.write_line(f"serial tests left out of this parallel run: {left_out}; run them alone with: "
                                    "python -I -m pytest -q -m serial")  # fmt: skip


@pytest.fixture(autouse=True)
def _no_real_hugging_face_sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """W16c: no test reads, writes or checks this PC's real Hugging Face sign-in: the Hub library's login, logout,
    token lookup and account calls refuse in every test; a test hands the app its own fake
    (``tests/unit/download_fakes.FakeHubLibrary`` behind ``models.hub_account.HubAccount``)."""
    try:
        import huggingface_hub
    except ImportError:  # pragma: no cover - the app's pinned library is installed
        return

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a test reached the real Hugging Face sign-in")

    for name in ("login", "logout", "get_token"):
        monkeypatch.setattr(huggingface_hub, name, refuse)
    monkeypatch.setattr(huggingface_hub.HfApi, "whoami", refuse)
    monkeypatch.setattr(huggingface_hub.HfApi, "auth_check", refuse)


@pytest.fixture(autouse=True)
def _retired_files_only_in_scratch(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """W37, W37b: no test deletes a retired model file or rewrites a model record outside pytest's scratch folder:
    ``models.retired.remove_retired`` and ``forget_records`` refuse any other place (such as the clone's real
    ``.local\\models``, or a junction to an Owner's models folder) before they look at anything. Compared as written
    (``abspath``), never resolved through a link."""
    import os

    from i_am_the_director_now.models import retired

    scratch = os.path.normcase(os.path.abspath(tmp_path_factory.getbasetemp()))

    def check(*places: object) -> None:
        for place in places:
            where = os.path.normcase(os.path.abspath(os.fspath(place)))  # type: ignore[arg-type]
            try:
                inside = os.path.commonpath([where, scratch]) == scratch
            except ValueError:  # another drive
                inside = False
            if not inside:
                raise AssertionError(f"retired-model cleanup outside the test's scratch folder: {place}")

    real_remove, real_forget = retired.remove_retired, retired.forget_records

    def remove(models_root: object, *args: object, **kwargs: object) -> object:
        check(models_root)
        return real_remove(models_root, *args, **kwargs)  # type: ignore[arg-type]

    def forget(models_root: object, manifest: object, hashes: object) -> object:
        check(models_root, manifest, hashes)
        return real_forget(models_root, manifest, hashes)  # type: ignore[arg-type]

    monkeypatch.setattr(retired, "remove_retired", remove)
    monkeypatch.setattr(retired, "forget_records", forget)
