"""``pytest -n auto`` is capped (``tests/conftest.py``): each xdist worker holds about 3 GB of commit, and one worker per
CPU exhausted this PC's commit charge (a pwsh child then failed with a visible hard-error box)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def _conftest():  # noqa: ANN202
    spec = importlib.util.spec_from_file_location("iatdn_root_conftest", Path(__file__).parents[1] / "conftest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("cpus", "asked", "workers"), [(16, None, 4), (32, None, 4), (2, None, 2), (None, None, 1),
                                                        (16, "3", 3), (16, "12", 4), (16, "x", 4)])  # fmt: skip
def test_n_auto_runs_at_most_four_workers(monkeypatch: pytest.MonkeyPatch, cpus, asked, workers: int) -> None:  # noqa: ANN001
    conftest = _conftest()
    monkeypatch.setattr(conftest.os, "cpu_count", lambda: cpus)
    if asked is None:
        monkeypatch.delenv("PYTEST_XDIST_AUTO_NUM_WORKERS", raising=False)
    else:
        monkeypatch.setenv("PYTEST_XDIST_AUTO_NUM_WORKERS", asked)
    assert conftest.pytest_xdist_auto_num_workers(SimpleNamespace()) == workers