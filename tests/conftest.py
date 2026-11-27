"""Every test run exercises the checkout it runs in.

A run stops before collecting when the test process, or the isolated ``python -I`` children its interpreter starts
(the GPU worker, the image and training drivers), would import another checkout's ``src``: a second clone that
shares an installed ``.venv`` imports that ``.venv``'s editable install unless it has its own ``.venv``, made in one
command by ``tests/checkout_venv.py`` (see ``tests/checkout.py``).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("iatdn_tests_checkout", Path(__file__).with_name("checkout.py"))
checkout = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checkout)


def pytest_configure(config: pytest.Config) -> None:
    if hasattr(config, "workerinput"):
        return  # the controller checked this interpreter before starting the workers
    problems = checkout.code_problems()
    if problems:
        raise pytest.UsageError(
            f"this run would not test {checkout.SRC}: " + "; ".join(problems) + ". Give this clone its own .venv "
            f"with: {checkout.SETUP_COMMAND} (or scripts\\bootstrap.ps1 -Dev), then run .venv\\Scripts\\python.exe "
            "-I -m pytest from it"
        )  # fmt: skip

