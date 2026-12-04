"""Every ``windows_gpu`` test, and every ``director_live`` test in this folder, runs as the GPU smokes do: under the
path guard, after the link check.

Before the first test of a run that selected any such test, this installs ``guard.py`` in the test process
and in every Python child it starts (``guard.install``), then checks the clone's links to the main checkout
(``smoke_links.check``), as each smoke does at its start. The ``.local`` folders a test needs linked besides the
downloaded models are named in its ``links`` marker (``pytest.mark.links("tools")`` for a test that starts the
director); the run checks the union of the selected tests'. Either step stops the whole run, before any test starts,
with what is wrong and how to set it up. A default run (which deselects these tests) and ``--collect-only`` do
neither, so collection works anywhere.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent


def _guarded(item: pytest.Item) -> bool:
    """A real-model test of this folder (a live-director test here starts the whole app), or any ``windows_gpu`` one."""
    if item.get_closest_marker("windows_gpu") is not None:
        return True
    return item.get_closest_marker("director_live") is not None and HERE in Path(item.path).parents


def _needs(items: list[pytest.Item]) -> tuple[str, ...]:
    return tuple(sorted({folder.lower() for item in items for marker in item.iter_markers("links")
                         for folder in marker.args}))  # fmt: skip


@pytest.hookimpl(tryfirst=True)
def pytest_runtestloop(session: pytest.Session) -> None:
    if session.config.option.collectonly:
        return
    gpu = [item for item in session.items if _guarded(item)]
    if not gpu:
        return
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))  # as the smokes import them
    import guard

    try:
        guard.install()
    except RuntimeError as exc:
        pytest.exit(str(exc), returncode=pytest.ExitCode.USAGE_ERROR)
    import smoke_links

    try:
        links = smoke_links.check(*_needs(gpu))
    except SystemExit as exc:
        pytest.exit(str(exc), returncode=pytest.ExitCode.USAGE_ERROR)
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line("path guard: on in this process and its Python children; links: " + ", ".join(links))
