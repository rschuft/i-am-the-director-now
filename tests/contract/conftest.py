"""Contract tests are hermetic against the launching shell's model switches (post-S13 L6; as tests/unit/conftest.py).

``IATDN_DISABLE_OVERRIDES`` and ``IATDN_MODEL_PICKS`` are read by the model selection itself; each test starts without
them (a test that needs one sets it). The opt-in live and GPU contracts build their own settings and environments.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

INHERITED = ("IATDN_DISABLE_OVERRIDES", "IATDN_MODEL_PICKS")


@pytest.fixture(autouse=True)
def _no_csp_violation(request: pytest.FixtureRequest):  # noqa: ANN201
    """W78: a browser test fails when a page reported a Content-Security-Policy violation while it ran (the ``edge``
    fixture of ``test_browser_player.py`` collects them). ``IATDN_EVIDENCE_DIR`` gets one line per browser test in
    ``csp-violations.jsonl``."""
    context = request.getfixturevalue("edge") if "edge" in request.fixturenames else None
    seen = getattr(context, "csp_violations", None)
    viewer = getattr(context, "csp_blob_documents", [])
    start, viewer_start = (len(seen) if seen is not None else 0), len(viewer)
    yield
    if seen is None:
        return
    new = list(seen[start:])
    folder = os.environ.get("IATDN_EVIDENCE_DIR")
    if folder:
        with open(Path(folder) / "csp-violations.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps({"test": request.node.nodeid, "violations": new,
                                  "blob_documents": list(viewer[viewer_start:])}) + "\n")  # fmt: skip
    assert not new, f"the page reported Content-Security-Policy violations: {new}"


@pytest.fixture(autouse=True)
def _no_inherited_model_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in INHERITED:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _a_roomy_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """W18: the runtime measures the GPU's free VRAM at its hand-over to video work (nvidia-smi); tests never read the
    machine's GPU: a roomy device unless a test sets ``runtime.device_free_gib`` itself. The same for the card a
    training asks for before it starts (``handoff.read_card``)."""
    from i_am_the_director_now.application import runtime_support
    from i_am_the_director_now.device_memory import Card
    from i_am_the_director_now.training import handoff

    monkeypatch.setattr(runtime_support, "device_free_gib", lambda: 30.0)
    monkeypatch.setattr(handoff, "read_card", lambda: Card(30.8, 31.8))


@pytest.fixture(autouse=True)
def _a_roomy_computer(monkeypatch: pytest.MonkeyPatch) -> None:
    """W56: the runtime reads the computer's memory before the video worker fills its weights; tests never read the
    machine's: the reference PC before the worker loads (61.6 GiB of RAM, 46 available, a 100.6 GiB commit limit with 20
    committed) unless a test sets ``runtime.host_memory`` itself."""
    from i_am_the_director_now import host_memory
    from i_am_the_director_now.application import runtime_support

    monkeypatch.setattr(runtime_support, "host_memory_now", lambda: host_memory.Memory(61.6, 46.0, 20.0, 100.6))
