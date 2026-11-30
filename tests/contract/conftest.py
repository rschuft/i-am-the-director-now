"""Contract tests are hermetic against the launching shell's model switches (post-S13 L6; as tests/unit/conftest.py).

``IATDN_DISABLE_OVERRIDES`` and ``IATDN_MODEL_PICKS`` are read by the model selection itself; each test starts without
them (a test that needs one sets it). The opt-in live and GPU contracts build their own settings and environments.
"""

from __future__ import annotations

import pytest

INHERITED = ("IATDN_DISABLE_OVERRIDES", "IATDN_MODEL_PICKS")


@pytest.fixture(autouse=True)
def _no_inherited_model_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in INHERITED:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _a_roomy_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """W18: the runtime measures the GPU's free VRAM at its hand-over to video work (nvidia-smi); tests never read the
    machine's GPU: a roomy device unless a test sets ``runtime.device_free_gib`` itself."""
    from i_am_the_director_now.application import runtime_support

    monkeypatch.setattr(runtime_support, "device_free_gib", lambda: 30.0)
