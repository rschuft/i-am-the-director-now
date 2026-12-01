"""Unit tests are hermetic against the launching shell's model switches (post-S13 L6).

``IATDN_DISABLE_OVERRIDES`` and ``IATDN_MODEL_PICKS`` are read by the model selection itself; a value inherited from
the shell (a maintainer running the suite with ``IATDN_DISABLE_OVERRIDES=1`` so that nothing adopts the real
overrides) changed what the override tests select. Each test starts without them; a test that needs one sets it.
"""

from __future__ import annotations

import pytest

INHERITED = ("IATDN_DISABLE_OVERRIDES", "IATDN_MODEL_PICKS")


@pytest.fixture(autouse=True)
def _no_inherited_model_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in INHERITED:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _numbered_loras(monkeypatch: pytest.MonkeyPatch) -> None:
    """Post-S13 P3: a trained LoRA is named after its actor with a random suffix; in the unit tests the suffixes are
    0001, 0002, ... in each test's order (a test of the naming passes its own)."""
    from i_am_the_director_now.training import export

    count = iter(range(1, 10_000))
    monkeypatch.setattr(export, "_suffix", lambda: f"{next(count):04d}")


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
