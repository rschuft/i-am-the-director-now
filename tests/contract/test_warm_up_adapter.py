"""The real engine's warm-up (post-S13 W1) against the pinned upstream code, without weights or a GPU.

``LtxAdapter.warm_up`` runs upstream's own builds (``ltx_adapter._warm_parts``) behind a gate on upstream
``_fill_ram_unit``; here the builds and the CUDA calls are replaced by fakes, so what is checked is the warm-up's
own logic: the upstream sources it relies on are exactly the pinned ones (so it is supported at the pinned version),
the gate is installed only for the transformer's build and removed after, a waiting request stops it between two
units (the units filled before stay), its RAM floor and VRAM need stop it, and a mismatch makes it ``unsupported``.
"""

from __future__ import annotations

from importlib import metadata
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import ltx_core.loader.streaming_builder as streaming_builder  # noqa: E402

from i_am_the_director_now.inference import ltx_adapter, recipe  # noqa: E402
from i_am_the_director_now.inference.engine import WarmUpResult  # noqa: E402

GiB = float(1 << 30)


def test_the_warm_up_is_supported_at_the_pinned_upstream_version() -> None:
    digest = ltx_adapter.warm_up_sources_digest()
    assert ltx_adapter.check_upstream_warm_up(digest, metadata.version("ltx-pipelines")) is None
    assert "changed" in ltx_adapter.check_upstream_warm_up("0" * 64, metadata.version("ltx-pipelines"))
    assert ltx_adapter.check_upstream_warm_up(digest, "9.9.9") is not None


class Rig:
    """An adapter whose six parts are fakes; the transformer part fills ``units`` through the gated upstream name."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, units: int = 4, avail_gib: float = 30.0,
                 free_gib: float = 30.0) -> None:  # fmt: skip
        self.filled: list[int] = []
        self.built: list[str] = []
        self.avail = avail_gib
        self.stop_after: int | None = None  # should_stop turns true after this many filled units
        self.wrapped_during: list[bool] = []

        def fake_fill(spec, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
            self.filled.append(spec)
            self.avail -= 0.5  # each unit's pinned bytes
            return spec

        monkeypatch.setattr(streaming_builder, "_fill_ram_unit", fake_fill)
        monkeypatch.setattr(ltx_adapter, "_UPSTREAM_FILL_RAM_UNIT", fake_fill)
        monkeypatch.setattr(ltx_adapter, "warm_up_sources_digest", lambda: ltx_adapter._UPSTREAM_WARM_UP_SHA256)
        monkeypatch.setattr(ltx_adapter, "host_memory", lambda: {"avail_phys": int(self.avail * GiB)})
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (int(free_gib * GiB), int(32 * GiB)))
        monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(ltx_adapter, "memory_line", lambda *a, **k: "mem")
        monkeypatch.setattr(ltx_adapter, "_GiB", GiB)
        import ltx_core.loader.streaming_delivery as delivery

        monkeypatch.setattr(delivery, "active_nbytes", lambda spec: int(0.5 * GiB))

        def transformer() -> None:
            for unit in range(units):  # upstream StreamingBuilder.build looks the name up per unit
                self.wrapped_during.append(streaming_builder._fill_ram_unit is not fake_fill)
                streaming_builder._fill_ram_unit(unit)

        def part(name: str):  # noqa: ANN202
            return lambda: self.built.append(name)

        adapter = object.__new__(ltx_adapter.LtxAdapter)
        adapter._torch_device = torch.device("cpu")
        adapter.registry = None
        adapter._warm_parts = lambda: [("transformer", transformer)] + [(n, part(n)) for n in ltx_adapter.WARM_UP_PARTS[1:]]
        adapter._device_usable = lambda: True
        self.adapter = adapter
        self.fake_fill = fake_fill

    def should_stop(self) -> bool:
        return self.stop_after is not None and len(self.filled) >= self.stop_after

    def run(self) -> WarmUpResult:
        return self.adapter.warm_up(self.should_stop)


def test_a_full_warm_up_fills_every_unit_then_builds_every_other_block(monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(monkeypatch)
    result = rig.run()
    assert result.state == "done" and list(result.parts) == list(ltx_adapter.WARM_UP_PARTS)
    assert rig.filled == [0, 1, 2, 3] and rig.built == list(ltx_adapter.WARM_UP_PARTS[1:])
    assert all(rig.wrapped_during) and streaming_builder._fill_ram_unit is rig.fake_fill  # gated only meanwhile
    assert result.figures["units_filled"] == 4 and result.figures["host_avail_min_gib"] <= 30.0


def test_a_waiting_request_stops_it_between_two_units(monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(monkeypatch, units=10)
    rig.stop_after = 3
    result = rig.run()
    assert result.state == "preempted" and rig.filled == [0, 1, 2] and rig.built == []  # the 3 units stay filled
    assert streaming_builder._fill_ram_unit is rig.fake_fill


def test_the_ram_floor_stops_it_before_a_unit_would_cross_it(monkeypatch: pytest.MonkeyPatch) -> None:
    floor = recipe.WARM_UP_HOST_FLOOR_GIB
    rig = Rig(monkeypatch, units=10, avail_gib=floor + 1.6)  # room for three more 0.5 GiB units, not four
    result = rig.run()
    assert result.state == "stopped" and "host RAM" in result.detail and len(rig.filled) == 3
    assert rig.avail >= floor


def test_too_little_vram_or_changed_upstream_code_means_no_warm_up(monkeypatch: pytest.MonkeyPatch) -> None:
    need = recipe.WARM_UP_VRAM_NEED_GIB + recipe.WARM_UP_VRAM_HEADROOM_GIB
    rig = Rig(monkeypatch, free_gib=need - 0.1)
    result = rig.run()
    assert result.state == "stopped" and "VRAM" in result.detail and rig.filled == [] and rig.built == []
    rig = Rig(monkeypatch)
    monkeypatch.setattr(ltx_adapter, "warm_up_sources_digest", lambda: "f" * 64)
    result = rig.run()
    assert result.state == "unsupported" and rig.filled == [] and rig.built == []


def test_a_failing_build_is_reported_and_the_gate_is_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(monkeypatch)

    def broken() -> None:
        raise RuntimeError("upstream build failed")

    parts = rig.adapter._warm_parts()
    rig.adapter._warm_parts = lambda: [parts[0], ("embeddings_processor", broken)]
    with pytest.raises(ltx_adapter.WorkerFailure, match="upstream build failed"):
        rig.run()
    assert streaming_builder._fill_ram_unit is rig.fake_fill
    rig.adapter._device_usable = lambda: False
    with pytest.raises(ltx_adapter.FatalDevice):
        rig.run()


def test_the_gate_refuses_to_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(streaming_builder, "_fill_ram_unit", SimpleNamespace())
    with pytest.raises(RuntimeError, match="already wrapped"):
        with ltx_adapter._fill_gate(lambda spec: None):
            pass
