"""Every memory and card check compares what was read, not what it rounds to for the words: a hair below a need is
below it, at it is enough. nvidia-smi counts whole MiB, so one MiB below a need is a real reading."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from i_am_the_director_now import host_memory
from i_am_the_director_now.device_memory import Card
from i_am_the_director_now.imagegen import still
from i_am_the_director_now.training import driver, handoff, recipe

from .test_card_memory import Smi, _child, serve
from .test_end_hold import KleinRig
from .test_memory_figures import _figures

GIB = float(1 << 30)
VRAM, HOST, COMMIT = recipe.HANDOFF_VRAM_FREE_GIB, recipe.HANDOFF_HOST_FREE_GIB, recipe.HANDOFF_COMMIT_FREE_GIB
ONE_MIB = 1 / 1024
NEAR = [(-ONE_MIB, True), (-0.004, True), (0.0, False), (0.004, False)]  # what is missing (or over), refused


def _available(monkeypatch, gib: float, commit_gib: float = 150.0) -> None:  # noqa: ANN001
    """Windows says that ``gib`` of RAM is available and that ``commit_gib`` more can be committed (#72; a 200 GiB
    limit), to whatever asks it in these tests."""

    def status(ref) -> int:  # noqa: ANN001
        ref._obj.ullAvailPhys = round(gib * GIB)
        ref._obj.ullTotalPageFile = round(200.0 * GIB)
        ref._obj.ullAvailPageFile = math.ceil(commit_gib * GIB)  # whole bytes, never below what is meant
        return 1

    monkeypatch.setattr(handoff.ctypes, "windll", SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=status)),
                        raising=False)  # fmt: skip
    monkeypatch.setattr(handoff.sys, "platform", "win32")


def _app(card: Card) -> str | None:
    """The app's check at the hand-off, on what it measures."""
    return handoff.shortfall(handoff.measure(gpu=lambda: card), VRAM, HOST, COMMIT)


def _driver(tmp_path, card: Card) -> str | None:  # noqa: ANN001
    """The trainer's own second check."""
    try:
        driver.check_handoff("train", driver.Events(tmp_path / "events.jsonl"), gpu=lambda: card)
    except driver.HandoffRefused as exc:
        return str(exc)
    return None


@pytest.mark.parametrize("off, short", NEAR)
def test_both_checks_of_a_training_compare_the_card_as_it_was_read(tmp_path, monkeypatch, off, short) -> None:  # noqa: ANN001
    _available(monkeypatch, HOST + 10.0)
    for said in (_app(Card(VRAM + off, 31.84)), _driver(tmp_path, Card(VRAM + off, 31.84))):
        assert (said is not None) is short, said
        if said:
            free, _, need = _figures(said)
            assert free < need, said


@pytest.mark.parametrize("off, short", NEAR)
def test_both_checks_of_a_training_compare_the_ram_as_it_was_read(tmp_path, monkeypatch, off, short) -> None:  # noqa: ANN001
    _available(monkeypatch, HOST + off)
    for said in (_app(Card(31.0, 31.84)), _driver(tmp_path, Card(31.0, 31.84))):
        assert (said is not None) is short, said
        if said:
            avail, need = _figures(said)
            assert avail < need, said


@pytest.mark.parametrize("off, short", NEAR)
def test_both_checks_of_a_training_compare_the_commit_as_it_was_read(tmp_path, monkeypatch, off, short) -> None:  # noqa: ANN001
    """#72: what Windows can still commit, read as the reading says (injected; nothing is filled)."""
    _available(monkeypatch, HOST + 10.0, COMMIT + off)
    for said in (_app(Card(31.0, 31.84)), _driver(tmp_path, Card(31.0, 31.84))):
        assert (said is not None) is short, said
        if said:
            assert said.startswith("Windows can give ") and "page file" in said, said
            avail, need = _figures(said)
            assert avail < need, said


@pytest.mark.parametrize("off, small", [(-ONE_MIB, True), (0.0, False)])
def test_the_app_learns_the_card_s_whole_memory_as_its_image_child_read_it(tmp_path, monkeypatch, off, small) -> None:  # noqa: ANN001
    """One MiB below a limit: one model at a time, in parts, or too small for it. ``Smi`` rounds to whole MiB."""

    def read(limit: float) -> float:
        total = (math.ceil(limit * 1024) - (1 if off else 0)) * ONE_MIB
        result, _ = serve(tmp_path, monkeypatch, free=min(total, 5.0), total=total, own_view=5.0)
        return result["total_gib"]

    assert still.small_card(read(still.SMALL_CARD_GIB)) is small
    assert still.loads_in_parts(read(still.whole_need_gib())) is small
    assert still.card_too_small(read(still.offload_need_gib())) is small


def test_a_starting_image_learns_it_so_too(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """What its line says (a small card, or other programs) follows from it."""
    total = (math.ceil(still.whole_need_gib() * 1024) - 1) * ONE_MIB
    kinds, *_ = _child(tmp_path, monkeypatch, card=Smi(("GPU-a", 20.0, total)), fit={}, render=True)
    assert still.loads_in_parts(kinds[0]["vram_total_gib"])


def test_a_card_refusal_carries_what_was_free_as_it_was_read(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    free = (math.ceil(still.offload_need_gib() * 1024) - 1) * ONE_MIB
    kinds, *_ = _child(tmp_path, monkeypatch, card=Smi(("GPU-a", free, 24.0)), fit={}, render=True)
    assert kinds[0]["event"] == "card_short" and kinds[0]["free_gib"] == free < still.offload_need_gib()


@pytest.mark.parametrize("over, enough", [(0.004, False), (-0.004, True)])
def test_whether_the_worker_s_parts_cover_what_klein_lacks_is_compared_exactly(tmp_path, over, enough) -> None:  # noqa: ANN001
    """``GpuOwner.release_parts`` compares this shortfall with what the parts give back."""
    parts = host_memory.VIDEO_PARTS_GIB[host_memory.FP8]
    rig = KleinRig(tmp_path, avail=still.HOST_FLOOR_GIB + still.KLEIN_HOST_LOAD_GIB - parts - over)
    with pytest.raises(still.StillUnavailable) as refused:
        rig.maker.make(rig.job(), keep_resident=True)
    assert refused.value.host_short_gib == pytest.approx(parts + over, abs=1e-9)
    assert (refused.value.host_short_gib <= parts) is enough
