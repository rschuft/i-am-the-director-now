"""In the doctor, what the computer has always reads as less than what is needed when it is less, in one unit. The
results themselves (which check warns, and from where on) are the thresholds' alone."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from i_am_the_director_now import doctor, host_memory
from i_am_the_director_now.doctor import FAIL, OK, WARN
from i_am_the_director_now.host_memory import Memory
from i_am_the_director_now.training import recipe

from .test_doctor import CommandResult, Runner, _clone, _ctx

BELOW = (0.0001, 0.004, 0.04, 0.06, 0.1, 0.3)
LEAN, DIRECTOR = host_memory.RAM_LEAN_GIB, host_memory.RAM_DIRECTOR_GIB
WITHOUT = round(DIRECTOR - host_memory.DIRECTOR.ram_gib, 1)
FOUR = host_memory.video_need(host_memory.NVFP4, retention=host_memory.LEAN).ram_gib
FP8 = host_memory.video_need(host_memory.FP8, retention=host_memory.LEAN).ram_gib


def _number(pattern: str, text: str) -> float:
    found = re.search(pattern, text)
    assert found, f"{pattern!r} is not in {text!r}"
    return float(found.group(1))


def _one_unit(check) -> None:  # noqa: ANN001
    said = f"{check.detail} {check.fix}"
    assert not ("GiB" in said and re.search(r"\d GB", said)) and "MiB" not in said, said


@pytest.fixture
def ctx(tmp_path):  # noqa: ANN001, ANN201
    return _ctx(_clone(tmp_path))


@pytest.mark.parametrize("below", BELOW)
def test_ram_just_below_what_the_whole_video_model_needs(ctx, below) -> None:  # noqa: ANN001
    check = doctor.check_ram(ctx, lambda: Memory(host_memory.RAM_RECOMMENDED_GIB - below, 30.0, 12.0, 100.0))
    has = _number(r"^([\d.]+) Gi?B total", check.detail)
    assert check.status == WARN and has < _number(r"below the ([\d.]+) GB the app needs", check.detail)
    assert has < _number(r"at least ([\d.]+) GB in all", check.fix)
    _one_unit(check)


@pytest.mark.parametrize("below", BELOW)
@pytest.mark.parametrize("need", [LEAN, DIRECTOR, WITHOUT])
def test_ram_just_below_each_of_the_smaller_needs(ctx, need, below) -> None:  # noqa: ANN001
    total = need - below
    check = doctor.check_ram(ctx, lambda: Memory(total, 20.0, 12.0, 60.0))
    has = _number(r"^([\d.]+) Gi?B total", check.detail)
    said = {LEAN: r"the app needs about ([\d.]+) GB", DIRECTOR: r"Below the ([\d.]+) GB that Windows",
            WITHOUT: r"below ([\d.]+) GB even the 4-bit model"}  # fmt: skip
    assert check.status == WARN
    for threshold, words in said.items():
        if total < threshold:
            assert has < _number(words, check.detail), check.detail
        elif threshold != LEAN:
            assert not re.search(words, check.detail)
    _one_unit(check)


@pytest.mark.parametrize("below", BELOW)
@pytest.mark.parametrize("need", [FOUR, FP8])
def test_the_ram_available_just_below_what_a_video_model_needs_to_load(ctx, need, below) -> None:  # noqa: ANN001
    check = doctor.check_ram(ctx, lambda: Memory(40.0, need - below, 12.0, 60.0))
    avail = _number(r"total, ([\d.]+) Gi?B available", check.detail)
    assert avail < _number(r"instead of ([\d.]+) GB", check.fix)
    if need == FOUR:
        assert avail < _number(r"it needs ([\d.]+) GB available to load", check.fix)
    _one_unit(check)


@pytest.mark.parametrize("managed", [True, False])
@pytest.mark.parametrize("below", BELOW)
def test_the_commit_limit_just_below_what_the_app_can_need(ctx, below, managed) -> None:  # noqa: ANN001
    need = host_memory.COMMIT_RECOMMENDED_GIB
    check = doctor.check_commit(ctx, lambda: Memory(61.91, 40.0, 20.0, need - below), lambda: managed)
    assert check.status == (OK if managed else WARN)
    assert _number(r"^([\d.]+) Gi?B can be", check.detail) < _number(r"below the ([\d.]+) GB the app", check.detail)
    if not managed:  # the page file there is, and the size to set
        assert _number(r"plus a ([\d.]+) Gi?B page file", check.detail) < _number(r"at least ([\d.]+) GB", check.fix)
        assert check.fix.endswith("(about 21504 MB)")
    _one_unit(check)


@pytest.mark.parametrize("missing_mib", [1, 4, 40, 300])
def test_the_card_just_below_what_a_training_needs(ctx, missing_mib) -> None:  # noqa: ANN001
    mib = int(recipe.HANDOFF_VRAM_FREE_GIB * 1024) - missing_mib
    ctx.run = Runner({"nvidia-smi": CommandResult(0, f"NVIDIA GeForce RTX 5090, 600.1, {mib}\n")})
    check = doctor.check_gpu(ctx)
    assert check.status == WARN
    assert _number(r"driver 600.1, ([\d.]+) GB", check.detail) < _number(r"needs ([\d.]+) GB of free", check.detail)
    _one_unit(check)


@pytest.mark.parametrize("below", BELOW)
def test_the_disk_just_below_what_the_app_needs(ctx, below) -> None:  # noqa: ANN001
    free = doctor.DISK_HEADROOM_BYTES + 71 * doctor.GIB - int(below * doctor.GIB)
    check = doctor.check_disk(ctx, 71 * doctor.GIB, lambda _path: SimpleNamespace(free=free))
    assert check.status == FAIL
    assert _number(r"^([\d.]+) GiB free", check.detail) < _number(r"; ([\d.]+) GiB needed", check.detail)
    _one_unit(check)


def test_at_the_needs_nothing_is_short_and_the_lines_that_compare_nothing_stay_as_they_are(ctx) -> None:  # noqa: ANN001
    at = doctor.check_ram(ctx, lambda: Memory(host_memory.RAM_RECOMMENDED_GIB, 30.0, 12.0, 100.0))
    assert at.status == OK and not at.fix and "52.1 GiB" in at.detail and "30.0 GiB" in at.detail and " GB" not in at.detail
    at = doctor.check_commit(ctx, lambda: Memory(61.9, 40.0, 20.0, host_memory.COMMIT_RECOMMENDED_GIB), lambda: False)
    assert at.status == OK and not at.fix and " GB" not in at.detail
    assert all(figure in at.detail for figure in ("82.9 GiB", "21.0 GiB", "20.0 GiB"))


@pytest.mark.parametrize("total", [61.9, 63.9, 50.9, 31.9])
def test_the_page_file_size_to_set_is_exactly_what_is_missing_when_that_is_whole(ctx, total) -> None:  # noqa: ANN001
    """RAM that leaves a whole number of GB to the need asks for exactly that many (82.9 - 61.9 is 21 GB, though the
    floats subtract to 21.000000000000007): one more GB would be too high."""
    need = host_memory.COMMIT_RECOMMENDED_GIB
    missing = round(need - total)
    check = doctor.check_commit(ctx, lambda: Memory(total, 20.0, 12.0, total + 1.0), lambda: False)
    assert check.status == WARN
    assert re.search(rf"\b{missing} GB\b", check.fix) and f"{missing * 1024} MB" in check.fix, check.fix
    assert not re.search(rf"\b{missing + 1} GB\b", check.fix), check.fix
    at = doctor.check_commit(ctx, lambda: Memory(total, 20.0, 12.0, total + missing), lambda: False)
    assert at.status == OK  # that size is enough
