"""The two figures of a memory refusal (what is there and what is needed) never read as the same, and what is there never
reads as enough: when the usual rounding would show that, they get more decimals. Every other message stays as it was."""

from __future__ import annotations

import re

import pytest

from i_am_the_director_now import host_memory
from i_am_the_director_now.device_memory import Card
from i_am_the_director_now.host_memory import FP8, FULL, LEAN, Memory
from i_am_the_director_now.imagegen import driver as image_driver
from i_am_the_director_now.imagegen import still
from i_am_the_director_now.training import backgrounds, driver, handoff

NEEDS = (30.1, 38.7, 16.6)  # the lean and the full FP8 video model, the lean image model
BELOW = (0.0001, 0.04, 0.06, 0.1, 0.3)


def _figures(text: str) -> list[float]:
    """The figures before "GB" or "GiB", in order."""
    return [float(x) for x in re.findall(r"(\d+(?:\.\d+)?) Gi?B", text)]


def _training_says(tmp_path, card: Card, ram: float) -> str:  # noqa: ANN001
    with pytest.raises(driver.HandoffRefused) as refused:
        driver.check_handoff("train", driver.Events(tmp_path / "e.jsonl"), gpu=lambda: card, host=lambda: ram, commit=lambda: 90.0)
    return str(refused.value)


SAY = {
    "video RAM": host_memory.ram_short_text,
    "video RAM, the 4-bit file named": lambda have, need: host_memory.ram_short_text(have, need, four_bit_gib=23.5),
    "commit": host_memory.commit_short_text,
    "commit, the 4-bit file named": lambda have, need: host_memory.commit_short_text(have, need, four_bit_gib=34.8),
    "image RAM": still.host_busy_text,
    "image RAM without the worker": lambda have, need: still.stop_no_help_text(have, need, card=False),
    "training card": lambda have, need: handoff.shortfall({"vram_free_gib": have, "vram_total_gib": 48.0}, need, 9.0),
    "training RAM": lambda have, need: handoff.shortfall({"vram_free_gib": 99.0, "host_avail_gib": have}, 28.0, need),
}


@pytest.mark.parametrize("what", list(SAY))
def test_the_two_figures_of_a_refusal_always_differ_and_the_first_is_the_smaller(what) -> None:
    for have, need in ((need - below, need) for need in NEEDS for below in BELOW):
        text = SAY[what](have, need)
        figures = _figures(text)
        shown, needed = figures[0], figures[2 if what == "training card" else 1]  # (its second is the card's whole)
        assert shown < needed, text


@pytest.mark.parametrize("mode, retention, need", [(FP8, LEAN, 30.1), (FP8, FULL, 38.7)])
def test_just_below_the_video_model_s_need_both_figures_are_shown_and_at_it_nothing_is_refused(mode, retention,
                                                                                               need) -> None:  # fmt: skip
    def refused(avail: float):  # noqa: ANN202
        return host_memory.video_shortfall(Memory(48.0, avail, 10.0, 200.0), mode, retention=retention)

    for avail in (need - 0.004, need - 0.04):
        text = str(refused(avail))
        assert text.startswith(f"The computer has {need - 0.1:.1f} GB of memory available; loading the video model "
                               f"needs {need} GB.")  # fmt: skip
    assert refused(need) is None and refused(need + 0.04) is None


def test_just_below_the_image_model_s_need_the_reported_figure_is_not_rounded_up_to_it(monkeypatch) -> None:
    """Its child reports what it read with two decimals, and the app makes the words of that."""

    def short(avail: float):  # noqa: ANN202
        monkeypatch.setattr(image_driver.host_memory, "read", lambda: Memory(31.6, avail, 10.0, 60.0))
        return image_driver.host_choice({})

    retention, figures = short(16.597)
    assert (retention, figures) == (LEAN, {"avail_gib": 16.59, "need_gib": 16.6})
    assert still.host_busy_text(**figures) == ("the computer has 16.5 GB of memory available, and loading the image "
                                               "model needs 16.6 GB; close other programs, then try again")  # fmt: skip
    assert short(12.346)[1] == {"avail_gib": 12.35, "need_gib": 16.6}  # as before
    assert short(16.6) == (LEAN, None) and short(16.604) == (LEAN, None)


def test_the_training_s_own_check_and_the_background_step_say_both_figures(tmp_path, monkeypatch) -> None:
    said = _training_says(tmp_path, Card(27.96, 31.84), 8.96)
    assert said == ("the GPU has 27.9 GiB free of 31.8 GiB; training needs 28.0 GiB (close other programs that use the "
                    "GPU); 8.9 GiB of RAM is available; training needs 9.0 GiB (close other programs)")  # fmt: skip
    assert backgrounds.short_card_text(5.96, 6.0) == "the GPU has 5.9 GiB free; the background step needs 6.0 GiB"


def test_figures_that_differ_are_shown_as_before(tmp_path) -> None:
    assert host_memory.ram_short_text(22.4, 38.7) == (
        "The computer has 22 GB of memory available; loading the video model needs 39 GB. Close other programs, then try "
        "again.")  # fmt: skip
    assert host_memory.ram_short_text(37.4, 38.7, four_bit_gib=23.5) == (
        "The computer has 37 GB of memory available; loading the video model needs 39 GB. Close other programs, or pick "
        "the 4-bit model file (it needs 24 GB) in Settings > Models > Video.")  # fmt: skip
    assert host_memory.commit_short_text(-1.0, 48.7).startswith("Windows can give the app 0.0 GB more memory (RAM plus "
                                                                "page file); the video model needs 49 GB.")  # fmt: skip
    assert still.host_busy_text(8.4, 9.0) == ("the computer has 8.4 GB of memory available, and loading the image model "
                                              "needs 9.0 GB; close other programs, then try again")  # fmt: skip
    assert still.vram_busy_text(5.39).startswith("the graphics card has 5.4 GB free, and changing a picture with the "
                                                 "image model needs about 6 GB free;")  # fmt: skip
    assert still.card_too_small_text(5.39).startswith("this graphics card has 5.4 GB of memory, and changing a picture "
                                                      "with the image model needs about 6 GB;")  # fmt: skip
    assert still.stop_no_help_text(4.9, 5.4, card=True).startswith("even with the video model unloaded, the graphics card "
                                                                   "would have about 4.9 GB free, and the image model "
                                                                   "needs about 6 GB;")  # fmt: skip
    assert _training_says(tmp_path, Card(12.0, 31.84), 4.0) == (
        "the GPU has 12.0 GiB free of 31.8 GiB; training needs 28 GiB (close other programs that use the GPU); 4.0 GiB of "
        "RAM is available; training needs 9 GiB (close other programs)")  # fmt: skip
    assert backgrounds.short_card_text(3.2, 6.0) == "the GPU has 3.2 GiB free; the background step needs 6 GiB"
