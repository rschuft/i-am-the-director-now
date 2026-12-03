"""Train on a card that cannot hold the trainer: refused when Train is pressed, before the models question and before any
model is unloaded, and again when the download that Train started has ended. The card is read with no lock held (the
reading can take 15 s), so what was checked before it is checked again after it. Everything is a fake."""

from __future__ import annotations

import threading

import pytest

from i_am_the_director_now import doctor
from i_am_the_director_now.application.runtime_gpu import BUSY_SCENE
from i_am_the_director_now.device_memory import Card
from i_am_the_director_now.persistence.training import TrainingRows
from i_am_the_director_now.training import driver, handoff, jobs

from .gpu_hold_site import TRAINING, Site, make_site  # noqa: F401 - a fixture
from .test_training import JobRig
from .test_training_downloads import DownloadRig, hub  # noqa: F401 - a fixture

TIMEOUT = 20.0
TOO_SMALL = "training an actor needs 28 GB of free video memory, so it cannot run on this card"
NEED = 28.0


def _card(monkeypatch, read) -> list[int]:  # noqa: ANN001
    """The app reads its card with ``read``; the returned list grows with each reading."""
    reads: list[int] = []

    def counted():  # noqa: ANN202
        reads.append(1)
        return read()

    monkeypatch.setattr(handoff, "read_card", counted, raising=False)
    return reads


def _nothing_began(rig) -> None:  # noqa: ANN001
    assert TrainingRows(rig.store).jobs() == [] and rig.children == [] and not rig.runner.running
    assert rig.host.calls == []  # rendering was not paused, and no model was unloaded


# --- what is refused, and when ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("card, words", [(Card(23.0, 24.0), TOO_SMALL), (Card(27.0, NEED - 0.001), TOO_SMALL),
                                         (None, handoff.UNREADABLE_CARD)])  # fmt: skip
@pytest.mark.parametrize("download", [False, True])
def test_train_is_refused_before_the_models_question_and_before_anything_is_unloaded(tmp_path, hub, monkeypatch,  # noqa: F811
                                                                                     card, words, download) -> None:  # fmt: skip
    rig = DownloadRig(tmp_path, hub)
    try:
        aid = rig.actor()
        reads = _card(monkeypatch, lambda: card)
        with pytest.raises(jobs.TrainingRejected) as refused:
            rig.runner.start(aid, download=download)
        assert type(refused.value) is jobs.TrainingRejected and str(refused.value) == words  # not the question
        assert reads == [1] and rig.spawned == [] and hub.requests == []
        _nothing_began(rig)
    finally:
        rig.close()


def test_a_card_that_holds_the_trainer_gets_the_question_whatever_is_free_on_it_now(tmp_path, hub,  # noqa: F811
                                                                                    monkeypatch) -> None:  # fmt: skip
    """What is free now says nothing about after the hand-off, which unloads the video model: it keeps its check."""
    rig = DownloadRig(tmp_path, hub)
    try:
        _card(monkeypatch, lambda: Card(1.0, NEED))
        with pytest.raises(jobs.ModelsNeeded):
            rig.runner.start(rig.actor())
    finally:
        rig.close()


def test_the_cheaper_refusals_come_first_and_read_no_card(tmp_path, monkeypatch) -> None:
    rig = JobRig(tmp_path)
    try:
        reads = _card(monkeypatch, lambda: Card(23.0, 24.0))
        with pytest.raises(KeyError):
            rig.runner.start("nobody")
        with pytest.raises(jobs.TrainingRejected, match="photos"):
            rig.runner.start(rig.actor(photos=1, name="Bo"))
        aid = rig.actor()
        rig.host.busy = "the GPU is finishing other work; start this when it is done"
        with pytest.raises(jobs.TrainingRejected, match="finishing other work"):
            rig.runner.start(aid)
        assert reads == []
        rig.host.busy = None
        with pytest.raises(jobs.TrainingRejected, match=f"^{TOO_SMALL}$"):
            rig.runner.start(aid)
        assert reads == [1]
        _nothing_began(rig)
    finally:
        rig.close()


def test_the_card_is_checked_again_when_the_download_ends(tmp_path, hub, monkeypatch) -> None:  # noqa: F811
    rig = DownloadRig(tmp_path, hub)
    try:
        cards = [Card(30.8, 31.8), Card(23.0, 24.0)]
        reads = _card(monkeypatch, lambda: cards[len(reads) - 1])
        aid = rig.actor()
        assert rig.runner.start(aid, download=True)["download"]["running"] is True
        assert rig.runner.downloads.wait_idle(TIMEOUT)
        view = rig.runner.downloads.view()
        assert view is not None and view["kind"] == "start" and view["actor_id"] == aid
        assert view["message"] == f"The models are downloaded, but the training did not start: {TOO_SMALL}"
        assert reads == [1, 1] and rig.placed() == {"dev": True, "bg": True}
        _nothing_began(rig)
    finally:
        rig.close()


# --- no lock while the card is read, and what was checked before it --------------------------------------------------


class SlowCard:
    """A reading that waits until ``go``."""

    def __init__(self, monkeypatch) -> None:  # noqa: ANN001
        self.reading, self.go = threading.Event(), threading.Event()
        self.reads = _card(monkeypatch, self.read)

    def read(self) -> Card:
        self.reading.set()
        assert self.go.wait(TIMEOUT)
        return Card(30.8, 31.8)


def _pressed(start) -> tuple[threading.Thread, list]:  # noqa: ANN001
    out: list = []

    def press() -> None:
        try:
            out.append(start())
        except Exception as exc:  # noqa: BLE001 - the test reads it
            out.append(exc)

    thread = threading.Thread(target=press, daemon=True)
    thread.start()
    return thread, out


def _free(lock) -> bool:  # noqa: ANN001
    """Whether another thread can take ``lock`` now."""
    out: list[bool] = []

    def take() -> None:
        if lock.acquire(timeout=2.0):
            out.append(True)
            lock.release()

    thread = threading.Thread(target=take, daemon=True)
    thread.start()
    thread.join(5.0)
    return out == [True]


def test_no_lock_is_held_while_the_card_is_read_and_a_scene_start_meanwhile_refuses_train(make_site,  # noqa: F811
                                                                                          monkeypatch) -> None:  # fmt: skip
    site: Site = make_site()
    rt, runner = site.rt, site.train.runner
    card = SlowCard(monkeypatch)
    thread, out = _pressed(lambda: site.begin(TRAINING))
    assert card.reading.wait(TIMEOUT)
    locks = {"the runner's": runner._lock, "the runtime's": rt._lock, "the storyboards'": rt._boards,  # noqa: SLF001
             "the downloads'": runner.downloads._lock, "the store's": site.train.store._lock}  # noqa: SLF001  # fmt: skip
    assert [name for name, lock in locks.items() if not _free(lock)] == []
    with rt._gpu.starting_scene():  # noqa: SLF001 - a scene start began while the card was read
        card.go.set()
        thread.join(TIMEOUT)
        assert isinstance(out[0], jobs.TrainingRejected) and str(out[0]) == BUSY_SCENE
    assert not runner.running and site.children == []


@pytest.mark.parametrize("what", ["the GPU", "the actor", "the app"])
def test_what_changed_while_the_card_was_read_is_seen(tmp_path, monkeypatch, what) -> None:
    rig = JobRig(tmp_path)
    card = SlowCard(monkeypatch)
    try:
        aid = rig.actor()
        thread, out = _pressed(lambda: rig.runner.start(aid))
        assert card.reading.wait(TIMEOUT)
        if what == "the GPU":
            rig.host.busy = "a segment is being made; start this when it is published"
        elif what == "the actor":
            rig.cast.delete_actor(aid)
        else:
            rig.runner.close()
        card.go.set()
        thread.join(TIMEOUT)
        words = {"the GPU": "a segment is being made; start this when it is published", "the actor": "no such actor in the cast",
                 "the app": "the app is stopping"}[what]  # fmt: skip
        assert isinstance(out[0], KeyError if what == "the actor" else jobs.TrainingRejected) and str(out[0]) == words
        _nothing_began(rig)
    finally:
        card.go.set()
        rig.close()


def test_two_presses_at_once_start_one_training(tmp_path, monkeypatch) -> None:
    rig = JobRig(tmp_path)
    both, hold = threading.Barrier(2), threading.Event()

    def read() -> Card:
        both.wait(TIMEOUT)  # both passed their first checks
        return Card(30.8, 31.8)

    real = rig.runner._assets  # noqa: SLF001
    rig.runner._assets = lambda s: (hold.wait(TIMEOUT), real(s))[1]  # noqa: SLF001 - the job goes on after both presses
    try:
        aid = rig.actor()
        _card(monkeypatch, read)
        presses = [_pressed(lambda: rig.runner.start(aid)) for _ in range(2)]
        for thread, _ in presses:
            thread.join(TIMEOUT)
        refused = [out[0] for _, out in presses if isinstance(out[0], Exception)]
        assert [str(r) for r in refused] == ["a LoRA is training already; one training runs at a time"]
        assert not both.broken and both.n_waiting == 0
        hold.set()
        rig.wait()
        assert len(TrainingRows(rig.store).jobs()) == 1
    finally:
        hold.set()
        rig.close()


# --- the words, from one place ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("total, refused", [(NEED - 0.001, True), (NEED, False), (31.84, False)])
def test_the_doctor_and_train_decide_and_say_the_same(total, refused) -> None:
    assert [n for n in doctor.gpu_memory_notes(total) if "training" in n] == ([TOO_SMALL] if refused else [])
    assert handoff.card_refusal(Card(1.0, total)) == (TOO_SMALL if refused else None)


def _driver_says(tmp_path, card: Card) -> str:  # noqa: ANN001
    events = driver.Events(tmp_path / "events.jsonl")
    with pytest.raises(driver.HandoffRefused) as refused:
        driver.check_handoff("train", events, gpu=lambda: card, host=lambda: 41.0, commit=lambda: 90.0)
    return str(refused.value)


def test_a_card_below_the_need_is_not_told_to_close_other_programs(tmp_path) -> None:
    """Closing them cannot help there; on a card that could hold the trainer the words are as before."""

    def says(free: float, total: float) -> str | None:
        return handoff.shortfall({"vram_free_gib": free, "vram_total_gib": total, "host_avail_gib": 40.0}, NEED, 9.0)

    close = " (close other programs that use the GPU)"
    assert says(23.0, 24.0) == ("the GPU has 23.0 GiB free of 24.0 GiB after the video model stopped; training needs "
                                "28 GiB")  # fmt: skip
    assert _driver_says(tmp_path, Card(23.0, 24.0)) == "the GPU has 23.0 GiB free of 24.0 GiB; training needs 28 GiB"
    assert says(22.4, 31.8) == ("the GPU has 22.4 GiB free of 31.8 GiB after the video model stopped; training needs "
                                f"28 GiB{close}")  # fmt: skip
    assert _driver_says(tmp_path, Card(22.4, 31.8)) == ("the GPU has 22.4 GiB free of 31.8 GiB; training needs 28 "
                                                        f"GiB{close}")  # fmt: skip
