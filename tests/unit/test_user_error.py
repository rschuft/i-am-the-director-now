"""Every error written for the user has the words it was given, and only those (``domain/user_error.py``).

The classes are found by importing the app, so that a new one is covered: one that takes more than its words must be
added to :data:`MADE`. No GPU."""

from __future__ import annotations

import copy
import importlib
import pickle
import pkgutil

import pytest

import i_am_the_director_now as app
from i_am_the_director_now import page_errors
from i_am_the_director_now.application.runtime_support import director_failure
from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.domain.types import NotFound
from i_am_the_director_now.domain.user_error import UserError, words_or_none, words_or_raise
from i_am_the_director_now.host_memory import FILL_FAILED, HostMemoryError
from i_am_the_director_now.imagegen import jobs as imagegen_jobs
from i_am_the_director_now.imagegen import still
from i_am_the_director_now.inference import client, protocol
from i_am_the_director_now.models import downloads
from i_am_the_director_now.server.events import InvalidResumePoint
from i_am_the_director_now.training import environment
from i_am_the_director_now.training import jobs as training_jobs

WORDS = "Made-up words for the user."
TECHNICAL = r"MadeUpInternalError: cannot open D:\made-up\private\model.bin"
# What only a model's own process imports (it needs torch), and what starts the app or a command.
OWN_PROCESS = ("inference.gguf_decode", "inference.lora_fuse", "inference.ltx_adapter", "inference.nvfp4",
               "inference.redo_splice", "inference.weight_decode", "vendored.birefnet")  # fmt: skip
OFFER = {"text": WORDS, "enough_space": True, "space_text": "It needs 9 GB.", "access": {"text": "Sign in first."}}
SHORT = {**OFFER, "enough_space": False}
TOO_LONG = environment.CHECK_TOO_LONG.format(minutes=round(environment.CHECK_TIMEOUT_S / 60))
WORKER = protocol.ErrorMessage("job", "HOST_MEMORY", TECHNICAL, True)
# The classes that take more (or something else) than their words: how one is made, and the words it then has.
MADE = {
    HostMemoryError: (lambda c: c(WORDS, "ram", {"made": 1}), WORDS),
    still.StillUnavailable: (lambda c: c(still.MEMORY, WORDS, {"made": 1}, host_short_gib=1.0), WORDS),
    downloads.ModelsNeeded: (lambda c: c(SHORT), f"{WORDS} It needs 9 GB."),
    downloads.AccessNeeded: (lambda c: c(OFFER), "Sign in first."),
    training_jobs.ModelsNeeded: (lambda c: c(SHORT), f"{WORDS} It needs 9 GB."),
    environment.CheckStopped: (lambda c: c(True), TOO_LONG),
    InvalidResumePoint: (lambda c: c(), "invalid event id; reload the page"),
    client.WorkerMemoryError: (lambda c: c(WORKER), FILL_FAILED),
    # A process that stopped without its result: a technical kind of a user error.
    imagegen_jobs.StepStopped: (lambda c: c(TECHNICAL), None),
    training_jobs.StepStopped: (lambda c: c(TECHNICAL), None),
}


def user_errors() -> list[type[UserError]]:
    """Every class of the app that is a user error."""
    prefix = f"{app.__name__}."
    for module in pkgutil.walk_packages(app.__path__, prefix):
        if module.name.removeprefix(prefix) not in OWN_PROCESS and not module.name.endswith("__main__"):
            importlib.import_module(module.name)
    found: dict[type[UserError], None] = {}
    waiting = [UserError]
    while waiting:
        for kind in type.__subclasses__(waiting.pop()):
            waiting.append(kind)
            if kind.__module__.startswith(prefix):
                found[kind] = None
    return sorted(found, key=lambda c: (c.__module__, c.__name__))


def test_every_class_for_the_user_has_exactly_the_words_it_was_given() -> None:
    kinds = user_errors()
    assert len(kinds) >= 55 and set(MADE) <= set(kinds)
    for kind in kinds:
        make, words = MADE.get(kind, (lambda c: c(WORDS), WORDS))
        error = make(kind)
        assert (error.user_words, words_or_none(error), page_errors.words(error)) == (words, words, words), kind
        assert str(error) == (words or TECHNICAL), kind  # for the log
        error.args = (TECHNICAL,)
        error.add_note(TECHNICAL)
        error.__cause__ = RuntimeError(TECHNICAL)
        assert (words_or_none(error), page_errors.words(error)) == (words, words), kind
        assert page_errors.page_text(error, "It failed.") == (words or "It failed."), kind
        if words is not None:
            assert words_or_raise(error) == words, kind
            assert page_errors.recorded(error) == f"{kind.__name__}: {words}", kind


def test_an_error_s_other_data_and_its_kind_are_kept() -> None:
    """What catches it, or reads more than its words, finds it as before."""
    short = MADE[HostMemoryError][0](HostMemoryError)
    assert (short.short, short.figures, isinstance(short, RuntimeError)) == ("ram", {"made": 1}, True)
    refused = MADE[still.StillUnavailable][0](still.StillUnavailable)
    assert (refused.code, refused.figures, refused.host_short_gib) == (still.MEMORY, {"made": 1}, 1.0)
    assert MADE[downloads.AccessNeeded][0](downloads.AccessNeeded).offer is OFFER
    memory = client.WorkerMemoryError(WORKER)
    assert (memory.code, memory.detail, memory.fatal, memory.page_words) == ("HOST_MEMORY", TECHNICAL, True, None)
    assert isinstance(memory, client.WorkerJobError) and str(memory) == FILL_FAILED
    assert isinstance(NotFound("x"), KeyError) and str(NotFound("no such beat")) == "no such beat"
    assert isinstance(SubmissionRejected("x"), ValueError)


@pytest.mark.parametrize("again", [copy.copy, copy.deepcopy, lambda e: pickle.loads(pickle.dumps(e))],
                         ids=["copy", "deepcopy", "pickle"])
def test_a_copy_keeps_the_words(again) -> None:  # noqa: ANN001
    for kind in user_errors():
        if kind in MADE and MADE[kind][1] is not None:
            continue  # what takes more than its words can not be copied by its arguments
        make, words = MADE.get(kind, (lambda c: c(WORDS), WORDS))
        error = make(kind)
        error.args = (TECHNICAL,)
        assert again(error).user_words == words, kind


def test_an_error_without_words_has_nothing_to_show() -> None:
    technical = UserError(None, TECHNICAL)
    assert str(technical) == TECHNICAL
    odd = [technical, SubmissionRejected(None, TECHNICAL), RuntimeError(TECHNICAL), NotFound(""), NotFound(" .")]
    odd += [SubmissionRejected(RuntimeError(TECHNICAL))]  # type: ignore[arg-type] - an error is not its words
    bare = SubmissionRejected.__new__(SubmissionRejected, TECHNICAL)  # never initialized
    similar = RuntimeError(TECHNICAL)
    similar.user_words = TECHNICAL  # type: ignore[attr-defined] - not a user error
    for error in (*odd, bare, similar):
        assert words_or_none(error) is None and page_errors.words(error) is None, repr(error)
        assert page_errors.page_text(error, "It failed.") == "It failed."
        with pytest.raises(type(error)) as raised:
            words_or_raise(error)
        assert raised.value is error


def test_fixed_words_of_a_technical_error_are_shown_as_before() -> None:
    crashed = client.WorkerCrashed(TECHNICAL)
    assert words_or_none(crashed) is None
    assert page_errors.words(crashed, "Try again.") == "The video worker stopped unexpectedly. Try again."
    out = client.WorkerJobError(protocol.ErrorMessage("job", "OOM", TECHNICAL, False))
    assert page_errors.words(out) == "The GPU ran out of memory." and page_errors.out_of_memory(out)


def test_a_wrapper_keeps_the_first_error_s_words_and_the_log_its_text() -> None:
    first = NotFound(WORDS)
    first.args = (TECHNICAL,)
    try:
        try:
            raise first
        except NotFound as exc:
            raise SubmissionRejected(words_or_raise(exc)) from exc
    except SubmissionRejected as exc:
        assert (exc.user_words, str(exc), exc.__cause__) == (WORDS, WORDS, first)
    detailed = SubmissionRejected(WORDS, TECHNICAL)
    assert (detailed.user_words, str(detailed)) == (WORDS, TECHNICAL)


def test_what_a_record_keeps_of_an_error() -> None:
    """Its class, and its words or else its technical text; after a class whose stored text is shown only words."""
    recorded = page_errors.recorded
    assert recorded(KeyError("frames")) == "KeyError: 'frames'"
    assert recorded(client.WorkerCrashed(TECHNICAL)) == f"WorkerCrashed: {TECHNICAL}"
    assert recorded(client.WorkerMemoryError(WORKER)) == f"WorkerMemoryError: {FILL_FAILED}"
    assert recorded(HostMemoryError(WORDS, "ram", {})) == f"HostMemoryError: {WORDS}"
    same_name = type("HostMemoryError", (RuntimeError,), {})(TECHNICAL)
    without = HostMemoryError(WORDS, "ram", {})
    without.user_words = None
    for error in (same_name, without):
        assert recorded(error) == "HostMemoryError:" and page_errors.stored_words(recorded(error)) is None
    assert director_failure(SubmissionRejected(WORDS, TECHNICAL)) == WORDS
    assert page_errors.stored_words(director_failure(SubmissionRejected(None, TECHNICAL))) is None
