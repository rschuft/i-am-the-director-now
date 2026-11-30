"""W6: "Start again" after a failed opening (the supervisor's decision on W4: an interrupted or failed opening still
fails its scene and its opening revision never moves; the page offers a one-click way to start again instead).

Start again opens a NEW scene (a new epoch) from the failed scene's starting image (its first frame as it was cut),
seed prompt, director setting, Preserve styling switch, size and references; the failed scene stays failed. The
runtime is the real :class:`SceneRuntime` over the fake media, director and renderer of ``test_scene_runtime.py``.
"""

from __future__ import annotations

import hashlib
import shutil
import threading
from pathlib import Path

import pytest

from i_am_the_director_now.domain.coordinator import SubmissionRejected
from i_am_the_director_now.application.runtime import NormalizedUpload, ReferenceUpload
from i_am_the_director_now.domain.types import EpochStatus, Phase

from .test_scene_runtime import TIMEOUT, Site, _published, _status, _stop_mid_job

WORDS = "she drops the vase"


def _normalize_reference(source, dest):  # noqa: ANN001, ANN202 - the fake media copies, like its uploads
    shutil.copyfile(source, dest)
    return NormalizedUpload(Path(dest), hashlib.sha256(Path(dest).read_bytes()).hexdigest(), 64, 64)


def _site(tmp_path):  # noqa: ANN001, ANN202
    site = Site(tmp_path)
    site.media.normalize_reference = _normalize_reference
    rt = site.start()
    rt._check_start_size = lambda *args: None  # the fake media's images are not decodable pictures
    return site, rt


def _failed(rt) -> None:  # noqa: ANN001
    rt.wait_until(lambda s: s.epoch_status is EpochStatus.FAILED, TIMEOUT)


def test_a_failed_opening_starts_again_as_a_new_scene_with_the_same_image_words_and_settings(tmp_path) -> None:
    site, rt = _site(tmp_path)
    try:
        site.renderer.fail_prompts.add("vase")
        first = rt.submit_seed(site.image, WORDS, direct=True, size=(1024, 576),
                               references=[ReferenceUpload(site.portrait, "Anna", "subject")])  # fmt: skip
        _failed(rt)
        failed = rt.snapshot().record(first)
        assert failed.status is Phase.FAILED
        before = rt.store.session(1)
        site.renderer.fail_prompts.clear()

        again = _published(rt, rt.start_again())
        snap = rt.snapshot()
        assert (again.epoch, snap.epoch, snap.epoch_status) == (2, 2, EpochStatus.READY)
        assert (again.kind.value, again.instruction, again.direction_mode.value) == ("seeded_opening", WORDS, "direct")
        opening = site.renderer.requests[-1]
        assert (opening.width, opening.height, opening.prompt) == (1024, 576, WORDS)
        session = rt.store.session(2)
        assert session.upload.sha256 == before.upload.sha256 and session.upload.path != before.upload.path
        assert session.seed_prompt == WORDS and session.size == (1024, 576) and session.hold is False
        assert [(r.label, r.role, r.sha256) for r in rt.store.references(2)] == \
            [(r.label, r.role, r.sha256) for r in rt.store.references(1)]  # fmt: skip
        assert {r.path for r in rt.store.references(2)}.isdisjoint({r.path for r in rt.store.references(1)})
        # The failed scene stays failed; its opening revision never moves.
        after = rt.store.session(1)
        assert after.status is EpochStatus.FAILED and after.opening_revision == before.opening_revision == first
        assert rt.snapshot().record(first) is None or rt.snapshot().record(first).status is Phase.FAILED
        # Only a scene whose opening failed starts again.
        with pytest.raises(SubmissionRejected, match="only a scene whose opening failed"):
            rt.start_again()
    finally:
        rt.close()


def test_an_opening_the_app_stop_cut_off_starts_again_after_the_restart(tmp_path) -> None:
    site, rt = _site(tmp_path)
    site.media.anchor_gate = gate = threading.Event()
    try:
        r1 = rt.submit_seed(site.image)  # image only: the literal anchor
        rt.wait_until(_status(r1, Phase.RENDERING), TIMEOUT)
    finally:
        _stop_mid_job(rt, gate)
    rt = site.start()
    rt._check_start_size = lambda *args: None
    try:
        assert rt.snapshot().epoch_status is EpochStatus.FAILED
        again = _published(rt, rt.start_again())
        assert (again.epoch, again.kind.value, again.instruction) == (2, "literal_anchor", None)
        assert rt.store.session(1).status is EpochStatus.FAILED
    finally:
        rt.close()


def test_nothing_starts_again_without_a_failed_opening_or_without_its_image(tmp_path) -> None:
    site, rt = _site(tmp_path)
    try:
        with pytest.raises(SubmissionRejected, match="only a scene whose opening failed"):
            rt.start_again()  # no scene at all
        site.renderer.fail_prompts.add("vase")
        rt.submit_seed(site.image, WORDS, direct=True)
        _failed(rt)
        import os

        os.unlink(rt.store.session(1).upload.path)  # e.g. removed by hand
        with pytest.raises(SubmissionRejected, match="starting image is gone"):
            rt.start_again()
        assert rt.snapshot().epoch == 1  # nothing changed
    finally:
        rt.close()
