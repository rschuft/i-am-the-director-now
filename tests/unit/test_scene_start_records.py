"""A scene start's own records (post-S13 W45, the architecture pass's smaller observations).

* The scene's model and framing records are written in the scene start's own transaction (they were two more
  transactions after it: a crash between them left a scene without its model record).
* A start refused after its image was normalized leaves no upload behind (without references it used to stay until a
  later start's clean-up).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from i_am_the_director_now.domain.coordinator import SubmissionRejected

from .test_keyframes import SIZE, KeyframeRig
from .test_scene_runtime import Site


def test_the_model_and_framing_records_are_written_with_the_scene_start(tmp_path: Path) -> None:
    site = Site(tmp_path)
    rt = site.start()
    store = rt.store
    transactions: list[str] = []
    real = store._transaction  # noqa: SLF001

    def counting():  # noqa: ANN202
        transactions.append("tx")
        return real()

    store._transaction = counting  # noqa: SLF001

    def no_second_write(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("the scene's records are written with its start, not after it")

    store.set_scene_model = store.set_scene_framing = no_second_write
    try:
        revision = rt.submit_seed(site.image)
        row = store.session(rt.snapshot().epoch)
        assert row is not None and row.model is not None and row.model["bundle_id"] == rt.snapshot().gpu_bundle_id
        assert rt.wait_for_revision(revision, 30.0) is not None
        assert transactions  # the start's step (and the literal anchor's publish) were saved
    finally:
        rt.close()


def test_a_refused_start_leaves_no_upload(tmp_path: Path) -> None:
    rig = KeyframeRig(tmp_path)
    rt = rig.start()
    try:
        uploads = Path(rig.media.uploads_root)
        before = sorted(p.name for p in uploads.iterdir()) if uploads.is_dir() else []
        with pytest.raises(SubmissionRejected):  # refused after the image was normalized (a keyframe that is gone)
            rt.submit_seed(rig.real, "she stands up", size=SIZE, keyframe="k_000000000000")
        after = sorted(p.name for p in uploads.iterdir()) if uploads.is_dir() else []
        assert after == before
    finally:
        rt.close()
