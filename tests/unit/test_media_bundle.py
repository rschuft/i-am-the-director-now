"""Staging part manifests and the atomic publish primitive (in-memory files, no FFmpeg)."""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from i_am_the_director_now.media import bundle
from i_am_the_director_now.media.bundle import (
    KIND_ACTION,
    KIND_ANCHOR,
    READY_MANIFEST,
    BundleError,
    BundleIncomplete,
    RetryPolicy,
    inspect_published_bundle,
    publish_bundle,
    read_part_manifest,
    read_published_bundle,
    stage_file_record,
    write_part_manifest,
)

from .legacy_media import legacy_action_bundle, legacy_initial_idle_bundle

ANCHOR = {"file": "anchor.png", "sha256": hashlib.sha256(b"anchor-pixels").hexdigest(), "width": 576, "height": 320}


def _stage_action(staging: Path) -> dict:
    staging.mkdir(parents=True)
    (staging / "action.mp4").write_bytes(b"action-bytes" * 100)
    (staging / "anchor.png").write_bytes(b"anchor-pixels")
    files = (
        stage_file_record(staging / "action.mp4", "action_video"),
        stage_file_record(staging / "anchor.png", "next_anchor"),
    )
    return write_part_manifest(staging, "action", files=files, anchor=ANCHOR, body={"job_id": staging.name})


def _stage_opening_anchor(staging: Path) -> dict:
    staging.mkdir(parents=True)
    (staging / "anchor.png").write_bytes(b"anchor-pixels")
    files = (stage_file_record(staging / "anchor.png", "next_anchor"),)
    return write_part_manifest(staging, "anchor", files=files, anchor=ANCHOR, body={"job_id": staging.name})


@pytest.fixture
def media(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "media" / "staging", tmp_path / "media" / "published"


def test_part_manifest_is_sealed_checksummed_and_not_publishable(media) -> None:
    staging_root, _ = media
    manifest = _stage_action(staging_root / "job1")
    on_disk = json.loads((staging_root / "job1" / "action.part.json").read_text(encoding="ascii"))
    assert on_disk == manifest
    assert manifest["publishable"] is False
    assert manifest["files"]["action.mp4"]["sha256"] == hashlib.sha256(b"action-bytes" * 100).hexdigest()
    assert manifest["files"]["anchor.png"]["bytes"] == len(b"anchor-pixels")
    assert "does not establish semantic" in manifest["notice"]
    assert read_part_manifest(staging_root / "job1", "action") == manifest
    assert read_part_manifest(staging_root / "job1", "anchor") is None


def test_part_manifest_detects_tampering(media) -> None:
    staging_root, _ = media
    staging = staging_root / "job1"
    _stage_action(staging)
    (staging / "action.mp4").write_bytes(b"action-bytes" * 99 + b"ACTION-BYTES")  # same size, other content
    with pytest.raises(BundleError, match="does not match"):
        read_part_manifest(staging, "action")
    data = json.loads((staging / "action.part.json").read_text(encoding="ascii"))
    data["job_id"] = "other"
    (staging / "action.part.json").write_text(json.dumps(data), encoding="ascii")
    with pytest.raises(BundleError, match="self-check"):
        read_part_manifest(staging, "action")


def test_part_manifest_is_write_once_and_written_after_its_files(media) -> None:
    staging_root, _ = media
    staging = staging_root / "job1"
    _stage_action(staging)
    with pytest.raises(BundleError, match="written once"):
        files = (stage_file_record(staging / "anchor.png", "x"),)
        write_part_manifest(staging, "action", files=files, anchor=ANCHOR, body={})
    record = stage_file_record(staging / "anchor.png", "x")
    (staging / "anchor.png").write_bytes(b"short")
    with pytest.raises(BundleError, match="missing or incomplete"):
        write_part_manifest(staging, "anchor", files=(record,), anchor=ANCHOR, body={})


def test_publish_refuses_a_directory_with_nothing_staged(media) -> None:
    staging_root, published_root = media
    (staging_root / "job1").mkdir(parents=True)
    with pytest.raises(BundleIncomplete, match="nothing is staged"):
        publish_bundle(staging_root / "job1", published_root, "scene_0001")
    assert not (published_root / "scene_0001").exists()
    assert not (staging_root / "job1" / READY_MANIFEST).exists()


def test_publish_moves_a_complete_bundle_atomically(media) -> None:
    staging_root, published_root = media
    action = _stage_action(staging_root / "job1")
    published = publish_bundle(staging_root / "job1", published_root, "scene_0001")
    assert not (staging_root / "job1").exists()
    assert published.path == published_root / "scene_0001" and published.rename_attempts == 1
    data = read_published_bundle(published.path)
    assert data["ready"] is True and data["kind"] == KIND_ACTION
    assert data["parts"]["action"]["manifest_sha256"] == action["manifest_sha256"]
    assert set(data["parts"]) == {"action"}
    assert set(data["files"]) == {"action.mp4", "anchor.png"}
    assert data["anchor"]["sha256"] == ANCHOR["sha256"]
    _stage_action(staging_root / "job2")
    with pytest.raises(BundleError, match="already published"):
        publish_bundle(staging_root / "job2", published_root, "scene_0001")
    assert read_published_bundle(published.path) == data  # never overwritten


def test_an_image_only_opening_bundle_holds_its_anchor_alone(media) -> None:
    staging_root, published_root = media
    _stage_opening_anchor(staging_root / "a0")
    data = read_published_bundle(publish_bundle(staging_root / "a0", published_root, "scene_0000").path)
    assert data["kind"] == KIND_ANCHOR and set(data["files"]) == {"anchor.png"}
    assert data["anchor"]["sha256"] == ANCHOR["sha256"]


def test_publish_refuses_an_action_and_an_opening_anchor_in_one_bundle(media) -> None:
    staging_root, published_root = media
    staging = staging_root / "job1"
    _stage_action(staging)
    files = (stage_file_record(staging / "anchor.png", "next_anchor"),)
    write_part_manifest(staging, "anchor", files=files, anchor=ANCHOR, body={})
    with pytest.raises(BundleError, match="cannot share a bundle"):
        publish_bundle(staging, published_root, "scene_0001")
    assert not published_root.exists() or not any(published_root.iterdir())


def test_publish_refuses_a_partial_directory(media) -> None:
    staging_root, published_root = media
    _stage_action(staging_root / "job1")
    (staging_root / "job1" / "action.mp4.partial").write_bytes(b"half")
    with pytest.raises(BundleError, match="unlisted entries"):
        publish_bundle(staging_root / "job1", published_root, "scene_0001")
    assert not (published_root / "scene_0001").exists()


def test_crash_between_ready_manifest_and_rename_publishes_nothing(media, monkeypatch) -> None:
    staging_root, published_root = media
    _stage_action(staging_root / "job1")

    class Crash(BaseException):
        pass

    def crash(*_args):
        raise Crash

    monkeypatch.setattr(bundle.os, "rename", crash)
    with pytest.raises(Crash):
        publish_bundle(staging_root / "job1", published_root, "scene_0001")
    assert list(published_root.iterdir()) == []
    assert (staging_root / "job1" / READY_MANIFEST).is_file()  # complete, still only staged
    monkeypatch.undo()
    # Recovery: the same staged bundle publishes cleanly afterwards.
    read_published_bundle(publish_bundle(staging_root / "job1", published_root, "scene_0001").path)
    print("\nEVIDENCE transactional: crash before rename -> published/ empty; retry publishes the verified bundle")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows share-mode locking")
def test_publish_retries_while_a_staged_file_is_held_open(media) -> None:
    staging_root, published_root = media
    _stage_action(staging_root / "job1")
    handle = open(staging_root / "job1" / "action.mp4", "rb")  # no FILE_SHARE_DELETE: blocks the rename
    sleeps: list[float] = []

    def release_after_first_failure(delay: float) -> None:
        sleeps.append(delay)
        handle.close()  # the "scanner" lets go

    try:
        published = publish_bundle(
            staging_root / "job1", published_root, "scene_0001", retry=RetryPolicy(sleep=release_after_first_failure)
        )
    finally:
        handle.close()
    assert published.rename_attempts == 2 and len(sleeps) == 1
    read_published_bundle(published.path)
    print(f"\nEVIDENCE lock retry: rename blocked by an open handle, published on attempt {published.rename_attempts}")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows share-mode locking")
def test_publish_gives_up_on_a_persistent_lock_without_publishing(media) -> None:
    staging_root, published_root = media
    _stage_action(staging_root / "job1")
    sleeps: list[float] = []
    with open(staging_root / "job1" / "action.mp4", "rb"):
        with pytest.raises(PermissionError):
            publish_bundle(
                staging_root / "job1", published_root, "scene_0001", retry=RetryPolicy(attempts=4, sleep=sleeps.append)
            )
    assert sleeps == [0.025, 0.05, 0.1]
    assert list(published_root.iterdir()) == []
    assert read_part_manifest(staging_root / "job1", "action") is not None


def test_retry_policy_does_not_retry_real_errors() -> None:
    calls = []

    def missing() -> None:
        calls.append(1)
        raise FileNotFoundError(2, "gone")

    with pytest.raises(FileNotFoundError):
        RetryPolicy(sleep=lambda _d: pytest.fail("must not sleep")).run(missing, "op")
    assert calls == [1]


def test_publish_rejects_bad_bundle_ids(media) -> None:
    staging_root, published_root = media
    _stage_action(staging_root / "job1")
    for bad in ("", "..", "a/b", "a\\b", "x" * 65):
        with pytest.raises(BundleError):
            publish_bundle(staging_root / "job1", published_root, bad)


def test_stage_file_names_are_plain(tmp_path: Path) -> None:
    odd = tmp_path / "with space.mp4"
    odd.write_bytes(b"x")
    with pytest.raises(BundleError):
        stage_file_record(odd, "x")
    assert os.path.exists(odd)


def test_inspect_published_bundle_verifies_and_reports_the_conditioning_image(media) -> None:
    staging_root, published_root = media
    staging = staging_root / "e0001-r000002-action"
    staging.mkdir(parents=True)
    (staging / "action.mp4").write_bytes(b"action-bytes" * 100)
    (staging / "anchor.png").write_bytes(b"anchor-pixels")
    files = (stage_file_record(staging / "action.mp4", "action_video"),
             stage_file_record(staging / "anchor.png", "next_anchor"))  # fmt: skip
    frame0 = {"path": "x.png", "frame_idx": 0, "binding": "replace", "strength": 1.0, "sha256": "c" * 64}
    write_part_manifest(staging, "action", files=files, anchor=ANCHOR, body={"provenance": {"conditioning": [frame0]}})
    publish_bundle(staging, published_root, staging.name)
    found = inspect_published_bundle(published_root, staging.name)
    assert (found.kind, found.anchor_file, found.anchor_sha256, found.conditioning_sha256) == (
        KIND_ACTION, "anchor.png", ANCHOR["sha256"], "c" * 64)  # fmt: skip
    assert inspect_published_bundle(published_root, "missing") is None
    assert inspect_published_bundle(published_root, "../escape") is None
    (published_root / staging.name / "action.mp4").write_bytes(b"tampered")
    assert inspect_published_bundle(published_root, staging.name) is None  # does not verify


def test_inspect_refuses_an_action_without_conditioning_provenance(media) -> None:
    staging_root, published_root = media
    _stage_action(staging_root / "job1")  # its part body has no provenance
    publish_bundle(staging_root / "job1", published_root, "job1")
    assert inspect_published_bundle(published_root, "job1") is None


def test_a_bundle_of_an_earlier_build_stays_readable_and_verifiable(tmp_path) -> None:
    root = tmp_path / "published"
    directory = legacy_action_bundle(root, "e0001-r000002-action", conditioning_sha256="d" * 64)
    data = read_published_bundle(directory)
    assert data["kind"] == "action+idle" and set(data["files"]) == {"action.mp4", "idle.mp4", "anchor.png"}
    found = inspect_published_bundle(root, "e0001-r000002-action")
    assert (found.kind, found.conditioning_sha256) == ("action+idle", "d" * 64)
    (directory / "idle.mp4").write_bytes(b"damaged")
    assert inspect_published_bundle(root, "e0001-r000002-action") is None  # its idle part still verifies strictly
    opening = legacy_initial_idle_bundle(root, "e0001-r000001-a0idle")
    assert read_published_bundle(opening)["kind"] == "initial-idle"
    assert inspect_published_bundle(root, "e0001-r000001-a0idle").conditioning_sha256 is None
