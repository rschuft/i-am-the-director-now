"""The media library's caches (post-S13 W45, the architecture pass's F7).

Each published bundle is verified once when it is first served (its ready manifest, its parts and every file hashed),
then its manifest is cached. Before W45 the caches were first in, first out at 256 entries without a hit refreshing an
entry, so a scene past 256 segments re-verified every bundle on every state read; and a miss hashed each file twice
(once for its part, once for the bundle). Now: a least-recently-used cache that never evicts the current scene's
media, and a miss hashes each file once. The same policy holds for the action timings and the upload hashes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from i_am_the_director_now.media import bundle
from i_am_the_director_now.media.bundle import BundleError, publish_bundle, read_published_bundle
from i_am_the_director_now.server import media_library
from i_am_the_director_now.server.media_library import MediaLibrary

from .test_media_bundle import _stage_action


def _published(root: Path, *names: str) -> Path:
    staging, published = root / "staging", root / "published"
    for name in names:
        _stage_action(staging / f"job-{name}")
        publish_bundle(staging / f"job-{name}", published, name)
    return published


def test_a_miss_hashes_each_file_of_the_bundle_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    published = _published(tmp_path, "scene_0001")
    hashed: list[str] = []
    real = bundle.sha256_file

    def counting(path):  # noqa: ANN001, ANN202
        hashed.append(Path(path).name)
        return real(path)

    monkeypatch.setattr(bundle, "sha256_file", counting)
    data = read_published_bundle(published / "scene_0001")
    assert sorted(hashed) == sorted(data["files"]) == ["action.mp4", "anchor.png"]  # once each


def test_a_part_listing_a_file_the_bundle_does_not_is_refused(tmp_path: Path) -> None:
    published = _published(tmp_path, "scene_0001")
    manifest = published / "scene_0001" / bundle.READY_MANIFEST
    text = manifest.read_text(encoding="ascii")
    data = bundle.json.loads(text)
    data["files"].pop("anchor.png")  # the ready manifest no longer lists a file its part lists
    body = {k: v for k, v in data.items() if k != "manifest_sha256"}
    manifest.write_text(bundle.json.dumps(bundle._sealed(body)), encoding="ascii")  # noqa: SLF001 - sealed again
    with pytest.raises(BundleError):
        read_published_bundle(published / "scene_0001")


def test_the_manifest_cache_keeps_the_recently_used_and_the_current_scene(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    names = [f"scene_{n:04d}" for n in range(1, 6)]
    published = _published(tmp_path, *names)
    reads: list[str] = []
    real = media_library.read_published_bundle

    def counting(path):  # noqa: ANN001, ANN202
        reads.append(Path(path).name)
        return real(path)

    monkeypatch.setattr(media_library, "read_published_bundle", counting)
    monkeypatch.setattr(media_library, "MANIFEST_CACHE", 2)
    scene = {"scene_0001", "scene_0002"}  # the current scene's bundles: never evicted, whatever their age
    lib = MediaLibrary(tmp_path / "uploads", published, pinned=lambda: set(scene))
    for name in names:
        assert lib.manifest(name) is not None
    assert reads == names  # one read per bundle so far
    for name in ("scene_0001", "scene_0002"):
        lib.manifest(name)
    assert reads == names  # the current scene's stayed although they were the oldest
    lib.manifest("scene_0005")  # the most recently used other one stayed too
    lib.manifest("scene_0003")  # an old one of another scene was evicted: read again
    assert reads[len(names):] == ["scene_0003"]
    # A hit refreshes an entry: with nothing pinned, the entry just used is the one kept.
    lib2 = MediaLibrary(tmp_path / "uploads", published)
    reads.clear()
    lib2.manifest("scene_0001"), lib2.manifest("scene_0002"), lib2.manifest("scene_0001")
    lib2.manifest("scene_0003")  # evicts the least recently used: scene_0002, not scene_0001
    lib2.manifest("scene_0001")
    assert reads == ["scene_0001", "scene_0002", "scene_0003"]
    lib2.manifest("scene_0002")
    assert reads[-1] == "scene_0002"


def test_timings_and_upload_hashes_follow_the_same_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(media_library, "MANIFEST_CACHE", 1)
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    ids = [f"upload_{n:016x}" for n in range(3)]
    for n, upload_id in enumerate(ids):
        (uploads / f"{upload_id}.png").write_bytes(b"png" * (n + 1))
    hashed: list[str] = []
    real = media_library.sha256_file

    def counting(path):  # noqa: ANN001, ANN202
        hashed.append(Path(path).stem)
        return real(path)

    monkeypatch.setattr(media_library, "sha256_file", counting)
    lib = MediaLibrary(uploads, tmp_path / "published", pinned=lambda: {ids[0]})
    for upload_id in ids:
        assert lib.resolve(upload_id, "image.png") is not None
    assert lib.resolve(ids[0], "image.png") is not None  # pinned: not hashed again
    assert hashed == ids
    assert lib.resolve(ids[1], "image.png") is not None  # evicted by the third: hashed again
    assert hashed == [*ids, ids[1]]
