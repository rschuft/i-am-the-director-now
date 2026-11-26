"""Post-S13 MC1: the caching rule of served files (``media/cache_policy.py``).

A response marked immutable has a URL that names exactly its bytes (their content tag); anything else is revalidated.
"""

from __future__ import annotations

import hashlib
import os

import pytest

from i_am_the_director_now.media import cache_policy as cp

SHA = hashlib.sha256(b"segment").hexdigest()
OTHER = hashlib.sha256(b"another segment").hexdigest()


def test_a_content_tag_is_the_first_16_hex_digits_of_the_sha256() -> None:
    assert cp.tag(SHA) == SHA[:16] and len(cp.tag(SHA)) == cp.TAG_CHARS == 16
    for bad in ("", "abc", SHA.upper(), SHA[:63], SHA + "0", "g" * 64, None):
        with pytest.raises(ValueError):
            cp.tag(bad)


def test_a_tag_names_only_the_bytes_it_was_made_from() -> None:
    assert cp.names(cp.tag(SHA), SHA)
    assert not cp.names(cp.tag(OTHER), SHA)
    assert not cp.names(SHA[:15], SHA) and not cp.names(SHA[:17], SHA)  # exactly 16 digits
    assert not cp.names(SHA[:16].upper(), SHA) and not cp.names(None, SHA) and not cp.names("", SHA)
    assert not cp.names("../../../etc/xx", SHA)


def test_a_versioned_url_carries_the_tag_as_its_query() -> None:
    assert cp.versioned("/lora-references/wren-3f9a/reference.png", SHA) == (
        f"/lora-references/wren-3f9a/reference.png?v={SHA[:16]}")  # fmt: skip


def test_only_a_tagged_url_is_immutable_and_every_answer_carries_its_etag() -> None:
    tagged = cp.headers(f'"{SHA}"', immutable=True)
    assert tagged["Cache-Control"] == "private, max-age=31536000, immutable" and tagged["ETag"] == f'"{SHA}"'
    plain = cp.headers(f'"{SHA}"', immutable=False)
    assert plain["Cache-Control"] == "no-cache" and "immutable" not in plain["Cache-Control"]
    assert plain["ETag"] == f'"{SHA}"' and plain["X-Content-Type-Options"] == "nosniff"


def test_if_none_match_is_answered_for_the_same_etag_only() -> None:
    etag = f'"{SHA}"'
    assert cp.not_modified(etag, etag) and cp.not_modified(f'W/{etag}', etag) and cp.not_modified("*", etag)
    assert cp.not_modified(f'"{OTHER}", {etag}', etag)
    assert not cp.not_modified(None, etag) and not cp.not_modified(f'"{OTHER}"', etag) and not cp.not_modified("", etag)


def test_file_digests_follow_a_rewritten_file(tmp_path) -> None:
    path = tmp_path / "step-00006.mp4"
    path.write_bytes(b"first clip")
    digests = cp.FileDigests(capacity=2)
    assert digests.sha256(path) == hashlib.sha256(b"first clip").hexdigest() == cp.sha256_file(path)
    path.write_bytes(b"other clip")  # the same size
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))  # never within one mtime tick
    assert digests.sha256(path) == hashlib.sha256(b"other clip").hexdigest()
    assert digests.sha256(tmp_path / "gone.mp4") is None and cp.sha256_file(tmp_path / "gone.mp4") is None
