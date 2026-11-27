"""Post-S13 W1e: what the director is sent of a reference image: a copy at about the scene's size."""

import base64
import hashlib
import io
from pathlib import Path

from PIL import Image

from i_am_the_director_now.steering.director import (
    Director,
    DirectorReference,
    MemoryDescriptionCache,
    image_area,
    scaled_for_director,
)

from .test_director import BUNDLE, FakeTransport, prompts  # noqa: F401  (the prompts fixture)


def _png(path: Path, size: tuple[int, int], color=(120, 90, 60)) -> Path:  # noqa: ANN001
    Image.new("RGB", size, color).save(path, "PNG")
    return path


def _sent_size(payload: dict) -> tuple[int, int]:
    url = payload["messages"][1]["content"][0]["image_url"]["url"]
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
        return image.size


def test_a_reference_is_sent_at_about_the_scenes_size_and_never_enlarged(tmp_path) -> None:
    big = _png(tmp_path / "big.png", (1536, 2048)).read_bytes()
    data, mime = scaled_for_director(big, "image/png", 768 * 448)
    with Image.open(io.BytesIO(data)) as image:
        w, h = image.size
    assert mime == "image/png" and abs(w * h - 768 * 448) < 0.01 * 768 * 448 and abs(w / h - 0.75) < 0.01
    small = _png(tmp_path / "small.png", (96, 64)).read_bytes()
    assert scaled_for_director(small, "image/png", 768 * 448) == (small, "image/png")
    assert image_area(big) == 1536 * 2048 and image_area(b"not an image") is None


def test_the_director_describes_a_large_reference_from_a_scaled_copy(prompts, tmp_path) -> None:
    frame = _png(tmp_path / "frame.png", (1024, 576))
    ref = _png(tmp_path / "ref.png", (1536, 2048), (200, 180, 160))
    sha = hashlib.sha256(ref.read_bytes()).hexdigest()
    reference = DirectorReference(1, "subject", "Wren", ref, sha)
    transport = FakeTransport("People: 1\nThe woman has brown hair and wears a blue top.\nPlace: A grey studio.",
                              "Wren waves slowly at the window and then lowers her hand.")
    cache = MemoryDescriptionCache()
    result = Director(transport, prompts, BUNDLE).resolve_opening(frame, "she waves", prompts.current().sha256,
                                                                  references=[reference], descriptions=cache)  # fmt: skip
    w, h = _sent_size(transport.calls[0][0])
    assert abs(w * h - 1024 * 576) < 0.01 * 1024 * 576 and w < h  # the scene's area, the reference's shape
    assert result.appearance == "Wren: The woman has brown hair and wears a blue top."  # the people part, by role
    assert next(iter(cache._items)).sha256 == sha  # cached by the stored reference's identity
