"""Post-S13 W1e: what the director is sent: references at about the scene's size, image-first openings, a pre-warm."""

import base64
import hashlib
import io
from pathlib import Path

from PIL import Image

from i_am_the_director_now.steering.director import (
    PREWARM_TEXT,
    Director,
    DirectorReference,
    MemoryDescriptionCache,
    build_messages,
    image_area,
    scaled_for_director,
)
from i_am_the_director_now.steering.llama_server import LlamaRequestTimeout

from tests.unit.director_replies import reply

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
    transport = FakeTransport("People: 0\nPlace: A grey room.",
                              "People: 1\nThe woman has brown hair and wears a blue top.\nPlace: A grey studio.",
                              reply())  # fmt: skip
    cache = MemoryDescriptionCache()
    Director(transport, prompts, BUNDLE).resolve_opening(frame, "she waves", prompts.current().sha256,
                                                         references=[reference], descriptions=cache)  # fmt: skip
    w, h = _sent_size(transport.calls[1][0])  # after the upload's own description
    assert abs(w * h - 1024 * 576) < 0.01 * 1024 * 576 and w < h  # the scene's area, the reference's shape
    cast = transport.calls[2][0]["messages"][1]["content"][1]["text"]
    assert "Wren: The woman has brown hair and wears a blue top." in cast  # the people part, by role
    assert next(iter(cache._items)).sha256 == sha  # cached by the stored reference's identity


def test_an_opening_sends_the_image_right_after_the_system_prompt(prompts, tmp_path) -> None:
    frame = _png(tmp_path / "frame.png", (768, 448))
    transport = FakeTransport("People: 0\nPlace: A quiet room with a table.", reply())
    Director(transport, prompts, BUNDLE).resolve_opening(frame, "dust drifts", prompts.current().sha256)
    described, action, scene = (call[0]["messages"] for call in transport.calls)
    for messages in (described, action, scene):  # the same prefix: system prompt, then the same image
        assert messages[0] == {"role": "system", "content": prompts.current().text}
        assert messages[1]["content"][0] == described[1]["content"][0]
    assert action[1]["content"][1]["text"].startswith("## Current task: opening shot")
    plain = build_messages("S", "T", "data:x", "L", "w")
    assert plain[0]["content"] == "S\n\nT" and plain[1]["content"][1]["text"] == "L: w"  # a continuation's order


def test_the_pre_warm_is_one_tiny_request_and_never_fails(prompts) -> None:
    transport = FakeTransport("ok", LlamaRequestTimeout("slow"))
    director = Director(transport, prompts, BUNDLE)
    assert director.prewarm() is not None
    payload = transport.calls[0][0]
    assert payload["max_tokens"] == 1 and payload["messages"] == [
        {"role": "system", "content": prompts.current().text}, {"role": "user", "content": PREWARM_TEXT}]
    assert director.prewarm() is None  # a timeout is only recorded
