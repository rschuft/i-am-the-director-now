"""Live CPU director contract for cast captions (post-S13 L1a): the real pinned llama-server drafts the captions.

A cast actor's photos are boxed by the pinned YuNet detector (when fetched) and every crop is captioned by the
resident director in the cast's background thread: what is visible only, no name, the trigger prepended for the
trainer, cached by the crop's SHA-256. Runs on scratch roots (tests/windows_gpu/scratch_roots.py): nothing of the
Owner's configuration, data, media, logs or cast is read or written.

Opt-in, like test_director_live.py:
    .venv\\Scripts\\python.exe -I -m pytest -m director_live tests/contract/test_cast_live.py

Fixtures: the two generated adults of tests/fixtures/images (one photo each, and a composite of both). The director
samples at temperature 1, so the checks are on what every acceptable caption satisfies; ``IATDN_EVIDENCE_DIR=<folder>``
saves the captions.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
from PIL import Image

from i_am_the_director_now.cast.library import CastLibrary
from i_am_the_director_now.application.runtime import ServiceDirector
from i_am_the_director_now.models.face_detector import DetectorUnavailable
from i_am_the_director_now.persistence.store import MediaRoots, SqliteSceneStore
from i_am_the_director_now.steering.director import MAX_CAPTION_CHARS, start_director_service

pytestmark = [
    pytest.mark.director_live,
    pytest.mark.links("tools"),  # the director runs from .local\tools\llama (the path guard checks it)
    pytest.mark.skipif(sys.platform != "win32", reason="Windows build"),
]

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / "tests" / "fixtures" / "images"
TIMEOUT_S = 300.0


def _scratch(root: Path):
    spec = importlib.util.spec_from_file_location("scratch_roots", REPO / "tests" / "windows_gpu" / "scratch_roots.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # it defines a dataclass
    spec.loader.exec_module(module)
    return module.scratch_settings(root)


def _composite(path: Path) -> Path:
    with Image.open(IMAGES / "portrait.jpg") as a, Image.open(IMAGES / "person_beside_table.jpg") as b:
        h = 600
        a = a.convert("RGB").resize((round(a.width * h / a.height), h))
        b = b.convert("RGB").resize((round(b.width * h / b.height), h))
        out = Image.new("RGB", (a.width + b.width, h), (128, 128, 128))
        out.paste(a, (0, 0))
        out.paste(b, (a.width, 0))
    out.save(path, "JPEG", quality=92)
    return path


class Counting:
    """The director's caption port, counting the requests that reach the model."""

    def __init__(self, inner: ServiceDirector) -> None:
        self.inner, self.calls = inner, 0

    def caption_key(self):
        return self.inner.caption_key()

    def caption_image(self, image, previous=None):
        self.calls += 1
        return self.inner.caption_image(image, previous)


def test_cast_crops_are_captioned_by_the_live_director(tmp_path_factory) -> None:
    scratch = _scratch(tmp_path_factory.mktemp("scratch"))
    service = start_director_service(scratch)
    media = scratch.media_dir
    store = SqliteSceneStore.open(scratch.state_db_file, MediaRoots(media / "uploads", media / "staging",
                                                                     media / "published", scratch.cast_dir))  # fmt: skip
    try:
        from i_am_the_director_now.cast.faces import FaceDetector

        detector = FaceDetector(scratch.face_detector_dir)
    except DetectorUnavailable:
        detector = None
    captioner = Counting(ServiceDirector(service))
    cast = CastLibrary(scratch.cast_dir, store, detector=detector, captioner=captioner)
    try:
        ben = cast.create_actor("Ben")
        one = cast.add_photo(ben["actor_id"], IMAGES / "portrait.jpg")
        two = cast.add_photo(ben["actor_id"], _composite(scratch.state_root / "two.jpg"))
        if not one["box"]:
            cast.set_box(one["photo_id"], box={"x": 0, "y": 0, "w": one["width"], "h": one["height"]})
        if not two["box"]:  # several faces: the user clicks the man (the left one)
            left = min(range(len(two["faces"])), key=lambda i: two["faces"][i]["x"]) if two["faces"] else None
            cast.set_box(two["photo_id"], **({"face": left} if left is not None else
                                             {"box": {"x": 0, "y": 0, "w": 420, "h": 600}}))  # fmt: skip
        assert cast.wait_captions(TIMEOUT_S)
        photos = [cast.photo_view(p) for p in (one["photo_id"], two["photo_id"])]
        evidence = {"director": service.director.bundle_id, "detector": None if detector is None else detector.model_id,
                    "captions": [{"photo": p["photo_id"], "box": p["box"], "view": p["view"], "caption": p["caption"],
                                  "status": p["caption_status"], "error": p["caption_error"],
                                  "training_caption": p["training_caption"]} for p in photos]}  # fmt: skip
        print("\n" + json.dumps(evidence, indent=1, ensure_ascii=False))
        folder = os.environ.get("IATDN_EVIDENCE_DIR")
        if folder:
            (Path(folder) / "l1a-captions-live.json").write_text(json.dumps(evidence, indent=1, ensure_ascii=False),
                                                                  encoding="utf-8")  # fmt: skip
        drafted = [p for p in photos if p["caption"]]
        assert drafted, evidence  # temperature 1: a guard failure is possible, never on every crop
        for p in drafted:
            text = p["caption"]
            assert p["caption_origin"] == "drafted" and len(text) <= MAX_CAPTION_CHARS
            assert "Ben" not in text and ben["trigger"] not in text  # no names; the trainer adds the trigger
            assert p["training_caption"] == f"{ben['trigger']} {text}"
            assert any(w in text.lower() for w in ("man", "beard", "glasses", "person", "male")), text
        calls = captioner.calls
        # Cached by crop SHA-256: the same crop again asks the director nothing.
        again = cast.add_photo(ben["actor_id"], IMAGES / "portrait.jpg")
        if again["box"] is None:
            cast.set_box(again["photo_id"], box={"x": 0, "y": 0, "w": again["width"], "h": again["height"]})
        assert cast.wait_captions(TIMEOUT_S)
        if photos[0]["caption"]:
            assert captioner.calls == calls and cast.photo_view(again["photo_id"])["caption"] == photos[0]["caption"]
    finally:
        cast.close()
        store.close()
        service.close()
